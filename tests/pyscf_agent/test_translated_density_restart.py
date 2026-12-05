"""Translated density continuation preserves the site basis and target J/K."""

import copy
import tempfile
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.backend.model_hamiltonian.solver import (
    build_model_hamiltonian_matrices,
    run_model_hamiltonian_solver,
)
from pyscf_agent.backend.result_artifacts import write_result_artifacts
from pyscf_agent.contracts import task_spec_from_dict
from pyscf_agent.providers.libdmet import libdmet_availability
from pyscf_agent.providers.libdmet.density_restart import (
    load_density_seed,
    serialize_density_state,
    site_density_to_translated,
    state_metadata,
    translated_density_to_site,
    translated_site_order,
)
from pyscf_agent.providers.libdmet.dmet import (
    _translated_builder_lattice,
    validate_dmet_model_request,
)
from tests.pyscf_agent.libdmet_fixture import LegacyLibDmetTestCase
from tests.pyscf_agent.test_libdmet_dmet import (
    _periodic_honeycomb_spec,
    _ring_spec,
    _square_spec,
)


@unittest.skipUnless(libdmet_availability()['available'], 'requires libDMET')
class TranslatedDensityRestartTests(LegacyLibDmetTestCase):
    def test_512_site_transfer_uses_two_index_density_without_full_eri(self):
        spec = _periodic_honeycomb_spec(16, 16)
        for bond in spec['bonds']:
            bond['V'] = bond['effective_V'] = 1
        errors, config = validate_dmet_model_request(spec, {
            'execution_mode': 'translational', 'impurity_shape': [1, 2],
            'interacting_bath': False, 'bath_spin_dimension_policy': 'max',
        })
        self.assertEqual(errors, [])
        zeros = np.zeros

        def guarded_zeros(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape == (512,) * 4:
                raise AssertionError('Full-lattice ERI allocation')
            return zeros(shape, *args, **kwargs)

        with mock.patch.object(np, 'zeros', new=guarded_zeros):
            lattice, _ = _translated_builder_lattice(spec, config, np)
            rho = np.repeat((np.eye(512) * 0.5)[None], 2, axis=0)
            stripe, _ = site_density_to_translated(spec, config, lattice, rho, np=np)
            saved = translated_density_to_site(spec, config, lattice, stripe, np=np)
            np.testing.assert_array_equal(saved, rho)
            metadata = state_metadata(spec, config, converged=False)
            # Diagnostic states can be saved but still cannot become donors.
            content = serialize_density_state(metadata, saved, run_id='large-diagnostic')
            self.assertGreater(len(content), 0)

    def test_site_mapping_matches_independent_hopping_and_rejects_broken_symmetry(self):
        from libdmet.dmet import Hubbard as dmet

        fixtures = [
            (_ring_spec(6), [2]),
            (_square_spec(4, 4), [1, 2]),
            (_periodic_honeycomb_spec(2, 4), [1, 2]),
        ]
        for original, shape in fixtures:
            with self.subTest(preset=original['preset']):
                spec = copy.deepcopy(original)
                # Arbitrary, non-contiguous site IDs decouple IDs from coordinates.
                ids = [site['id'] for site in spec['sites']]
                mapping = dict(zip(ids, np.random.default_rng(37).permutation(len(ids)) * 3 + 7))
                for site in spec['sites']:
                    site['id'] = int(mapping[site['id']])
                for bond in spec['bonds']:
                    for key in ('source', 'target'):
                        bond[key] = int(mapping[bond[key]])
                errors, config = validate_dmet_model_request(spec, {
                    'execution_mode': 'translational', 'impurity_shape': shape,
                    'interacting_bath': False,
                })
                self.assertEqual(errors, [])
                if config['translation_backend'] == 'builder_primitive_cell':
                    lattice, ham = _translated_builder_lattice(spec, config, np)
                    stripe_h1 = ham.H1
                else:
                    lattice = (
                        dmet.ChainLattice(6, 2) if len(shape) == 1
                        else dmet.SquareLattice(4, 4, *shape)
                    )
                    ham = dmet.Ham(lattice, 4, tlist=[config['libdmet_hopping_parameter']])
                    lattice.setHam(ham, use_hcore_as_emb_ham=True)
                    stripe_h1 = lattice.getH1(kspace=False)
                dense_h1, _, _ = build_model_hamiltonian_matrices(spec)
                site_h1 = translated_density_to_site(
                    spec, config, lattice, stripe_h1[None], np=np,
                )
                np.testing.assert_allclose(site_h1, np.repeat(dense_h1[None], 2, axis=0))
                rho = np.eye(len(ids))[None] * 0.5 + site_h1 * 0.03
                stripe, error = site_density_to_translated(spec, config, lattice, rho, np=np)
                self.assertLess(error, 1e-12)
                np.testing.assert_allclose(
                    translated_density_to_site(spec, config, lattice, stripe, np=np), rho,
                )
                broken = rho.copy()
                broken[:, 0, 0] += 0.01
                broken[:, 1, 1] -= 0.01
                with self.assertRaisesRegex(ValueError, 'translation symmetry'):
                    site_density_to_translated(spec, config, lattice, broken, np=np)

    def test_converged_honeycomb_artifact_reaches_target_local_hf_baseline(self):
        from libdmet.dmet import Hubbard as dmet
        from libdmet.routine import slater

        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as root:
                spec = _periodic_honeycomb_spec(2, 2)
                for site in spec['sites']:
                    site['U'] = 0
                for bond in spec['bonds']:
                    bond['V'] = bond['effective_V'] = 1e-6
                options = {
                    'execution_mode': 'translational', 'impurity_shape': [1, 2],
                    'reference': reference, 'interacting_bath': False,
                    'bath_spin_dimension_policy': 'max', 'max_iterations': 4,
                    'diis_enabled': False, 'correlation_potential_mixing': 0.2,
                    'impurity_solver_options': {'beta': 1000, 'smearing': True},
                    'solver_max_memory_mb': 1000,
                }
                evaluated = []
                native_hf = dmet.HartreeFock

                def capture(lattice, *args, **kwargs):
                    result = native_hf(lattice, *args, **kwargs)
                    evaluated.append((lattice, result[0].copy()))
                    return result

                with mock.patch.object(dmet, 'HartreeFock', side_effect=capture):
                    source = run_model_hamiltonian_solver(
                        spec, solver_name='dmet', outputs=['energy'],
                        solver_options=options, scratch_directory=root + '/donor',
                    )
                self.assertTrue(source['converged'])
                task = task_spec_from_dict({
                    'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
                    'solver': {'name': 'dmet', 'options': options},
                })
                state = {'run_id': 'translated-donor', 'work_dir': root, 'artifacts': []}
                write_result_artifacts(state, task, source)
                artifact = next(a for a in state['artifacts'] if a['kind'] == 'dmet_mean_field_state')
                with np.load(artifact['path'], allow_pickle=False) as saved:
                    density = saved['mean_field_density_matrix']
                self.assertEqual(density.shape, (2, 8, 8))
                self.assertGreater(np.max(np.abs(density - np.eye(8)[None] * 0.5)), 0.1)
                config = source['dmet_result']['configuration']
                np.testing.assert_allclose(density, translated_density_to_site(
                    spec, config, *evaluated[-1], np=np,
                ))
                target_spec = copy.deepcopy(spec)
                for site in target_spec['sites']:
                    site['U'] = 0.3
                for bond in target_spec['bonds']:
                    bond['V'] = bond['effective_V'] = 0.15
                target_options = dict(options, max_iterations=1, reference_density_source={
                    key: artifact[key] for key in ('path', 'sha256')
                })
                target = run_model_hamiltonian_solver(
                    target_spec, solver_name='dmet', outputs=['energy'],
                    solver_options=target_options, scratch_directory=root + '/target',
                )
                arrays = target['_transient_dmet_arrays']
                np.testing.assert_array_equal(arrays['reference_density_seed'], density)
                np.testing.assert_array_equal(arrays['initial_correlation_potential'], 0)
                # Independent full-graph J/K checks target U/V and spin factors.
                _, dense_h2, _ = build_model_hamiltonian_matrices(target_spec)
                expected = np.asarray(slater.get_veff(
                    density.sum(axis=0) if reference == 'restricted' else density, dense_h2,
                ))
                if reference == 'restricted':
                    expected = np.repeat(expected.reshape(1, 8, 8), 2, axis=0)
                target_config = target['dmet_result']['configuration']
                lattice, _ = _translated_builder_lattice(target_spec, target_config, np)
                first_cell = np.argsort(translated_site_order(
                    target_spec, target_config, lattice, np=np,
                ))[:lattice.nscsites]
                np.testing.assert_allclose(arrays['mean_field_baseline_potential'],
                                           expected[:, first_cell][:, :, first_cell], atol=1e-12)
                init = target['dmet_result']['reference_density_initialization']
                self.assertEqual(init['source_run_id'], 'translated-donor')
                self.assertEqual(init['physical_baseline_projection'], 'reference_cell_block')
                self.assertTrue(np.isfinite(target['energy']))
                # The source may not be reused after changing the execution mode.
                wrong_config = dict(target_config, execution_mode='finite_graph')
                with self.assertRaisesRegex(ValueError, 'Incompatible'):
                    load_density_seed(target_spec, wrong_config, np=np)
