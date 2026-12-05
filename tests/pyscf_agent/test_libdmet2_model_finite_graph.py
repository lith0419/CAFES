"""Bounded native finite-graph regressions, including a full-space FCI limit."""

import builtins
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
from pyscf_agent.providers.libdmet2.model_finite_graph import (
    build_finite_graph_bridge, fragment_potential,
)
from tests.pyscf_agent.test_libdmet_dmet import _ring_spec


def _chain():
    spec = _ring_spec(4, 2.)
    spec['boundary'] = 'open'
    spec['bonds'] = spec['bonds'][:-1]
    for bond in spec['bonds']:
        bond['V'] = bond['effective_V'] = .4
    return spec


def _options(**updates):
    result = {'execution_mode': 'finite_graph', 'reference': 'restricted',
              'impurity_solver': 'fci', 'max_iterations': 2, 'interacting_bath': False,
              'fragments': [{'fragment_id': 'left', 'site_ids': [0, 1]},
                            {'fragment_id': 'right', 'site_ids': [2, 3]}]}
    result.update(updates)
    return result


class FragmentPotentialTests(unittest.TestCase):
    def test_native_restricted_layout_preserves_fixed_cross_fragment_values(self):
        initial = np.arange(16.).reshape(1, 4, 4)
        initial = (initial + initial.swapaxes(-1, -2)) / 2
        potential = fragment_potential(initial, [{'orbital_indices': [3, 1]}], restricted=True)
        self.assertEqual(potential.get().shape, (1, 4, 4))
        self.assertEqual(potential.gradient().shape, (3, 1, 4, 4))
        parameters = potential.param.copy()
        parameters[1] += 2.
        potential.update(parameters)
        expected = initial.copy()
        expected[0, 3, 1] += 2.
        expected[0, 1, 3] += 2.
        np.testing.assert_allclose(potential.get(), expected)

    def test_tied_unrestricted_blocks_have_independent_spin_parameters(self):
        potential = fragment_potential(np.zeros((2, 4, 4)),
            [{'orbital_indices': [0, 1]}, {'orbital_indices': [2, 3]}], restricted=False, tied=True)
        self.assertEqual(potential.length(), 6)
        potential.update(np.arange(6.))
        np.testing.assert_array_equal(potential.get()[:, :2, :2], potential.get()[:, 2:, 2:])
        self.assertFalse(np.array_equal(potential.get()[0], potential.get()[1]))


@unittest.skipUnless(libdmet2_availability().get('model_dmet_available'),
                     'requires native libDMET2 model API')
class NativeFiniteGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import lib
        from pyscf_agent.providers.libdmet2.model import run_hubbard_dmet

        threads = lib.num_threads()
        lib.num_threads(1)
        cls.addClassCleanup(lib.num_threads, threads)
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        cls.spec = _chain()
        cls.results = {}
        original_import = builtins.__import__

        def without_legacy(name, *args, **kwargs):
            level = kwargs.get('level', args[3] if len(args) > 3 else 0)
            if level == 0 and (name == 'libdmet' or name.startswith('libdmet.')):
                raise AssertionError('Finite-graph provider must not import legacy native libdmet')
            return original_import(name, *args, **kwargs)

        cases = {
            'restricted_interacting': _options(interacting_bath=True),
            'restricted_noninteracting': _options(),
            'unrestricted_noninteracting': _options(reference='unrestricted',
                reference_density_guess='af', reference_density_bias=.1,
                bath_spin_dimension_policy='max', impurity_solver_options={'smearing': True, 'beta': 1000.}),
            'unequal_reordered': _options(fragments=[{'fragment_id': 'small', 'site_ids': [0]},
                                                   {'fragment_id': 'large', 'site_ids': [3, 1, 2]}]),
        }
        with mock.patch('builtins.__import__', side_effect=without_legacy), \
                mock.patch('pyscf_agent.providers.libdmet.run_hubbard_dmet',
                           side_effect=AssertionError('No fallback is allowed')):
            for name, options in cases.items():
                cls.results[name] = run_hubbard_dmet(cls.spec, options,
                    scratch_directory=cls.directory / name, collect_local_rdms=True)

    def test_complete_embedding_interacting_bath_matches_independent_graph_fci(self):
        from pyscf import fci
        from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices

        h1, h2, _ = build_model_hamiltonian_matrices(self.spec)
        exact, _ = fci.direct_spin1.kernel(h1, h2, 4, (2, 2), tol=1e-12)
        result = self.results['restricted_interacting']
        self.assertEqual([f['embedding_orbital_count'] for f in result['fragments']], [4, 4])
        self.assertAlmostEqual(result['energy'], exact, places=9)
        self.assertAlmostEqual(result['energy'], sum(f['energy'] for f in result['fragments']), places=12)

    def test_all_fragment_arrays_are_per_spin_and_complete_graph_is_in_site_order(self):
        for name, result in self.results.items():
            with self.subTest(name=name):
                arrays = result['_transient_dmet_arrays']
                nspin = 2 if name.startswith('unrestricted') else 1
                self.assertEqual(arrays['global_embedding_density_matrix_full'].shape, (nspin, 4, 4))
                self.assertEqual(arrays['mean_field_density_matrix'].shape, (2, 4, 4))
                np.testing.assert_allclose(np.trace(arrays['mean_field_density_matrix'], axis1=-2, axis2=-1), [2, 2])
                for position, fragment in enumerate(result['fragments'], 1):
                    nimp = len(fragment['site_ids'])
                    self.assertEqual(arrays[f'fragment_{position}_density_matrix'].shape, (nspin, nimp, nimp))
                    expected = np.eye(4)[:, fragment['orbital_indices']]
                    basis = arrays[f'fragment_{position}_embedding_basis']
                    np.testing.assert_allclose(basis[:, 0, :, :nimp], np.broadcast_to(expected, (nspin, 4, nimp)), atol=1e-10)
                    neo = basis.shape[-1]
                    self.assertEqual(arrays[f'fragment_{position}_impurity_h1_cd'].shape, (nspin, neo, neo))
                    self.assertEqual(arrays[f'fragment_{position}_impurity_h2_ccdd'].shape,
                                     (1 if nspin == 1 else 3,) + (neo,)*4)

    def test_per_fragment_calls_and_physical_energy_are_audited(self):
        for name, result in self.results.items():
            with self.subTest(name=name):
                raw = result['native_evidence']
                self.assertEqual(len(raw['fragments']), 2)
                self.assertGreaterEqual(len(raw['impurity_calls']), 4)
                self.assertLess(raw['energy_reconstruction_error'], 1e-10)
                self.assertLess(raw['rdm2_contraction_residual'], 1e-6)
                self.assertTrue(all(not item['auxiliary_correlation_potential_in_energy']
                                    for item in raw['hamiltonian_evidence']))
                self.assertEqual({item['impurity_id'] for item in raw['hamiltonian_evidence']}, {0, 1})
                metadata = raw['numerical_array_metadata']['impurity_hamiltonians']
                self.assertFalse(metadata['chemical_potential_included'])
                self.assertEqual(metadata['iteration'], 2)
                self.assertEqual(metadata['orbital_order'], 'requested_fragment_site_order_then_native_bath')
                self.assertTrue(Path(result['provider_log']['path']).is_file())
                self.assertTrue(all(Path(item['path']).is_file() for item in result['provider_files']))
                self.assertTrue(all(item['restart_supported'] is False for item in result['provider_files']))

    def test_finite_graph_fit_uses_explicit_blocks_and_convergence_evidence(self):
        result = self.results['restricted_noninteracting']
        rows = result['iteration_history']['records']
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row['fit_scope'] == 'fragment_local_blocks' for row in rows))
        self.assertEqual(rows[-1]['fragments'][0]['fragment_ids'], ['left'])
        self.assertFalse(result['converged'])
        self.assertFalse(result['native_evidence']['converged'])
        self.assertGreater(rows[-1]['mean_field_rdm1_change_max_abs'], 1e-4)

    def test_mean_field_diagnostic_contracts_the_physical_hamiltonian(self):
        from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices

        h1, eri, _ = build_model_hamiltonian_matrices(self.spec)
        for name in ('restricted_noninteracting', 'unrestricted_noninteracting'):
            with self.subTest(name=name):
                result = self.results[name]
                density = result['_transient_dmet_arrays']['mean_field_density_matrix']
                coulomb = np.einsum('pqrs,sr->pq', eri, density.sum(axis=0))
                exchange = np.einsum('prsq,trs->tpq', eri, density)
                expected = np.einsum('spq,sqp->', h1+.5*(coulomb-exchange), density).real
                self.assertAlmostEqual(result['native_evidence']['mean_field_energy_per_site']*4, expected, places=10)
                self.assertEqual(result['native_evidence']['mean_field_energy_convention'],
                                 'physical_hartree_fock_energy_at_auxiliary_lattice_density')

    def test_reordered_hamiltonian_arrays_reconstruct_the_selected_graph_interactions(self):
        from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices

        result = self.results['unequal_reordered']
        arrays = result['_transient_dmet_arrays']
        basis = arrays['fragment_2_embedding_basis'][0, 0]
        self.assertEqual(basis.shape, (4, 4))
        stored = arrays['fragment_2_impurity_h2_ccdd'][0]
        restored = np.einsum('ap,bq,cr,ds,pqrs->abcd', basis, basis, basis, basis, stored, optimize=True)
        _, exact, _ = build_model_hamiltonian_matrices(self.spec)
        mask = np.zeros(4)
        mask[result['fragments'][1]['orbital_indices']] = 1.
        expected = exact * np.einsum('a,b,c,d->abcd', mask, mask, mask, mask)
        np.testing.assert_allclose(restored, expected, atol=1e-10)

    def test_density_continuation_preserves_supplied_full_graph_seed(self):
        source = self.results['unrestricted_noninteracting']['_transient_dmet_arrays']['mean_field_density_matrix']
        options = _options(reference='unrestricted', reference_density_guess='cdw',
                           impurity_solver_options={'smearing': True, 'beta': 1000.})
        errors, configuration = validate_model_dmet_request(self.spec, options)
        self.assertFalse(errors)
        bridge = build_finite_graph_bridge(self.spec, configuration, scratch_directory=self.directory,
                                           reference_density=source)
        np.testing.assert_allclose(bridge['initial_density_k'][:, 0], source)
        self.assertEqual(bridge['initialization']['strategy'], 'provided_density')
        self.assertTrue(bridge['initialization']['requested_seed_ignored'])
        bad = copy.deepcopy(source)
        bad[0, 0, 0] += .01
        with self.assertRaisesRegex(ValueError, 'spin electron sector'):
            build_finite_graph_bridge(self.spec, configuration, scratch_directory=self.directory, reference_density=bad)

    def test_restricted_and_unrestricted_ccsd_retain_lambda_and_rdm2_evidence(self):
        from pyscf_agent.providers.libdmet2.model import run_hubbard_dmet

        energies = []
        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference):
                options = _options(reference=reference, impurity_solver='ccsd',
                                   interacting_bath=True, max_iterations=1)
                if reference == 'unrestricted':
                    options.update(reference_density_guess='af', reference_density_bias=.05)
                result = run_hubbard_dmet(self.spec, options,
                    scratch_directory=self.directory / ('ccsd-'+reference), collect_local_rdms=True)
                raw = result['native_evidence']
                self.assertEqual({call['fragment_id'] for call in raw['impurity_calls']}, {'left', 'right'})
                self.assertTrue(all(call['lambda_converged'] for call in raw['impurity_calls']))
                self.assertLess(raw['rdm2_contraction_residual'], 1e-6)
                self.assertFalse(result['converged'])
                energies.append(result['energy'])
        self.assertAlmostEqual(*energies, places=8)

    def test_empty_and_filled_graphs_have_exact_endpoint_energies_and_densities(self):
        from pyscf_agent.providers.libdmet2.model import run_hubbard_dmet

        filled_energy = sum(2*site.get('epsilon', 0.) + site['U'] for site in self.spec['sites'])
        filled_energy += 4*sum(bond['effective_V'] for bond in self.spec['bonds'])
        for reference in ('restricted', 'unrestricted'):
            for population in (0, 4):
                with self.subTest(reference=reference, population=population):
                    spec = copy.deepcopy(self.spec)
                    spec['nelec'] = [population, population]
                    result = run_hubbard_dmet(spec, _options(reference=reference),
                        scratch_directory=self.directory / f'endpoint-{reference}-{population}', collect_local_rdms=True)
                    self.assertTrue(result['converged'])
                    self.assertAlmostEqual(result['energy'], filled_energy if population else 0., places=10)
                    density = result['_transient_dmet_arrays']['mean_field_density_matrix']
                    np.testing.assert_allclose(density, np.broadcast_to(np.eye(4)*(population/4), (2, 4, 4)), atol=1e-10)


if __name__ == '__main__':
    unittest.main()
