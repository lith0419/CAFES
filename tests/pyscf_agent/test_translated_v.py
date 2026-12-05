"""Compare translated U+V operators against the independent dense graph."""

import copy
import itertools
import tempfile
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.backend.model_hamiltonian.solver import (
    build_model_hamiltonian_matrices,
)
from pyscf_agent.backend.model_hamiltonian.solver import run_model_hamiltonian_solver
from pyscf_agent.providers.libdmet import libdmet_availability
from pyscf_agent.providers.libdmet.dmet import (
    _translated_builder_lattice,
    validate_dmet_model_request,
)
from pyscf_agent.providers.libdmet.translated_interactions import (
    nearest_veff,
    transform_density_density,
)
from pyscf_agent.providers.libdmet.spin_bath import max_spin_eigen_bath
from tests.pyscf_agent.libdmet_fixture import LegacyLibDmetTestCase
from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec


class TranslatedVContractTests(unittest.TestCase):
    def test_explicit_opt_in_and_interacting_bath_boundary(self):
        spec = _periodic_honeycomb_spec(4, 4)
        for bond in spec['bonds']:
            bond['V'] = bond['effective_V'] = 1
        options = {'impurity_shape': [1, 2], 'interacting_bath': False}
        errors, config = validate_dmet_model_request(spec, options)
        self.assertEqual(errors, [])
        self.assertEqual(config['execution_mode'], 'finite_graph')
        errors, config = validate_dmet_model_request(
            spec, {**options, 'execution_mode': 'translational'}
        )
        self.assertEqual(errors, [])
        self.assertEqual(config['execution_mode'], 'translational')
        errors, config = validate_dmet_model_request(
            spec,
            {
                **options,
                'execution_mode': 'translational',
                'interacting_bath': True,
            },
        )
        self.assertIsNone(config)
        self.assertTrue(any('supported_intersite_interaction' in e for e in errors))


@unittest.skipUnless(libdmet_availability()['available'], 'requires libDMET')
class TranslatedVTests(LegacyLibDmetTestCase):
    def setup_model(self, shape=(4, 4)):
        spec = _periodic_honeycomb_spec(*shape)
        # Distinct onsite values exercise basis mapping, not just uniform U.
        for s in spec['sites']:
            s['U'] = 3 + s['basis_index']
        for b in spec['bonds']:
            b['V'] = b['effective_V'] = 1.2
        errors, config = validate_dmet_model_request(
            spec,
            {
                'execution_mode': 'translational',
                'impurity_shape': [1, 2],
                'reference': 'unrestricted',
                'interacting_bath': False,
                'bath_spin_dimension_policy': 'max',
            },
        )
        self.assertEqual(errors, [])
        lat, ham = _translated_builder_lattice(spec, config, np)
        site_map = {
            (tuple(s['cell_index']), s['basis_index']): s['id'] for s in spec['sites']
        }
        order = []
        for outer in lat.cells:
            for inner in itertools.product(range(1), range(2)):
                cell = tuple((np.asarray(outer) * [1, 2] + inner) % shape)
                order.extend(site_map[(cell, b)] for b in range(2))
        h1, h2, _ = build_model_hamiltonian_matrices(spec)
        return (
            lat,
            ham,
            h1[np.ix_(order, order)],
            h2[np.ix_(order, order, order, order)],
        )

    def test_4x4_hamiltonian_jk_and_embedding_match_dense_graph(self):
        from libdmet.routine import slater

        lat, ham, h1, h2 = self.setup_model()
        np.testing.assert_allclose(lat.expand(ham.H1), h1, atol=1e-12)
        n = h1.shape[0]
        idx = np.arange(lat.nscsites)
        w = lat.expand(ham.H2[:, idx[:, None], idx[:, None], idx, idx])
        full_idx = np.arange(n)
        np.testing.assert_allclose(
            w, h2[full_idx[:, None], full_idx[:, None], full_idx, full_idx]
        )
        rng = np.random.default_rng(345)
        stripe = rng.normal(size=(2, lat.ncells, 4, 4))
        full = lat.expand(stripe)
        full = (full + full.transpose(0, 2, 1)) * 0.01 + np.eye(n)[None] * 0.5
        density_k = lat.R2k(lat.extract_stripe(full))
        actual = lat.expand(lat.k2R(nearest_veff(lat, ham.H2, density_k)))
        np.testing.assert_allclose(actual, slater.get_veff(full, h2), atol=1e-12)
        total = full.sum(axis=0, keepdims=True)
        actual_r = lat.expand(
            lat.k2R(
                nearest_veff(
                    lat, ham.H2, lat.R2k(lat.extract_stripe(total)), restricted=True
                )
            )
        )
        np.testing.assert_allclose(actual_r, slater.get_veff(total, h2), atol=1e-12)
        basis = np.zeros((2, n, 8))
        basis[:, :4, :4] = np.eye(4)
        for s in range(2):
            basis[s, 4:, 4:] = np.linalg.qr(rng.normal(size=(n - 4, 4)))[0]
        actual = transform_density_density(lat, basis.reshape(2, lat.ncells, 4, 8))
        for k, (a, b) in enumerate(((0, 0), (1, 1), (0, 1))):
            expected = np.einsum(
                'pqrs,pi,qj,rk,sl->ijkl',
                h2,
                basis[a],
                basis[a],
                basis[b],
                basis[b],
                optimize=True,
            )
            np.testing.assert_allclose(actual[k], expected, atol=1e-12)

    def test_period_two_bonds(self):
        for shape in ((2, 2), (2, 4)):
            lat, ham, h1, h2 = self.setup_model(shape)
            np.testing.assert_allclose(lat.expand(ham.H1), h1, atol=1e-12)
            n = len(h1)
            basis = np.eye(n)[None].reshape(1, lat.ncells, lat.nscsites, n)
            np.testing.assert_allclose(
                transform_density_density(lat, basis)[0], h2, atol=1e-12
            )

    def test_max_bath_matches_expanded_density(self):
        lat, _, _, _ = self.setup_model()
        stripe = np.zeros((2, lat.ncells, 4, 4))
        stripe[:, 0] = np.eye(4) * 0.5
        basis, info = max_spin_eigen_bath(lat, stripe)
        expanded = copy.copy(lat)
        expanded.ncells = 1
        expanded.nscsites = 32
        expanded.expand = lambda x: x[:, 0]
        full_basis, full_info = max_spin_eigen_bath(
            expanded, lat.expand(stripe)[:, None]
        )
        np.testing.assert_allclose(
            basis.reshape(2, 32, -1), full_basis[:, 0], atol=1e-12
        )
        self.assertEqual(info, full_info)

    def test_afm_cdw_first_iteration_observables_match_dense_4x4(self):
        # One iteration isolates operator/bath equivalence from the different
        # parameterizations (independent versus translation-tied fragment fits).
        for seed, u, v in (('af', 8, 1), ('cdw', 2, 6), ('af', 1, 1), ('af', 6, 2)):
            spec = _periodic_honeycomb_spec(4, 4)
            for site in spec['sites']:
                site['U'] = u
            for bond in spec['bonds']:
                bond['V'] = bond['effective_V'] = v
            results = []
            zeros = np.zeros

            def guarded_zeros(shape, *args, **kwargs):
                if isinstance(shape, tuple) and shape == (32,) * 4:
                    raise AssertionError(
                        'Translated execution allocated a full-lattice ERI'
                    )
                return zeros(shape, *args, **kwargs)

            for mode in ('finite_graph', 'translational'):
                with (
                    tempfile.TemporaryDirectory() as scratch,
                    mock.patch.object(
                        np,
                        'zeros',
                        side_effect=guarded_zeros if mode == 'translational' else zeros,
                    ),
                ):
                    result = run_model_hamiltonian_solver(
                        spec,
                        solver_name='dmet',
                        outputs=['energy', 'double_occupancy'],
                        solver_options={
                            'execution_mode': mode,
                            'reference': 'unrestricted',
                            'reference_density_guess': seed,
                            'reference_density_bias': 0.2,
                            'impurity_shape': [1, 2],
                            'interacting_bath': False,
                            'bath_spin_dimension_policy': 'max',
                            'max_iterations': 1,
                            'impurity_solver_options': {'beta': 1000, 'smearing': True},
                        },
                        scratch_directory=scratch,
                    )
                    results.append(result['dmet_result'])
            self.assertAlmostEqual(
                results[0]['energy_per_site'], results[1]['energy_per_site'], places=8
            )
            for key in ('density', 'local_magnetization', 'double_occupancy'):
                np.testing.assert_allclose(
                    results[0]['local_observables'][key],
                    results[1]['local_observables'][key],
                    atol=2e-7,
                )
            self.assertEqual(
                results[1]['local_observables']['coverage'][
                    'double_occupancy_fraction'
                ],
                1,
            )
