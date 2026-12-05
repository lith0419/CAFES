"""Independent graph-operator checks for unequal native DMET fragments."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest

import numpy as np

from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request


def asymmetric_graph():
    ids = [40, 10, 70, 20]
    return {
        'schema': 'pyscf-agent.model-hamiltonian.v1', 'model': 'hubbard',
        'representation': 'finite_cluster', 'dimension': 1, 'preset': 'chain',
        'boundary': 'open', 'energy_unit': 'a.u.', 'nelec': [2, 2],
        'sites': [{'id': site, 'x': i, 'epsilon': epsilon, 'U': u}
                  for i, (site, epsilon, u) in enumerate(zip(ids, [.1, -.2, .35, -.05], [1.2, 2.3, 3.4, 1.7]))],
        'bonds': [{'id': i, 'source': ids[i], 'target': ids[i+1], 't': hopping, 'V': v}
                  for i, (hopping, v) in enumerate(zip([-1., -.7, -.4], [.3, .4, .2]))],
    }


def finite_options(*, restricted=False, interacting=False, reverse=False):
    fragments = [{'fragment_id': 'small', 'site_ids': [40]},
                 {'fragment_id': 'large', 'site_ids': [70, 10, 20]}]
    return {'execution_mode': 'finite_graph', 'reference': 'restricted' if restricted else 'unrestricted',
            'impurity_solver': 'fci', 'interacting_bath': interacting,
            'fragments': fragments[::-1] if reverse else fragments,
            'reference_density_guess': 'pm', 'max_iterations': 1,
            'impurity_solver_options': {'beta': 1000., 'smearing': True},
            'solver_max_memory_mb': 1000, 'solver_tolerance': 1e-10,
            'diis_enabled': False}


def graph_matrices(spec):
    ordered = sorted(spec['sites'], key=lambda site: site['id'])
    lookup = {site['id']: i for i, site in enumerate(ordered)}
    h1, w = np.diag([site['epsilon'] for site in ordered]), np.diag([site['U'] for site in ordered])
    for bond in spec['bonds']:
        a, b = lookup[bond['source']], lookup[bond['target']]
        h1[a, b] += bond['t']
        h1[b, a] += bond['t']
        w[a, b] += bond['V']
        w[b, a] += bond['V']
    eri = np.zeros((len(ordered),)*4)
    for a in range(len(ordered)):
        for b in range(len(ordered)):
            eri[a, a, b, b] = w[a, b]
    return h1, w, eri


def independent_veff(density, eri):
    aa, bb, ab = eri
    da, db = density
    return np.array([
        np.einsum('pqrs,sr->pq', aa, da) + np.einsum('pqrs,sr->pq', ab, db) - np.einsum('prsq,rs->pq', aa, da),
        np.einsum('pqrs,sr->pq', bb, db) + np.einsum('rspq,sr->pq', ab, da) - np.einsum('prsq,rs->pq', bb, db),
    ])


@unittest.skipUnless(importlib.util.find_spec('libdmet2'), 'optional native namespace is not installed')
class FiniteGraphPhysicsTests(unittest.TestCase):
    def native(self, *, restricted=False, interacting=False, reverse=False, density=None):
        from libdmet2.dmet.rdmet import RDMET
        from libdmet2.dmet.udmet import UDMET
        from pyscf_agent.providers.libdmet2.model_finite_graph import build_finite_graph_bridge, install_finite_graph_hooks
        spec = asymmetric_graph()
        errors, config = validate_dmet_model_request(spec, finite_options(
            restricted=restricted, interacting=interacting, reverse=reverse))
        self.assertEqual(errors, [])
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        bridge = build_finite_graph_bridge(spec, config, scratch_directory=scratch.name, reference_density=density)
        native = (RDMET if restricted else UDMET)(bridge['lattices'], bridge['mean_field'],
            [object()]*2, None, vcor=bridge['vcor'], rdm1_ao=bridge['initial_density_k'],
            nelec=bridge['native_nelec'], chkfile=None, diis=False, fit_spin=not restricted)
        install_finite_graph_hooks(native, bridge, config)
        return spec, config, bridge, native

    def test_asymmetric_graph_hopping_interaction_and_site_order_are_preserved(self):
        spec, _config, bridge, _native = self.native()
        h1, w, _eri = graph_matrices(spec)
        np.testing.assert_allclose(bridge['mean_field'].get_hcore()[0], h1)
        np.testing.assert_allclose(bridge['interaction_matrix'].toarray(), w)
        self.assertEqual(bridge['metadata']['site_order'], [10, 20, 40, 70])
        self.assertEqual([latt.nimp for latt in bridge['lattices']], [1, 3])

    def test_unequal_fragment_full_space_physical_operators_sum_to_original_graph(self):
        for restricted in (False, True):
            for reverse in (False, True):
                with self.subTest(restricted=restricted, reverse=reverse):
                    spec, _config, bridge, native = self.native(restricted=restricted, reverse=reverse)
                    h1, _w, eri = graph_matrices(spec)
                    spin = 1 if restricted else 2
                    recovered_h1 = np.zeros((spin, 4, 4))
                    recovered_h2 = np.zeros((1 if restricted else 3, 4, 4, 4, 4))
                    for position, latt in enumerate(bridge['lattices']):
                        order = list(latt.imp_idx) + [i for i in range(4) if i not in latt.imp_idx]
                        coefficient = np.eye(4)[:, order]
                        basis = np.repeat(coefficient[None, None], spin, axis=0)
                        solving = native.get_ham_emb(basis)
                        physical = native.get_ham_dmet(position, None, None, ham_emb=solving)
                        hh = physical.h1[None] if restricted else physical.h1
                        ee = physical.h2[None] if restricted else physical.h2
                        for s in range(spin):
                            recovered_h1[s] += coefficient @ hh[s] @ coefficient.T
                        for s in range(len(ee)):
                            recovered_h2[s] += np.einsum('pqrs,ip,jq,kr,ls->ijkl', ee[s], coefficient,
                                                        coefficient, coefficient, coefficient)
                    np.testing.assert_allclose(recovered_h1, np.repeat(h1[None], spin, axis=0), atol=1e-12)
                    np.testing.assert_allclose(recovered_h2, np.repeat(eri[None], len(recovered_h2), axis=0), atol=1e-12)

    def test_nib_and_physical_operators_match_independent_wick_projection(self):
        density = np.array([np.diag([.55, .4, .52, .53]), np.diag([.45, .6, .48, .47])])
        density[:, 0, 3] = density[:, 3, 0] = .06
        spec, _config, bridge, native = self.native(density=density)
        h1, w, eri = graph_matrices(spec)
        indices = bridge['lattices'][0].imp_idx
        self.assertEqual(indices, [2])
        coefficient = np.zeros((2, 4, 2))
        coefficient[:, 2, 0] = 1.
        coefficient[0, [0, 1, 3], 1] = np.array([1., 2., 3.])/np.sqrt(14)
        coefficient[1, [0, 1, 3], 1] = np.array([3., 1., 2.])/np.sqrt(14)
        basis = coefficient[:, None]
        correction = np.zeros((2, 4, 4))
        correction[:, 0, 1] = correction[:, 1, 0] = .11
        correction[:, 2, 2] = .27
        native.vcor.assign(native.vcor.get()+correction)
        solving = native.get_ham_emb(basis)
        physical = native.get_ham_dmet(0, None, None, ham_emb=solving)
        nib = np.zeros_like(eri)
        nib[2, 2, 2, 2] = w[2, 2]

        def project(tensor):
            return np.array([np.einsum('ijkl,ip,jq,kr,ls->pqrs', tensor,
                coefficient[a], coefficient[a], coefficient[b], coefficient[b]) for a, b in [(0, 0), (1, 1), (0, 1)]])

        rho_emb = np.array([c.T @ d @ c for c, d in zip(coefficient, density)])
        full_vhf = independent_veff(density, np.repeat(eri[None], 3, axis=0))
        expected_h1 = np.array([c.T @ (h1+v) @ c for c, v in zip(coefficient, full_vhf)])
        expected_h1 -= independent_veff(rho_emb, project(nib))
        correction[:, 2, 2] = 0.
        expected_h1 += np.array([c.T @ v @ c for c, v in zip(coefficient, correction)])
        np.testing.assert_allclose(solving.h1, expected_h1, atol=1e-12)
        np.testing.assert_allclose(solving.h2, project(nib), atol=1e-12)
        frozen = np.array([c.T @ v @ c for c, v in zip(coefficient, full_vhf)])
        frozen -= independent_veff(rho_emb, project(eri))
        energy_h1 = np.array([c.T @ h1 @ c for c in coefficient])+.5*frozen
        mask = np.array([1., 0.])
        np.testing.assert_allclose(physical.h1, energy_h1*(mask[:, None]+mask[None, :])/2, atol=1e-12)
        weights = (mask[:, None, None, None] + mask[None, :, None, None]
                   + mask[None, None, :, None] + mask[None, None, None, :])/4
        np.testing.assert_allclose(physical.h2, project(eri)*weights, atol=1e-12)
        # Supplying a correlated density or a different global HF cache must not
        # change the legacy frozen-mean-field energy convention.
        unchanged = native.get_ham_dmet(0, rho_emb*3, np.ones((2, 1, 4, 4))*10, ham_emb=solving)
        np.testing.assert_allclose(unchanged.h1, physical.h1, atol=1e-12)

    def test_interacting_bath_has_full_uv_and_no_auxiliary_potential(self):
        _spec, _config, bridge, native = self.native(interacting=True)
        order = [2, 0, 1, 3]
        basis = np.repeat(np.eye(4)[:, order][None, None], 2, axis=0)
        ham = native.get_ham_emb(basis)
        native.vcor.assign(native.vcor.get()+np.eye(4)[None]*.9)
        changed = native.get_ham_emb(basis)
        np.testing.assert_allclose(changed.h1, ham.h1, atol=1e-12)
        np.testing.assert_allclose(changed.h2, ham.h2, atol=1e-12)
        self.assertNotEqual(ham.h2[2, 1, 1, 1, 1], 0.)

    def test_real_unequal_fragments_preserve_requested_order_population_and_energy(self):
        from pyscf_agent.providers.libdmet2.model_finite_graph import run_finite_graph_dmet
        from pyscf_agent.result_quality import evaluate_quality_checks
        energies = []
        for reverse in (False, True):
            spec = asymmetric_graph()
            errors, config = validate_dmet_model_request(spec, finite_options(reverse=reverse))
            self.assertEqual(errors, [])
            with tempfile.TemporaryDirectory() as scratch:
                raw, arrays, _log, _files = run_finite_graph_dmet(spec, config, scratch_directory=scratch)
            self.assertFalse(raw['converged'])
            self.assertFalse(evaluate_quality_checks(raw['scientific_checks'])['publication_eligible'])
            self.assertLess(raw['particle_error'], 1e-5)
            self.assertAlmostEqual(sum(fragment['energy'] for fragment in raw['fragments']), raw['energy_total'], places=12)
            global_rho = arrays['global_embedding_density_matrix_full']
            np.testing.assert_allclose(np.trace(global_rho, axis1=-2, axis2=-1), [2., 2.], atol=1e-5)
            for i, fragment in enumerate(config['fragments']):
                indices = fragment['orbital_indices']
                prefix = f'fragment_{i+1}_'
                np.testing.assert_allclose(arrays[prefix+'density_matrix'],
                                           global_rho[:, indices][:, :, indices], atol=1e-10)
                expected = np.eye(4)[:, indices]
                basis = arrays[prefix+'embedding_basis']
                np.testing.assert_allclose(basis[:, 0, :, :len(indices)], np.repeat(expected[None], 2, axis=0), atol=1e-12)
            self.assertFalse(raw['iteration_records'][0]['translation_tied'])
            small = config['fragments'][1 if reverse else 0]['orbital_indices']
            large = config['fragments'][0 if reverse else 1]['orbital_indices']
            np.testing.assert_allclose(arrays['correlation_potential'][:, small][:, :, large], 0., atol=1e-12)
            energies.append(raw['energy_total'])
        self.assertAlmostEqual(*energies, places=10)


if __name__ == '__main__':
    unittest.main()
