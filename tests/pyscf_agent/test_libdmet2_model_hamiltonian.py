"""Independent physical U+V checks for the translated native model bridge."""
from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pyscf_agent.providers.libdmet2.model_hamiltonian import (
    build_model_bridge, expand_density_to_site, install_model_hooks, project_density_density,
)


def honeycomb_spec(nx=2, ny=2, onsite_u=3., intersite_v=.4):
    sites, bonds, ids = [], [], {}
    for y in range(ny):
        for x in range(nx):
            for sublattice in range(2):
                index = len(sites)
                ids[x, y, sublattice] = index
                sites.append({'id': index, 'x': x + .5*y, 'y': y + .75*sublattice,
                              'cell_index': [x, y], 'basis_index': sublattice,
                              'sublattice': 'ab'[sublattice], 'epsilon': .1*sublattice, 'U': onsite_u})
    for y in range(ny):
        for x in range(nx):
            for tx, ty in ((x, y), ((x-1) % nx, y), (x, (y-1) % ny)):
                bonds.append({'id': len(bonds), 'source': ids[x, y, 0], 'target': ids[tx, ty, 1],
                              't': -1., 'V': intersite_v})
    return {'model': 'hubbard', 'representation': 'finite_cluster', 'dimension': 2,
            'preset': 'honeycomb', 'boundary': 'periodic', 'energy_unit': 'a.u.',
            'nelec': [len(sites)//2]*2, 'sites': sites, 'bonds': bonds,
            'primitive_cell': {'vectors': [[1., 0.], [.5, 1.]],
                               'repetitions': [nx, ny], 'basis_size': 2}}


def ring_spec(onsite_u=3., intersite_v=.4):
    return {'model': 'hubbard', 'representation': 'finite_cluster', 'dimension': 1,
            'preset': 'ring', 'boundary': 'periodic', 'energy_unit': 'a.u.', 'nelec': [2, 2],
            'sites': [{'id': i, 'x': i*.5, 'cell_index': [i//2], 'basis_index': i%2,
                       'U': onsite_u, 'epsilon': 0.} for i in range(4)],
            'bonds': [{'id': i, 'source': i, 'target': (i+1)%4, 't': -1., 'V': intersite_v}
                      for i in range(4)],
            'primitive_cell': {'vectors': [[1.]], 'repetitions': [2], 'basis_size': 2}}


def configuration(spec, shape, guess='af'):
    return {'impurity_shape': shape, 'reference': 'unrestricted', 'interacting_bath': False,
            'contains_intersite_v': any(bond['V'] for bond in spec['bonds']),
            'reference_density_guess': guess, 'reference_density_bias': .05,
            'spin_filling': [.5, .5], 'nalpha': spec['nelec'][0], 'nbeta': spec['nelec'][1],
            'execution_mode': 'translational', 'fragments': []}


def physical_matrices(spec):
    """Construct physical operators directly from graph edges, without translation."""
    sites = sorted(spec['sites'], key=lambda site: site['id'])
    positions = {site['id']: index for index, site in enumerate(sites)}
    h1 = np.diag(np.asarray([site['epsilon'] for site in sites], dtype=float))
    interaction = np.diag(np.asarray([site['U'] for site in sites], dtype=float))
    for bond in spec['bonds']:
        a, b = positions[bond['source']], positions[bond['target']]
        h1[a, b] += bond.get('effective_t', bond['t'])
        h1[b, a] += bond.get('effective_t', bond['t'])
        interaction[a, b] += bond.get('effective_V', bond['V'])
        interaction[b, a] += bond.get('effective_V', bond['V'])
    return h1, interaction


def graph_ed_energy(spec):
    """Fixed-spin occupation-bit ED, independent of ERI/RDM conventions."""
    n = len(spec['sites'])
    states = [sum(1 << i for i in a) | sum(1 << (n+i) for i in b)
              for a in itertools.combinations(range(n), spec['nelec'][0])
              for b in itertools.combinations(range(n), spec['nelec'][1])]
    positions = {state: index for index, state in enumerate(states)}
    h1, _interaction = physical_matrices(spec)
    ham = np.zeros((len(states), len(states)))
    for column, state in enumerate(states):
        occupied = np.array([(state >> i) & 1 for i in range(2*n)]).reshape(2, n)
        total = occupied.sum(axis=0)
        ham[column, column] += sum(site['U']*occupied[0, i]*occupied[1, i] for i, site in enumerate(spec['sites']))
        ham[column, column] += sum(bond['V']*total[bond['source']]*total[bond['target']] for bond in spec['bonds'])
        for spin in range(2):
            for p, q in zip(*np.nonzero(h1)):
                source, target = spin*n + q, spin*n + p
                if not state & (1 << source):
                    continue
                intermediate = state ^ (1 << source)
                if intermediate & (1 << target):
                    continue
                sign = (-1)**((state & ((1 << source)-1)).bit_count()
                              + (intermediate & ((1 << target)-1)).bit_count())
                ham[positions[intermediate | (1 << target)], column] += sign*h1[p, q]
    return float(np.linalg.eigvalsh(ham)[0])


@unittest.skipUnless(importlib.util.find_spec('libdmet2'), 'optional libdmet2 namespace is not installed')
class LibDMET2ModelHamiltonianTests(unittest.TestCase):
    def bridge(self, spec, shape, guess='af'):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        return build_model_bridge(spec, configuration(spec, shape, guess), scratch_directory=Path(scratch.name))

    def test_builder_translation_matches_physical_graph_and_site_order(self):
        spec = honeycomb_spec(2, 3)
        bridge = self.bridge(spec, [1, 3])
        h1, interaction = physical_matrices(spec)
        lattice = bridge['lattices'][0]
        inverse = np.argsort(bridge['site_order'])
        actual_h1 = lattice.expand(bridge['hcore_r'])[inverse][:, inverse]
        actual_w = bridge['interaction_matrix'].toarray()[inverse][:, inverse]
        np.testing.assert_allclose(actual_h1, h1, atol=1e-12)
        np.testing.assert_allclose(actual_w, interaction, atol=1e-12)
        self.assertEqual(bridge['h2'].shape, (2, 6, 6, 6, 6))

    def test_campaign_shape_is_four_site_cell_without_large_eri_allocation(self):
        bridge = self.bridge(honeycomb_spec(16, 16), [1, 2])
        self.assertEqual(bridge['hcore_k'].shape, (128, 4, 4))
        self.assertEqual(bridge['h2'].shape, (128, 4, 4, 4, 4))
        self.assertEqual(bridge['interaction_matrix'].shape, (512, 512))
        self.assertEqual(bridge['interaction_matrix'].nnz, 512 * 4)

    def test_af_and_cdw_seeds_preserve_spin_counts_and_builder_sublattices(self):
        spec = honeycomb_spec()
        for guess in ('af', 'cdw'):
            with self.subTest(guess=guess):
                bridge = self.bridge(spec, [1, 2], guess)
                full = expand_density_to_site(bridge, bridge['initial_density_r'])
                occupation = np.diagonal(full, axis1=-2, axis2=-1)
                np.testing.assert_allclose(occupation.sum(axis=1), [4., 4.])
                sign = np.array([1 if site['sublattice'] == 'a' else -1 for site in spec['sites']])
                np.testing.assert_allclose(occupation[0], .5 + .05*sign)
                np.testing.assert_allclose(occupation[1], .5 + (.05 if guess == 'cdw' else -.05)*sign)

    def test_native_hf_matches_independent_full_site_wick_energy_and_exchange(self):
        spec = honeycomb_spec()
        bridge = self.bridge(spec, [1, 2])
        lattice, mf = bridge['lattices'][0], bridge['mean_field']
        rho_r = bridge['initial_density_r'] + .03*bridge['hcore_r'][None]
        rho_k = lattice.R2k(rho_r)
        vj, vk = mf.get_jk(dm_kpts=rho_k)
        veff = vj.sum(axis=0)[None] - vk
        rho = expand_density_to_site(bridge, rho_r)
        h1, interaction = physical_matrices(spec)
        charge = np.diagonal(rho, axis1=-2, axis2=-1).sum(axis=0)
        expected = np.array([np.diag(interaction @ charge) - interaction*block for block in rho])
        np.testing.assert_allclose(expand_density_to_site(bridge, lattice.k2R(veff)), expected, atol=1e-12)
        physical_energy = (np.einsum('sij,ji->', rho, h1) + .5*charge @ interaction @ charge
                           - .5*np.einsum('ij,sij,sji', interaction, rho, rho))
        actual_energy = mf.energy_elec(dm_kpts=rho_k, vhf_kpts=veff)[0] * lattice.ncells
        self.assertAlmostEqual(actual_energy, physical_energy, places=11)

    def test_complete_embedding_fci_matches_independent_graph_ed(self):
        from pyscf import fci
        for onsite_u, intersite_v in ((3., .4), (4., 0.), (1., .8)):
            with self.subTest(U=onsite_u, V=intersite_v):
                spec = ring_spec(onsite_u, intersite_v)
                bridge = self.bridge(spec, [2])
                basis = np.repeat(np.eye(4)[None, None], 2, axis=0)
                h2 = project_density_density(bridge, basis)
                energy, _ = fci.direct_uhf.kernel((bridge['hcore_r'][0],)*2,
                                                tuple(h2[[0, 2, 1]]), 4, (2, 2), tol=1e-12)
                self.assertAlmostEqual(energy, graph_ed_energy(spec), places=10)

    def test_nib_solving_operator_and_full_physical_energy_are_separate(self):
        from libdmet2.dmet.udmet import UDMET
        spec = ring_spec()
        bridge = self.bridge(spec, [1])
        native = UDMET(bridge['lattices'], bridge['mean_field'], [object()], None,
                       vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
        install_model_hooks(native, bridge, configuration(spec, [1]))
        basis = np.repeat(np.eye(4).reshape(1, 2, 2, 4), 2, axis=0)
        native.C_lo_eos = [basis]
        solving = native.get_ham_emb(basis)
        physical = native.get_ham_dmet(0, None, None, ham_emb=solving)
        self.assertEqual(solving.h2[2, 0, 0, 3, 3], 0.)
        self.assertAlmostEqual(physical.h2[2, 0, 0, 3, 3], .2)
        old_solving = solving.h1.copy()
        native.vcor.assign(native.vcor.get() + np.eye(2)[None]*.23)
        changed = native.get_ham_emb(basis)
        physical_changed = native.get_ham_dmet(0, np.ones((2, 4, 4)), np.ones((2, 2, 2, 2))*99, ham_emb=changed)
        self.assertGreater(np.max(abs(changed.h1-old_solving)), .2)
        np.testing.assert_allclose(physical_changed.h1, physical.h1, atol=1e-12)
        np.testing.assert_allclose(physical_changed.h2, physical.h2, atol=1e-12)
        # Energy evaluation must not mutate the NIB solving interaction.
        self.assertEqual(changed.h2[2, 0, 0, 3, 3], 0.)

    def test_incomplete_embedding_uses_half_independent_frozen_mean_field_core(self):
        from libdmet2.dmet.udmet import UDMET
        spec = ring_spec()
        bridge = self.bridge(spec, [1])
        native = UDMET(bridge['lattices'], bridge['mean_field'], [object()], None,
                       vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
        install_model_hooks(native, bridge, configuration(spec, [1]))
        coefficients = np.zeros((2, 4, 3))
        coefficients[:, :2, :2] = np.eye(2)
        coefficients[0, 2:, 2] = 1 / np.sqrt(2)
        coefficients[1, 2:, 2] = [np.cos(.3), np.sin(.3)]
        basis = coefficients.reshape(2, 2, 2, 3)
        ham = native.get_ham_emb(basis)
        physical = native.get_ham_dmet(0, None, None, ham_emb=ham)
        h1, interaction = physical_matrices(spec)
        full_rho = bridge['lattices'][0].expand(bridge['initial_density_r'])
        projected = np.asarray([c.T @ density @ c for c, density in zip(coefficients, full_rho)])
        omitted = np.asarray([density - c @ block @ c.T
                              for c, density, block in zip(coefficients, full_rho, projected)])
        omitted_charge = np.diagonal(omitted, axis1=-2, axis2=-1).sum(axis=0)
        frozen = np.asarray([c.T @ (np.diag(interaction @ omitted_charge) - interaction*density) @ c
                             for c, density in zip(coefficients, omitted)])
        expected = np.asarray([c.T @ h1 @ c for c in coefficients]) + .5*frozen
        weights = (np.array([1., 1., 0.])[:, None] + np.array([1., 1., 0.])[None, :]) / 2
        self.assertGreater(np.max(abs(frozen*weights)), .05)
        np.testing.assert_allclose(physical.h1, expected*weights, atol=1e-12)

    def test_supplied_density_has_truthful_metadata_and_physical_occupations(self):
        spec = honeycomb_spec()
        config = configuration(spec, [1, 2])
        with tempfile.TemporaryDirectory() as directory:
            supplied = np.repeat((np.eye(4)*.5)[None], 2, axis=0)
            bridge = build_model_bridge(spec, config, scratch_directory=directory,
                                        reference_density=supplied)
            self.assertEqual(bridge['initialization']['strategy'], 'provided_density')
            self.assertEqual(bridge['initialization']['applied_bias'], 0.)
            self.assertTrue(bridge['initialization']['requested_seed_ignored'])
            bad = supplied.copy()
            bad[:, 0, 0], bad[:, 1, 1] = 1.1, -.1
            with self.assertRaisesRegex(ValueError, 'eigenvalues'):
                build_model_bridge(spec, config, scratch_directory=directory, reference_density=bad)

    def test_u_only_matches_unmodified_native_nib_operator_and_energy_formula(self):
        from libdmet2.dmet.udmet import UDMET
        from pyscf import fci
        spec = ring_spec(onsite_u=2., intersite_v=0.)
        bridge = self.bridge(spec, [1])
        # Native supports local NIB; nearest-cell NIB is intentionally unimplemented.
        # These tensors are equivalent for U-only, giving an independent native control.
        bridge['mean_field']._eri = bridge['h2'][0].copy()
        native = UDMET(bridge['lattices'], bridge['mean_field'], [object()], None,
                       vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
        native.int_bath, native.use_hcore_as_emb_ham = False, True
        basis = np.repeat(np.eye(4).reshape(1, 2, 2, 4), 2, axis=0)
        native_ham = native.get_ham_emb(basis)
        native_energy, vector = fci.direct_uhf.kernel(tuple(native_ham.h1),
            tuple(native_ham.h2[[0, 2, 1]]), 4, (2, 2), tol=1e-12)
        rho = np.asarray(fci.direct_uhf.make_rdm1s(vector, 4, (2, 2)))
        expected = native.get_e_nib(0, rho, basis, native_ham, native_energy)
        install_model_hooks(native, bridge, configuration(spec, [1]))
        actual_ham = native.get_ham_emb(basis)
        np.testing.assert_allclose(actual_ham.h1, native_ham.h1, atol=1e-12)
        np.testing.assert_allclose(actual_ham.h2, native_ham.h2, atol=1e-12)
        physical = native.get_ham_dmet(0, rho, None, ham_emb=actual_ham)
        actual = fci.direct_uhf.energy(tuple(physical.h1), tuple(physical.h2[[0, 2, 1]]), vector, 4, (2, 2))
        self.assertAlmostEqual(actual, expected, places=11)

    def resolved_bridge(self, spec, options):
        from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request
        errors, config = validate_dmet_model_request(spec, {'execution_mode': 'translational', **options})
        self.assertEqual(errors, [])
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        return build_model_bridge(spec, config, scratch_directory=scratch.name), config

    def test_legacy_regular_ring_and_square_translation_preserves_graph_and_ids(self):
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec, _square_spec
        for spec, shape in ((_ring_spec(6), [2]), (_square_spec(4, 4), [2, 2])):
            with self.subTest(shape=shape):
                mapping = {site['id']: 100 + 3*site['id'] for site in spec['sites']}
                for site in spec['sites']:
                    site['id'] = mapping[site['id']]
                    site['epsilon'] = .35
                for bond in spec['bonds']:
                    bond['source'], bond['target'] = mapping[bond['source']], mapping[bond['target']]
                spec['sites'].reverse()
                bridge, _ = self.resolved_bridge(spec, {'impurity_shape': shape})
                self.assertEqual(bridge['metadata']['translation_source'], 'synthetic_regular_lattice')
                inverse = np.argsort(bridge['site_order'])
                h1, interaction = physical_matrices(spec)
                np.testing.assert_allclose(bridge['lattices'][0].expand(bridge['hcore_r'])[inverse][:, inverse], h1, atol=1e-12)
                np.testing.assert_allclose(bridge['interaction_matrix'].toarray()[inverse][:, inverse], interaction, atol=1e-12)

    def test_fractional_cell_filling_and_global_spin_are_exact(self):
        from libdmet2.dmet.rdmet import RDMET
        from libdmet2.dmet.udmet import UDMET
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec
        for reference, nelec in [('restricted', [2, 2]), ('unrestricted', [4, 2])]:
            with self.subTest(reference=reference):
                spec = _ring_spec(6)
                spec['nelec'] = nelec
                bridge, _ = self.resolved_bridge(spec, {'impurity_shape': [2], 'reference': reference})
                native = (RDMET if reference == 'restricted' else UDMET)(
                    bridge['lattices'], bridge['mean_field'], [object()], None,
                    vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
                expected = np.array(nelec) / 3
                if reference == 'restricted':
                    self.assertAlmostEqual(native.nelec, expected.sum())
                    self.assertEqual(bridge['initial_density_k'].shape, (3, 2, 2))
                    self.assertEqual(bridge['baseline_potential'].shape, (1, 2, 2))
                else:
                    np.testing.assert_allclose(native.nelec, expected, atol=1e-12)
                full = expand_density_to_site(bridge, bridge['initial_density_r'])
                np.testing.assert_allclose(np.trace(full, axis1=-2, axis2=-1), nelec[:1] if reference == 'restricted' else nelec)

    def test_restricted_jk_and_energy_equal_equal_spin_unrestricted_model(self):
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec
        spec = _ring_spec(6)
        restricted, _ = self.resolved_bridge(spec, {'impurity_shape': [2], 'reference': 'restricted'})
        unrestricted, _ = self.resolved_bridge(spec, {'impurity_shape': [2], 'reference': 'unrestricted'})
        np.testing.assert_allclose(restricted['initial_density_k'], unrestricted['initial_density_k'].sum(axis=0))
        np.testing.assert_allclose(restricted['baseline_potential'], unrestricted['baseline_potential'][:1])
        r_energy = restricted['mean_field'].energy_elec(dm_kpts=restricted['initial_density_k'])[0]
        u_energy = unrestricted['mean_field'].energy_elec(dm_kpts=unrestricted['initial_density_k'])[0]
        self.assertAlmostEqual(r_energy, u_energy, places=12)

    def test_interacting_bath_retains_projected_environment_u_for_both_references(self):
        from libdmet2.dmet.rdmet import RDMET
        from libdmet2.dmet.udmet import UDMET
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec
        for reference in ['restricted', 'unrestricted']:
            with self.subTest(reference=reference):
                spec = _ring_spec(4)
                bridge, config = self.resolved_bridge(spec, {
                    'impurity_shape': [2], 'reference': reference, 'interacting_bath': True})
                native = (RDMET if reference == 'restricted' else UDMET)(
                    bridge['lattices'], bridge['mean_field'], [object()], None,
                    vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
                install_model_hooks(native, bridge, config)
                spin = 1 if reference == 'restricted' else 2
                basis = np.repeat(np.eye(4).reshape(1, 2, 2, 4), spin, axis=0)
                ham = native.get_ham_emb(basis)
                physical = native.get_ham_dmet(0, None, None, ham_emb=ham)
                h2 = ham.h2[None] if ham.h2.ndim == 4 else ham.h2
                np.testing.assert_allclose(h2[:, 3, 3, 3, 3], 4.)
                energy_h2 = physical.h2[None] if physical.h2.ndim == 4 else physical.h2
                np.testing.assert_allclose(energy_h2[:, 3, 3, 3, 3], 0.)
                np.testing.assert_allclose(energy_h2[:, 0, 0, 0, 0], 4.)
                self.assertEqual(physical.restricted, reference == 'restricted')

    def test_restricted_uv_operators_match_equal_spin_unrestricted_projection(self):
        from libdmet2.dmet.rdmet import RDMET
        from libdmet2.dmet.udmet import UDMET
        # Low-level tensor identity also covers finite-graph U+V interacting baths;
        # the shared request validator chooses the allowed execution backend.
        for interacting in (False, True):
            operators = []
            for restricted in (True, False):
                with tempfile.TemporaryDirectory() as scratch:
                    spec = ring_spec()
                    config = configuration(spec, [1], guess='pm')
                    config.update(reference='restricted' if restricted else 'unrestricted',
                                  interacting_bath=interacting)
                    bridge = build_model_bridge(spec, config, scratch_directory=scratch)
                    native = (RDMET if restricted else UDMET)(
                        bridge['lattices'], bridge['mean_field'], [object()], None,
                        vcor=bridge['vcor'], chkfile=None, diis=False, **bridge['native_init_kwargs'])
                    install_model_hooks(native, bridge, config)
                    coeff = np.zeros((4, 3))
                    coeff[:2, :2] = np.eye(2)
                    coeff[2:, 2] = [np.cos(.3), np.sin(.3)]
                    basis = np.repeat(coeff.reshape(1, 2, 2, 3), 1 if restricted else 2, axis=0)
                    solving = native.get_ham_emb(basis)
                    energy = native.get_ham_dmet(0, None, None, ham_emb=solving)
                    operators.append((solving, energy))
            for r_op, u_op in zip(*operators):
                np.testing.assert_allclose(u_op.h1, np.repeat(r_op.h1[None], 2, axis=0), atol=1e-12)
                np.testing.assert_allclose(u_op.h2, np.repeat(r_op.h2[None], 3, axis=0), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
