"""Explicit translated replica maps preserve full-site observable coverage."""
from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest

import numpy as np

from pyscf_agent.backend.model_hamiltonian.dmet_observables import assemble_dmet_local_observables


def observable_arrays(nsite, values):
    nimp = len(values)
    rdm2 = np.zeros((3, nimp, nimp, nimp, nimp))
    for i, value in enumerate(values):
        rdm2[2, i, i, i, i] = value
    return {'global_embedding_density_matrix_full': np.array([np.eye(nsite)*.5]),
            'fragment_density_matrix': np.array([np.eye(nimp)*.5]), 'fragment_spin_rdm2': rdm2}


class TranslationObservableTests(unittest.TestCase):
    def fixture(self, mapping=None, *, builder=False):
        spec = {'sites': [{'id': i, 'cell_index': [i], 'basis_index': 0} for i in range(6)], 'bonds': []}
        result = {'configuration': {'reference': 'restricted', 'execution_mode': 'translational',
                                   'translation_backend': 'builder_primitive_cell' if builder else 'native_lattice',
                                   'lattice_shape': [6], 'impurity_shape': [2]},
                  'fragments': [{'site_ids': [0, 1], 'translation_equivalent': True}]}
        if mapping is not None:
            result['native_evidence'] = {'metadata': {'translation_replica_site_ids': mapping}}
        return spec, result, observable_arrays(6, [.12, .34])

    def test_native_replica_map_covers_all_sites_in_local_array_order(self):
        spec, result, arrays = self.fixture([[0, 1], [4, 5], [2, 3]])
        value = assemble_dmet_local_observables(spec, result, arrays)
        self.assertEqual(value['double_occupancy'], [.12, .34, .12, .34, .12, .34])
        self.assertEqual(value['coverage']['double_occupancy_fraction'], 1.)
        self.assertEqual(value['coverage']['rdm2_fragment_count'], 3)
        self.assertEqual(value['coverage']['independent_fragment_count'], 1)

    def test_malformed_or_incomplete_mapping_is_rejected(self):
        for mapping in ([[0, 1], [2, 3]], [[0, 1], [2, 3], [4, 4]],
                        [[1, 0], [2, 3], [4, 5]], [[0, 1], [2, 3], [4, 9]],
                        [[0, 1], [2, 3, 4], [5]], [[0, 1], [2, 3], [4, 5.]]):
            with self.subTest(mapping=mapping):
                with self.assertRaisesRegex(ValueError, 'translation replica mapping'):
                    assemble_dmet_local_observables(*self.fixture(mapping))

    def test_absent_mapping_preserves_legacy_native_behavior(self):
        value = assemble_dmet_local_observables(*self.fixture())
        self.assertEqual(value['double_occupancy'], [.12, .34, None, None, None, None])

    def test_absent_mapping_preserves_legacy_builder_expansion(self):
        value = assemble_dmet_local_observables(*self.fixture(builder=True))
        self.assertEqual(value['double_occupancy'], [.12, .34, .12, .34, .12, .34])


@unittest.skipUnless(importlib.util.find_spec('libdmet2'), 'optional native namespace is not installed')
class NativeTranslationObservableTests(unittest.TestCase):
    def test_square_native_orbitals_and_replicas_follow_configured_fragment_order(self):
        from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request
        from pyscf_agent.providers.libdmet2.model_hamiltonian import build_model_bridge
        from tests.pyscf_agent.test_libdmet_dmet import _square_spec
        spec = _square_spec(4, 4)
        errors, config = validate_dmet_model_request(spec, {
            'execution_mode': 'translational', 'impurity_shape': [2, 2], 'reference': 'restricted'})
        self.assertEqual(errors, [])
        with tempfile.TemporaryDirectory() as scratch:
            bridge = build_model_bridge(spec, config, scratch_directory=scratch)
        configured = config['fragments'][0]['site_ids']
        self.assertEqual(configured, [0, 1, 4, 5])
        self.assertEqual(bridge['site_ids'][:4], configured)
        self.assertEqual(bridge['reference_density_seed'].shape, (1, 4, 4))
        replicas = bridge['metadata']['translation_replica_site_ids']
        self.assertEqual(replicas[0], configured)
        self.assertEqual(sorted(site for row in replicas for site in row), list(range(16)))
        result = {'configuration': config, 'fragments': [{**config['fragments'][0], 'translation_equivalent': True}],
                  'native_evidence': {'metadata': bridge['metadata']}}
        values = [.11, .22, .33, .44]
        observed = assemble_dmet_local_observables(spec, result, observable_arrays(16, values))
        expected = [values[int((site['y'] % 2)*2 + site['x'] % 2)] for site in spec['sites']]
        self.assertEqual(observed['double_occupancy'], expected)

    def test_real_restricted_and_unrestricted_free_ring_has_complete_double_occupancy(self):
        from pyscf_agent.providers.libdmet2.model import run_hubbard_dmet
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec
        spec = _ring_spec(6, onsite_u=0.)
        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as scratch:
                result = run_hubbard_dmet(copy.deepcopy(spec), {
                    'execution_mode': 'translational', 'impurity_shape': [2], 'reference': reference,
                    'max_iterations': 2, 'solver_max_memory_mb': 1000,
                }, scratch_directory=scratch, collect_local_rdms=True)
            observed = assemble_dmet_local_observables(spec, result, result['_transient_dmet_arrays'])
            self.assertEqual(observed['coverage']['double_occupancy_fraction'], 1.)
            np.testing.assert_allclose(observed['double_occupancy'], [.25]*6, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
