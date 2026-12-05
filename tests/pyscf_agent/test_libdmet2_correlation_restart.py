import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyscf_agent.providers.libdmet.density_restart import serialize_density_state, state_metadata
from pyscf_agent.providers.libdmet2.correlation_restart import SCHEMA, load_correlation_seed
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
from tests.pyscf_agent.test_libdmet2_model_routing import model_request


class CorrelationRestartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        request = model_request()
        self.spec = request['model_hamiltonian']['spec']
        errors, self.cfg = validate_model_dmet_request(self.spec, request['solver']['options'])
        self.assertFalse(errors)
        n = self.cfg['site_count']
        meta = state_metadata(self.spec, self.cfg, converged=True)
        meta.update(provider='libdmet2', quality_passed=True)
        density = self.root / 'density.npz'
        density.write_bytes(serialize_density_state(meta, np.array([np.eye(n)*.5]*2), run_id='donor'))
        self.cfg['reference_density_source'] = {'path': str(density), 'sha256': hashlib.sha256(density.read_bytes()).hexdigest(), 'source_run_id': 'donor'}
        self.meta = {'schema': SCHEMA, 'provider': 'libdmet2', 'converged': True, 'quality_passed': True,
                     'source_run_id': 'donor', 'density_sha256': self.cfg['reference_density_source']['sha256'], 'site_order': list(range(n))}
        nimp = self.cfg['fragment_site_counts'][0]
        self.correction = np.array([np.diag(np.linspace(-.13,.17,nimp))]*2)
        self.baseline = np.ones_like(self.correction)*.1
        self.write_seed()

    def write_seed(self, correction=None):
        path = self.root / 'correction.npz'
        np.savez_compressed(path, metadata_json=json.dumps(self.meta),
                            correlation_potential=self.correction if correction is None else correction,
                            mean_field_baseline_potential=self.baseline,
                            effective_local_potential=self.baseline+self.correction)
        self.cfg['correlation_potential_source'] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'source_run_id': 'donor'}

    def load(self):
        return load_correlation_seed(self.spec, self.cfg, site_order=range(self.cfg['site_count']), shape=self.correction.shape, np=np)

    def test_only_auxiliary_correction_is_loaded(self):
        correction, provenance = self.load()
        np.testing.assert_array_equal(correction, self.correction)
        self.assertEqual(provenance['baseline_policy'], 'rebuild_target_hf_from_transferred_density')

    def test_rejects_raw_effective_potential_as_correction(self):
        self.write_seed(self.correction+self.baseline)
        with self.assertRaisesRegex(ValueError, 'exclude the source HF'):
            self.load()

    def test_rejects_checksum_and_mismatched_source_run(self):
        source = self.cfg['correlation_potential_source']
        source['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load()
        self.write_seed()
        self.cfg['correlation_potential_source']['source_run_id'] = 'other'
        with self.assertRaisesRegex(ValueError, 'same pinned source Run'):
            self.load()

    def test_rejects_wrong_density_pair_order_and_unqualified_source(self):
        for field, value in [('density_sha256', '0'*64), ('site_order', list(reversed(self.meta['site_order']))), ('quality_passed', False)]:
            old = self.meta[field]
            self.meta[field] = value
            self.write_seed()
            with self.assertRaisesRegex(ValueError, 'provenance or site ordering'):
                self.load()
            self.meta[field] = old

    def test_rejects_nonhermitian_and_nonfinite_arrays(self):
        for bad in [np.full_like(self.correction, np.nan), self.correction + np.triu(np.ones_like(self.correction), 1)]:
            self.write_seed(bad)
            with self.assertRaisesRegex(ValueError, 'finite, real Hermitian'):
                self.load()

    @unittest.skipUnless(importlib.util.find_spec('libdmet2'), 'optional native runtime')
    def test_native_bridge_adds_correction_to_target_hf_and_preserves_physical_hcore(self):
        from pyscf_agent.providers.libdmet2.model_hamiltonian import build_model_bridge
        # Use an asymmetric correction and target U/V distinct from the donor.
        target = copy.deepcopy(self.spec)
        for site in target['sites']:
            site['U'] += .6
        for bond in target['bonds']:
            bond['V'] = bond.get('V', 0) + .1
        cfg = copy.deepcopy(self.cfg)
        rho = np.array([np.eye(cfg['site_count'])*.5]*2)
        plain = copy.deepcopy(cfg)
        plain.pop('correlation_potential_source')
        base = build_model_bridge(target, plain, scratch_directory=self.root, reference_density=rho)
        self.meta['site_order'] = base['site_order'].tolist()
        self.write_seed()
        cfg['correlation_potential_source'] = self.cfg['correlation_potential_source']
        warm = build_model_bridge(target, cfg, scratch_directory=self.root, reference_density=rho)
        np.testing.assert_allclose(warm['vcor'].get(), base['baseline_potential'] + self.correction)
        np.testing.assert_allclose(warm['hcore_k'], base['hcore_k'])
        np.testing.assert_allclose(warm['baseline_potential'], base['baseline_potential'])
        np.testing.assert_allclose(warm['initial_correction'], self.correction)
