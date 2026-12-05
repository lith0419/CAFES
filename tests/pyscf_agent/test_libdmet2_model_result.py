"""Model result gates, density provenance and Study provider separation."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from computational_study_agent.dmet_branches import case_identity
from computational_study_agent.validation import validate_study_plan
from pyscf_agent.providers.libdmet.density_restart import serialize_density_state
from pyscf_agent.providers.libdmet2.model import _assemble_result, _REQUIRED_NATIVE_CHECKS, run_hubbard_dmet
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
from tests.pyscf_agent.test_libdmet2_model_routing import model_request


def fixture():
    request = model_request()
    spec = request['model_hamiltonian']['spec']
    errors, configuration = validate_model_dmet_request(spec, request['solver']['options'])
    if errors:
        raise AssertionError(errors)
    n = configuration['site_count']
    arrays = {
        'mean_field_density_matrix': np.array([np.eye(n) * .5] * 2),
        'global_embedding_density_matrix_full': np.array([np.eye(n) * .5] * 2),
        'fragment_density_matrix': np.array([np.eye(4) * .5] * 2),
        'embedding_basis': np.zeros((2, n // 4, 4, 8)),
        'fragment_spin_rdm2': np.zeros((3, 4, 4, 4, 4)),
    }
    raw = {'converged': True, 'energy_per_site': -.5, 'energy_per_cell': -2.,
           'iteration_records': [{'energy_change': 0., 'mean_field_rdm1_change_max_abs': 0., 'density_fit_error': 1.}],
           'scientific_checks': [{'id': name, 'required': True, 'category': 'constraint',
                                  'observed': True, 'expected': True, 'operator': 'equal', 'source': 'fixture'}
                                 for name in sorted(_REQUIRED_NATIVE_CHECKS)]}
    return spec, configuration, arrays, raw


def assemble(spec, configuration, arrays, raw, collect_local_rdms=True):
    return _assemble_result(raw, arrays, {'path': '/tmp/native.log'}, [], spec, configuration,
                            None, {'source_sha256': 'a' * 64}, collect_local_rdms=collect_local_rdms)


class ModelResultTests(unittest.TestCase):
    def test_unequal_finite_fragments_and_restricted_spin_convention(self):
        from tests.pyscf_agent.test_libdmet_dmet import _ring_spec
        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference):
                spec = _ring_spec(6, 2)
                errors, cfg = validate_model_dmet_request(spec, {
                    'execution_mode': 'finite_graph', 'reference': reference,
                    'fragments': [{'fragment_id': 'small', 'site_ids': [0, 1]},
                                  {'fragment_id': 'large', 'site_ids': [2, 3, 4, 5]}]})
                self.assertFalse(errors)
                nspin = 1 if reference == 'restricted' else 2
                arrays = {'mean_field_density_matrix': np.array([np.eye(6)*.5]*2),
                          'global_embedding_density_matrix_full': np.array([np.eye(6)*.5]*nspin)}
                for index, nimp in enumerate((2, 4), 1):
                    arrays[f'fragment_{index}_density_matrix'] = np.array([np.eye(nimp)*.5]*nspin)
                    arrays[f'fragment_{index}_spin_rdm2'] = np.zeros((3, nimp, nimp, nimp, nimp))
                    arrays[f'fragment_{index}_embedding_basis'] = np.array([np.eye(6)]*nspin)
                raw = fixture()[3]
                raw.update(energy_total=-3., fragments=[{'fragment_id': 'small', 'energy': -1.},
                                                       {'fragment_id': 'large', 'energy': -2.}])
                result = assemble(spec, cfg, arrays, raw)
                self.assertTrue(result['converged'])
                self.assertEqual(result['fragment_count'], 2)
                self.assertEqual(result['fragment_electron_count'], 6.)
                self.assertEqual(result['fragments'][1]['spin_population']['nbeta'], 2.)
                self.assertEqual(result['energy_normalization'], 'finite_graph_fragment_partition')
                self.assertNotIn('smearing', result)
                raw['fragments'][1]['energy'] += .1
                self.assertFalse(assemble(spec, cfg, arrays, raw)['converged'])

    def test_model_contract_import_does_not_load_either_native_library(self):
        script = """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('libdmet', 'libdmet2'):
            raise AssertionError('native library imported during contract validation')
sys.meta_path.insert(0, Block())
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
import json
r = json.loads(sys.stdin.read())
assert not validate_model_dmet_request(r['model_hamiltonian']['spec'], r['solver']['options'])[0]
"""
        result = subprocess.run([sys.executable, '-c', script], input=json.dumps(model_request()), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_energy_normalization_and_diagnostic_fit_do_not_redefine_convergence(self):
        spec, cfg, arrays, raw = fixture()
        result = assemble(spec, cfg, arrays, raw)
        self.assertTrue(result['converged'])
        self.assertEqual(result['energy'], -.5 * cfg['site_count'])
        self.assertEqual(result['fragments'][0]['energy'], -2.)
        self.assertEqual(result['mean_field_state']['provider'], 'libdmet2')
        self.assertTrue(result['mean_field_state']['quality_passed'])
        self.assertEqual(result['iteration_history']['convergence_contract']['energy_measure'], 'energy_per_cell')

    def test_missing_optionalized_or_failed_native_evidence_prevents_success(self):
        for change in ('missing', 'optional', 'failed'):
            with self.subTest(change=change):
                spec, cfg, arrays, raw = fixture()
                if change == 'missing':
                    raw['scientific_checks'].pop()
                elif change == 'optional':
                    raw['scientific_checks'][0]['required'] = False
                else:
                    raw['scientific_checks'][0]['observed'] = False
                result = assemble(spec, cfg, arrays, raw)
                self.assertFalse(result['converged'])
                self.assertFalse(result['mean_field_state']['quality_passed'])
                self.assertTrue(np.isfinite(result['energy']))

    def test_invalid_spin_density_or_requested_rdm_cannot_be_published(self):
        for key in ('mean_field_density_matrix', 'fragment_density_matrix', 'fragment_spin_rdm2'):
            with self.subTest(key=key):
                spec, cfg, arrays, raw = fixture()
                arrays[key] = arrays[key][0]
                with self.assertRaises(ValueError):
                    assemble(spec, cfg, arrays, raw)

    def test_wrapper_passes_verified_density_and_records_source_provider(self):
        spec, cfg, arrays, raw = fixture()
        source = assemble(spec, cfg, arrays, raw)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'density.npz'
            path.write_bytes(serialize_density_state(source['mean_field_state'], arrays['mean_field_density_matrix'], run_id='source'))
            request = model_request()
            options = request['solver']['options']
            options['reference_density_source'] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'source_run_id': 'source'}
            with mock.patch('pyscf_agent.providers.libdmet2.model._availability', return_value={}), \
                 mock.patch('pyscf_agent.providers.libdmet2.model_adapter.run_model_dmet', return_value=(raw, arrays, {'path': str(Path(directory) / 'native.log')}, [])) as native:
                result = run_hubbard_dmet(spec, options, scratch_directory=directory)
            np.testing.assert_allclose(native.call_args.kwargs['reference_density'], arrays['mean_field_density_matrix'])
            self.assertEqual(result['reference_density_initialization']['source_provider'], 'libdmet2')
            self.assertEqual(result['reference_density_initialization']['transfer'], 'mean_field_density_only')


class ModelStudyTests(unittest.TestCase):
    def test_deferred_density_source_keeps_explicit_beta_transfer_policy(self):
        from computational_study_agent.dmet_continuation import resolve_dmet_density
        from computational_study_agent.schema import StudyCase
        request = model_request()
        request['solver']['options']['reference_density_source'] = {
            'source_case_id': 'donor', 'allow_beta_change': True}
        case = StudyCase.from_dict({'case_id': 'target', 'request': request})
        state = {'cases': {'donor': {'task_report': {
            'execution_status': 'succeeded', 'run_id': 'source',
            'structured_results': {'converged': True},
            'artifacts': [{'kind': 'dmet_mean_field_state', 'path': '/tmp/source.npz', 'sha256': 'a'*64}],
        }}}}
        self.assertIsNone(resolve_dmet_density(case, state))
        self.assertIs(case.request['solver']['options']['reference_density_source']['allow_beta_change'], True)

    def test_study_expansion_preserves_model_provider(self):
        from computational_study_agent.planner import build_study_plan
        request = model_request()
        plan = build_study_plan({'name': 'libdmet2-model', 'system_type': 'model_hamiltonian',
            'base_model_spec': request['model_hamiltonian']['spec'],
            'base_task': {'solver': request['solver'], 'embedding': request['embedding']},
            'sweep': {'U': [2], 'V': [.4]}, 'observables': ['energy']})
        self.assertEqual(plan.cases[0].request['embedding']['provider'], 'libdmet2')
        self.assertFalse([i for i in validate_study_plan(plan) if i.severity == 'error'])

    def test_study_enforces_selected_provider_contract(self):
        plan = {'system_type': 'model_hamiltonian', 'cases': [{'case_id': 'one', 'request': model_request()}], 'observables': ['energy']}
        self.assertFalse([i for i in validate_study_plan(plan) if i.severity == 'error'])
        plan['cases'][0]['request']['solver']['options']['impurity_solver'] = 'unsupported'
        self.assertTrue(any('impurity_solver must' in i.message for i in validate_study_plan(plan)))
        plan['cases'][0]['request']['embedding']['provider'] = 'typo'
        self.assertTrue(any('Unsupported model DMET provider' in i.message for i in validate_study_plan(plan)))

    def test_automatic_branch_comparison_keeps_providers_separate(self):
        legacy = {'request': model_request('libdmet')}
        native = {'request': model_request('libdmet2')}
        self.assertNotEqual(case_identity(legacy)['family'], case_identity(native)['family'])
        self.assertNotEqual(case_identity(legacy)['point_id'], case_identity(native)['point_id'])
        implicit = copy.deepcopy(legacy)
        implicit['request'].pop('embedding')
        self.assertEqual(case_identity(legacy), case_identity(implicit))


if __name__ == '__main__':
    unittest.main()
