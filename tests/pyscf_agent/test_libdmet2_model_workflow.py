"""Bounded native model workflow regression: one 2x2 U+V DMET iteration."""

import builtins
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.backend.state import default_state
from pyscf_agent.backend.workflow import run_workflow_sequential
from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
from pyscf_agent.result_quality import evaluate_quality_checks
from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec, _ring_spec


@unittest.skipUnless(libdmet2_availability().get('model_dmet_available'),
                     'requires native libDMET2 model API')
class NativeLibDMET2ModelWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import lib

        previous_threads = lib.num_threads()
        lib.num_threads(1)
        cls.addClassCleanup(lib.num_threads, previous_threads)
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name).resolve()
        spec = _periodic_honeycomb_spec(2, 2)
        for site in spec['sites']:
            site['U'] = 2.0
        for bond in spec['bonds']:
            bond['V'] = bond['effective_V'] = 0.4
        request = {
            'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
            'embedding': {'provider': 'libdmet2'},
            'solver': {'name': 'dmet', 'options': {
                'reference': 'unrestricted', 'reference_density_guess': 'af',
                'reference_density_bias': 0.2, 'execution_mode': 'translational',
                'impurity_shape': [1, 2], 'interacting_bath': False,
                'impurity_solver': 'fci', 'bath_spin_dimension_policy': 'max',
                'impurity_solver_options': {'smearing': True, 'beta': 1000.0},
                'max_iterations': 1, 'correlation_potential_mixing': 0.2,
                'solver_max_memory_mb': 1000, 'solver_max_cycle': 200,
            }},
            'analysis': {'outputs': ['energy', 'density', 'double_occupancy',
                                     'spin_correlation', 'charge_correlation']},
        }
        state = default_state(json.dumps(request), work_dir=str(cls.root))
        state['max_retries'] = 0
        original_import = builtins.__import__

        def import_without_legacy(name, *args, **kwargs):
            level = kwargs.get('level', args[3] if len(args) > 3 else 0)
            if level == 0 and (name == 'libdmet' or name.startswith('libdmet.')):
                raise AssertionError('New model workflow must not import native legacy libdmet')
            return original_import(name, *args, **kwargs)

        with mock.patch('pyscf_agent.providers.libdmet.run_hubbard_dmet',
                        side_effect=AssertionError('legacy fallback is forbidden')) as old_run, \
             mock.patch('pyscf_agent.providers.libdmet.module.libdmet_availability',
                        side_effect=AssertionError('legacy dependency is not required')) as old_probe, \
             mock.patch('builtins.__import__', side_effect=import_without_legacy):
            cls.state = run_workflow_sequential(state)
        old_run.assert_not_called()
        old_probe.assert_not_called()
        cls.report = cls.state['task_report']
        cls.artifacts = cls.report['artifacts']
        cls.by_kind = {}
        for artifact in cls.artifacts:
            cls.by_kind.setdefault(artifact['kind'], []).append(artifact)

    def test_unconverged_candidate_is_not_scientific_success(self):
        self.assertEqual(self.report['execution_status'], 'unconverged')
        self.assertEqual(self.state['retry_count'], 0)
        result = json.loads(Path(self.by_kind['dmet_result'][0]['path']).read_text())
        quality = evaluate_quality_checks(result['quality_checks'])
        self.assertFalse(quality['publication_eligible'])
        self.assertNotEqual(quality['quality_status'], 'passed')
        evidence = [decision['details'] for decision in self.report['gate_decisions']
                    if 'publication_eligible' in decision.get('details', {})]
        self.assertTrue(evidence)
        self.assertTrue(all(item['publication_eligible'] is False for item in evidence))
        self.assertEqual(result['provider'], 'libdmet2')
        self.assertFalse(result['converged'])
        self.assertEqual(result['iteration_history']['iteration_count'], 1)
        self.assertAlmostEqual(result['energy'], 8 * result['energy_per_site'], places=10)
        self.assertTrue(np.isfinite(result['energy']))
        self.assertTrue(result['quality_checks'])

    def test_native_artifacts_and_complex_numerical_arrays_persist(self):
        required = {'dmet_result', 'dmet_iteration_history', 'dmet_numerical_arrays',
                    'dmet_mean_field_state', 'dmet_output_log', 'dmet_checkpoint',
                    'generated_input', 'structured_results'}
        self.assertTrue(required <= set(self.by_kind), required - set(self.by_kind))
        for artifact in self.artifacts:
            path = Path(artifact['path'])
            self.assertTrue(path.is_file(), path)
            self.assertTrue(path.resolve().is_relative_to(self.root))
        checkpoints = self.by_kind['dmet_checkpoint']
        self.assertTrue(any(Path(item['path']).suffix == '.h5' for item in checkpoints))
        self.assertTrue(any(Path(item['path']).name == 'scientific-evidence.json' for item in checkpoints))
        self.assertTrue(all(item['restart_supported'] is False for item in checkpoints))
        with np.load(self.by_kind['dmet_numerical_arrays'][0]['path'], allow_pickle=False) as arrays:
            self.assertEqual(arrays['mean_field_density_matrix'].shape, (2, 8, 8))
            self.assertEqual(arrays['global_embedding_density_matrix_full'].shape, (2, 8, 8))
            self.assertEqual(arrays['fragment_spin_rdm2'].shape, (3, 4, 4, 4, 4))
            np.testing.assert_allclose(np.trace(arrays['mean_field_density_matrix'], axis1=-2, axis2=-1),
                                       [4, 4], atol=1e-7)
        log = Path(self.by_kind['dmet_output_log'][0]['path']).read_text()
        self.assertIn('ITERATION', log)

    def test_export_and_observables_keep_provider_and_site_layout(self):
        exported = Path(self.by_kind['generated_input'][0]['path']).read_text()
        self.assertIn("embedding_provider='libdmet2'", exported)
        result = json.loads(Path(self.by_kind['structured_results'][0]['path']).read_text())
        self.assertEqual(result['reference'], 'libdmet2_unrestricted')
        observables = result['dmet_local_observables']
        self.assertEqual(observables['site_ids'], list(range(8)))
        self.assertAlmostEqual(sum(observables['density']), 8.0, delta=1e-3)
        self.assertEqual(len(observables['double_occupancy']), 8)
        self.assertTrue(all(value is not None for value in observables['double_occupancy']))
        self.assertFalse(result.get('artifact_errors'))


@unittest.skipUnless(libdmet2_availability().get('model_dmet_available'),
                     'requires native libDMET2 model API')
class GeneralModelWorkflowTests(unittest.TestCase):
    def test_general_requests_keep_observables_and_scientific_status_through_workflow(self):
        from pyscf import lib

        previous_threads = lib.num_threads()
        lib.num_threads(1)
        self.addCleanup(lib.num_threads, previous_threads)
        cases = []
        for reference, solver in (('restricted', 'ccsd'), ('unrestricted', 'fci')):
            spec = _ring_spec(4, onsite_u=2.)
            spec['boundary'] = 'open'
            spec['bonds'] = spec['bonds'][:-1]
            for bond in spec['bonds']:
                bond['V'] = bond['effective_V'] = .4
            options = {'execution_mode': 'finite_graph', 'reference': reference,
                       'impurity_solver': solver, 'max_iterations': 1,
                       'fragments': [{'fragment_id': 'small', 'site_ids': [0]},
                                     {'fragment_id': 'large', 'site_ids': [3, 1, 2]}]}
            cases.append((reference+'_'+solver, spec, options, False))
        for sites, impurity, reference, nelec in ((6, 2, 'restricted', [1, 1]),
                                                  (8, 4, 'unrestricted', [3, 1])):
            spec = _ring_spec(sites, onsite_u=0.)
            spec['nelec'] = nelec
            options = {'execution_mode': 'translational', 'reference': reference,
                       'impurity_shape': [impurity], 'max_iterations': 3}
            cases.append((reference+'_free', spec, options, True))
        for name, spec, options, expected_converged in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                request = {'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
                    'embedding': {'provider': 'libdmet2'}, 'solver': {'name': 'dmet', 'options': options},
                    'analysis': {'outputs': ['energy', 'density', 'double_occupancy',
                                             'spin_correlation', 'charge_correlation']}}
                state = default_state(json.dumps(request), work_dir=directory)
                state['max_retries'] = 0
                with mock.patch('pyscf_agent.providers.libdmet.run_hubbard_dmet',
                                side_effect=AssertionError('No legacy solver fallback')):
                    state = run_workflow_sequential(state)
                report = state['task_report']
                artifacts = {item['kind']: item for item in report['artifacts']}
                self.assertIn('dmet_result', artifacts, report)
                result = json.loads(Path(artifacts['dmet_result']['path']).read_text())
                structured = json.loads(Path(artifacts['structured_results']['path']).read_text())
                self.assertEqual(result['converged'], expected_converged)
                self.assertEqual(evaluate_quality_checks(result['quality_checks'])['publication_eligible'],
                                 expected_converged)
                self.assertEqual(result['impurity_solver'], options.get('impurity_solver', 'fci'))
                self.assertEqual(structured['reference'], 'libdmet2_'+options['reference'])
                observables = structured['dmet_local_observables']
                self.assertEqual(observables['site_ids'], list(range(len(spec['sites']))))
                self.assertAlmostEqual(sum(observables['density']), sum(spec['nelec']), delta=1e-4)
                self.assertTrue(all(value is not None for value in observables['double_occupancy']))
                self.assertFalse(structured.get('artifact_errors'))
                with np.load(artifacts['dmet_numerical_arrays']['path'], allow_pickle=False) as arrays:
                    np.testing.assert_allclose(np.trace(arrays['mean_field_density_matrix'], axis1=-2, axis2=-1),
                                               spec['nelec'], atol=1e-7)
                if options['execution_mode'] == 'finite_graph':
                    self.assertEqual([f['site_ids'] for f in result['fragments']], [[0], [3, 1, 2]])
                    self.assertAlmostEqual(result['energy'], sum(f['energy'] for f in result['fragments']), places=10)


if __name__ == '__main__':
    unittest.main()
