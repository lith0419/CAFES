"""Exercise saved molecular Studies across real planning and worker boundaries."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.application.background import inspect_invocation
from pyscf_agent.executors import LocalProcessExecutor
from tests.computational_study_agent.test_study_background import inline_launcher


@unittest.skipUnless(importlib.util.find_spec('pyscf'), 'PySCF runtime required')
class MolecularReviewLifecycleTests(unittest.TestCase):
    def test_invalid_review_cannot_be_saved_as_ready_to_run(self):
        spec = {'name': 'invalid-review', 'system_type': 'molecular',
                'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g',
                              'method': 'casscf', 'active_space': {
                                  'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1],
                                  'approved': False}}, 'observables': ['energy']}
        with tempfile.TemporaryDirectory() as tmp:
            service = StudyApplicationService()
            prepared = service.prepare_study(spec, work_dir=tmp)
            study_id = prepared['study_id']
            report = service.load_report(study_id, work_dir=tmp)
            plan = report['adaptive']['direct_active_space_review_plan']
            plan['cases'][0]['request']['runtime'] = {'conv_toll': 1e-8}
            service._save_report(report, work_dir=tmp)
            path = Path(tmp) / study_id / 'study-report.json'
            previous = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'conv_toll'):
                service.review_study(study_id, 'approve_active_space', work_dir=tmp,
                                     case_ids=[plan['cases'][0]['case_id']],
                                     plan_kind='direct_casscf_review')
            self.assertEqual(path.read_bytes(), previous)
            self.assertIsNone(inspect_invocation(path.parent))

    def test_static_study_runs_every_case_after_active_space_review(self):
        window = {'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1]}
        for active_space, first_status in ((window, 'active_space_review'), (None, 'active_space_probe')):
            cas = {} if active_space is None else {'active_space': active_space}
            spec = {'name': 'mixed-methods', 'system_type': 'molecular', 'observables': ['energy'],
                    'base_task': {'atom': 'H 0 0 0; H 0 0 0.9', 'basis': '6-31g', 'method': 'hf'},
                    'case_design': {'mode': 'cases', 'cases': [
                        {'request_updates': {'method': 'hf'}},
                        {'request_updates': {'method': 'casci', **cas}},
                        {'request_updates': {'method': 'ccsd'}},
                        {'request_updates': {'method': 'casscf', **cas}}]}}
            with self.subTest(first_status), tempfile.TemporaryDirectory() as tmp:
                service = StudyApplicationService(task_executor=LocalProcessExecutor(wall_time_seconds=60))
                service._study_launcher = inline_launcher(service)
                prepared = service.prepare_study(spec, work_dir=tmp)
                self.assertEqual(prepared['status'], first_status)
                study_id = prepared['study_id']
                if active_space is None:
                    service.start_study(study_id, work_dir=tmp)
                for case_id, ready in (('case-0002', False), ('case-0004', True)):
                    review = service.review_study(
                        study_id, 'approve_active_space', work_dir=tmp, case_ids=[case_id])
                    self.assertEqual(review['can_run'], ready)
                service.start_study(study_id, work_dir=tmp)
                self.assertIsNone(inspect_invocation(Path(tmp) / study_id)['error'])
                report = service.open_study(study_id, work_dir=tmp)['report']
                self.assertEqual(report['status'], 'succeeded')
                self.assertEqual(
                    [(case['request']['method'], case['task_report']['execution_status']) for case in report['cases']],
                    [(method, 'succeeded') for method in ('hf', 'casci', 'ccsd', 'casscf')])
                # A review changes the orbital choice, never the requested calculation.
                self.assertFalse(any('post_cas' in case['request'] for case in report['cases']))

    def test_adaptive_review_resume_collect_and_plot(self):
        spec = {
            'name': 'n2-review-lifecycle', 'study_mode': 'adaptive',
            'system_type': 'molecular', 'objective': 'Scan N2 through active-space review',
            'base_task': {'atom': 'N 0 0 0; N 0 0 1.1', 'basis': 'sto-3g',
                          'method': 'hf', 'restricted': True,
                          # The lifecycle assumes a singlet throughout the scan.
                          'solver': {'name': 'fci', 'options': {'total_spin': 0}}},
            'case_design': {'mode': 'grid', 'variables': {'bond_factor': [1.0, 1.6, 1.8]},
                            'template': {'request_updates': {
                                'atom': 'N 0 0 0; N 0 0 $(1.1 * bond_factor)'}}},
            'observables': ['energy'],
            'resource_policy': {'determinant_review_threshold': 100},
        }
        with tempfile.TemporaryDirectory() as tmp:
            service = StudyApplicationService(task_executor=LocalProcessExecutor(wall_time_seconds=60))
            service._study_launcher = inline_launcher(service)
            prepared = service.prepare_study(spec, work_dir=tmp)
            study_id = prepared['study_id']
            directory = Path(tmp) / study_id

            def start():
                service.start_study(study_id, work_dir=tmp)
                invocation = inspect_invocation(directory)
                self.assertIsNone(invocation['error'], invocation['error'])

            start()
            pending = service.open_study(study_id, work_dir=tmp)['report']
            self.assertEqual(pending['status'], 'pending_review')
            workflow = pending['adaptive']['workflow']
            self.assertEqual(workflow['stage'], 'active_space_review_required')
            self.assertEqual(workflow['completed_case_ids'], [])
            self.assertIsNone(pending['adaptive']['refined_report'])
            self.assertEqual(service.collect_saved_study(study_id, work_dir=tmp)['status'], 'pending_review')
            initial_files = {p: p.read_bytes() for p in directory.glob('initial-scan/**/job-request.json')}
            self.assertEqual(len(initial_files), 3)
            partial = service.review_study(study_id, 'approve_active_space', work_dir=tmp,
                                          case_ids=workflow['pending_case_ids'][:1], plan_kind='refined')
            self.assertFalse(partial['can_run'])
            self.assertEqual(partial['workflow']['pending_case_ids'], workflow['pending_case_ids'][1:])
            with self.assertRaisesRegex(ValueError, 'requires approval'):
                service.start_study(study_id, work_dir=tmp)
            review = service.review_study(study_id, 'approve_active_space', work_dir=tmp,
                                         case_ids=workflow['pending_case_ids'][1:], plan_kind='refined')
            self.assertTrue(review['can_run'])
            self.assertTrue(review['plan']['cost_estimate']['approved'])
            # Approval must survive collection and reopening before Run.
            service.collect_saved_study(study_id, work_dir=tmp)
            self.assertTrue(service.open_study(study_id, work_dir=tmp)['report']['pending_review']['can_run'])
            # Historical versions saved only the approved CAS subset. Starting
            # that receipt must still execute the complete unstarted stage.
            legacy = service.load_report(study_id, work_dir=tmp)
            legacy['pending_review']['plan']['cases'] = [
                case for case in legacy['pending_review']['plan']['cases']
                if case['request']['method'] == 'casscf']
            service._save_report(legacy, work_dir=tmp)
            start()
            report = service.collect_saved_study(study_id, work_dir=tmp)
            self.assertEqual(report['status'], 'succeeded', report['summary'])
            self.assertEqual(report['study_id'], study_id)
            self.assertEqual(len(report['comparison_table']), 3)
            self.assertEqual({row['method'] for row in report['comparison_table']}, {'ccsd_t', 'casscf'})
            self.assertNotIn('pending_review', report)
            self.assertEqual(initial_files, {p: p.read_bytes() for p in initial_files})
            submitted = {p: p.read_bytes() for p in directory.rglob('job-request.json')}
            self.assertEqual(len(submitted), 6)
            collected = service.collect_saved_study(study_id, work_dir=tmp)
            self.assertEqual(collected['comparison_table'], report['comparison_table'])
            self.assertEqual(submitted, {p: p.read_bytes() for p in directory.rglob('job-request.json')})
            for path in directory.rglob('job-request.json'):
                request = json.loads(json.loads(path.read_text())['request'])
                self.assertNotIn('audit_summary', request.get('active_space', {}))
            suggestions = service.suggest_postprocessing(report)
            self.assertTrue(suggestions)
            plots = service.run_postprocessing(report, specs=suggestions[:1])
            self.assertTrue(any(item['kind'] == 'postprocess-plot' for item in plots['artifacts']))


if __name__ == '__main__':
    unittest.main()
