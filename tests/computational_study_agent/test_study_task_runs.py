from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.execution_receipts import StudyExecutionInterrupted
from pyscf_agent.schema_contracts import ADAPTIVE_STUDY_REPORT_SCHEMA
from tests.computational_study_agent.test_retry_collection import Remote, plan_for_service


class ResultExecutor(Remote):
    def collect_independent_tasks(self, batches):
        result = super().collect_independent_tasks(batches)
        for report in result.reports.values():
            report['structured_results']['final_energy'] = -float(self.submit_count)
        return result


class StudyTaskRunTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.plan = plan_for_service()
        self.executor = ResultExecutor(fail_first=False)
        self.service = StudyApplicationService(task_executor=self.executor)
        self.study_dir = self.root / self.plan.study_id

    def initial(self):
        return self.service.run_study(self.plan, work_dir=str(self.root))

    def subset(self, index=0, *, kind='static'):
        plan = self.plan.to_dict()
        plan['cases'] = [plan['cases'][index]]
        plan['_review_kind'] = kind
        return plan

    def retry(self, index=0, **kwargs):
        return self.service.run_study(self.subset(index), work_dir=str(self.root), resume=False, **kwargs)

    def collect(self):
        return StudyApplicationService(task_executor=self.executor).collect_study(
            self.plan.study_id, work_dir=str(self.root),
        )

    def persisted(self, name='study-report.json'):
        return json.loads((self.study_dir / name).read_text())

    def test_subset_retry_keeps_study_identity_and_only_replaces_selected_run(self):
        first = self.initial()
        old = first.cases[0]['task_report']
        old_path = Path(old['work_dir']) / old['run_id'] / 'task-report.json'
        old_bytes = old_path.read_bytes()
        second = self.retry()
        self.assertEqual(first.study_id, second.study_id)
        self.assertEqual([p.name for p in self.root.iterdir()], [self.plan.study_id])
        self.assertEqual([task.task_id for task in self.executor.submissions[-1]], ['case-0001'])
        self.assertNotEqual(first.cases[0]['execution']['run_id'], second.cases[0]['execution']['run_id'])
        self.assertEqual(first.cases[1], second.cases[1])
        self.assertEqual([case['attempt_count'] for case in second.cases], [2, 1])
        self.assertEqual(old_bytes, old_path.read_bytes())
        state = self.persisted('study-state.json')
        self.assertNotIn('parent_study', state)
        changed, kept = (state['cases'][key] for key in ('case-0001', 'case-0002'))
        self.assertEqual((changed['current_result'], kept['current_result']), (1, 0))
        before, after = changed['runs']
        self.assertEqual(before['run_id'], old['run_id'])
        self.assertNotEqual(before['task_report_ref'], after['task_report_ref'])
        self.assertEqual(changed['task_report_ref'], after['task_report_ref'])
        for index, run in enumerate(changed['runs']):
            self.assertEqual(run['status'], 'succeeded')
            result_path = Path(run['task_report_ref']['path'])
            self.assertFalse(result_path.is_absolute())
            self.assertTrue((self.study_dir / result_path).is_file())
            self.assertEqual(run['job_id'], 'batch-test:case-0001')
            self.assertEqual(run['submitted_request'], json.loads(self.executor.submissions[index][0].request))
            self.assertFalse(Path(run['receipt_path']).is_absolute())
            self.assertTrue((self.study_dir / run['receipt_path']).is_file())
            self.assertNotIn('task_report', run)
        self.assertNotIn('runs', second.cases[0])
        self.assertTrue(all('task_reference' not in case for case in second.cases))
        self.assertEqual(len(self.persisted('study-plan.json')['cases']), 2)
        self.assertEqual(len(second.comparison_table), 2)

        report_time = (self.study_dir / 'study-report.json').stat().st_mtime_ns
        for case in second.cases:
            task = case['task_report']
            path = Path(task['work_dir']) / task['run_id'] / 'task-report.json'
            self.assertGreaterEqual(report_time, path.stat().st_mtime_ns)

        # A stale browser snapshot must not overwrite the first retry.
        third = self.retry(1, study_report=first.to_dict())
        self.assertEqual(third.cases[0]['task_report']['structured_results']['final_energy'], -2.0)
        self.assertEqual(third.cases[0], second.cases[0])
        self.assertEqual([case['attempt_count'] for case in third.cases], [2, 2])
        self.assertEqual(third.status, 'succeeded')
        self.assertEqual(self.executor.submit_count, 3)

    def test_review_action_uses_study_identity_for_repeated_preparations(self):
        report = self.initial().to_dict()
        for action in ('increase_recovery_max_cycle', 'try_fci_recovery'):
            result = self.service.apply_review_action(
                action, study_state=report, plan=self.plan.to_dict(),
                case_ids=['case-0001'], plan_kind='static',
            )
            self.assertEqual(result['plan']['study_id'], self.plan.study_id)
            self.assertEqual([case['case_id'] for case in result['plan']['cases']], ['case-0001'])
            self.assertNotIn('_adaptive_parent_study_id', result['plan'])

    def test_copied_study_reads_its_own_artifacts_and_receipts(self):
        original = self.initial().to_dict()
        self.assertEqual(self.persisted()['execution']['checkpoint'], 'study-state.json')
        for legacy in (False, True):
            copied = shutil.copytree(self.study_dir, self.root / str(legacy) / self.plan.study_id)
            if legacy:
                # Older reports and checkpoints reference the original absolute directory.
                (copied / 'study-report.json').write_text(json.dumps(original))
                state = self.persisted('study-state.json')
                for case in state['cases'].values():
                    path = str(self.study_dir / case['execution']['receipt_path'])
                    case['runs'][0]['receipt_path'] = case['execution']['receipt_path'] = path
                (copied / 'study-state.json').write_text(json.dumps(state))
            table = copied / 'comparison-table.tsv'
            table.write_bytes(b'local copy')
            report = self.service.open_study(self.plan.study_id, work_dir=copied.parent)['report']
            self.assertEqual(Path(report['work_dir']), copied)
            self.assertEqual(Path(report['cases'][0]['task_report']['work_dir']), copied / 'cases')
            artifact = next(a for a in report['artifacts'] if a['kind'] == 'comparison-table')
            self.assertEqual(self.service.read_artifact(report, artifact['path']).content, b'local copy')
            status = self.service.inspect_execution(self.plan.study_id, work_dir=copied.parent)
            self.assertEqual(status['receipt_count'], 1)
            result = self.service.collect_study(self.plan.study_id, work_dir=copied.parent)
            self.assertEqual(result.status, 'succeeded')
            self.assertEqual(result.comparison_table[0]['run_dir'], 'cases/case-0001')
            self.assertEqual(self.executor.submit_count, 1)

    def test_moved_study_keeps_saved_overrides_and_arrays_across_retries(self):
        from tests.computational_study_agent.test_study_background import H2_STUDY, inline_launcher

        orbitals = [[float(i == j) for j in range(80)] for i in range(80)]
        task = dict(H2_STUDY['base_task'], method='casscf', active_space={
            'ncas': 2, 'nelecas': 2, 'initial_mo_coeff': orbitals, 'approved': True,
        })
        service = StudyApplicationService(
            task_executor=self.executor, execution_config={'execution_target': 'remote'},
        )
        service._study_launcher = inline_launcher(service)
        root = self.root / 'before'
        study_id = service.prepare_study(dict(H2_STUDY, base_task=task, sweep={}), work_dir=root)['study_id']
        service.start_study(study_id, work_dir=root)
        for moved, change in ((False, {'runtime.max_cycle': 84}), (True, {'runtime.conv_tol': 1e-9})):
            if moved:
                shutil.move(self.root / 'before', self.root / 'after')
                root = self.root / 'after'
            preview = service.prepare_retry({
                'study_id': study_id, 'case_ids': ['case-0001'], 'case_overrides': {'case-0001': change},
            }, work_dir=root)
            service.start_retry(study_id, preview['action_id'], work_dir=root)
        self.assertEqual(self.executor.submit_count, 3)
        submitted = json.loads(self.executor.submissions[-1][0].request)
        self.assertEqual((submitted['runtime']['max_cycle'], submitted['runtime']['conv_tol']), (84, 1e-9))
        self.assertTrue(Path(submitted['active_space']['initial_mo_coeff']['path']).is_relative_to(root))

    def test_saved_results_are_not_progress_of_a_run_that_is_starting(self):
        from computational_study_agent.application.background import launch_study

        self.initial()
        counts = lambda: self.service.inspect_execution(
            self.plan.study_id, work_dir=str(self.root))['task_status_counts']

        def failing_launch(*args, **kwargs):
            self.assertEqual(counts(), {'not_executed': 2})
            raise OSError('no process')

        with self.assertRaisesRegex(OSError, 'no process'):
            launch_study(self.study_dir, {'mode': 'static'}, {}, popen_factory=failing_launch)
        self.assertEqual(counts(), {'succeeded': 2})  # Nothing ran, so the saved results stand.

    def test_case_retried_on_another_executor_keeps_the_study_readable(self):
        self.initial()
        first = self.service
        other = ResultExecutor(fail_first=False)
        other.executor_id = 'other-cluster'
        self.service = StudyApplicationService(task_executor=other)
        self.retry()
        for service in (first, self.service):
            status = service.inspect_execution(self.plan.study_id, work_dir=str(self.root))
            self.assertEqual(status['receipt_count'], 2)
            self.assertEqual(service.collect_study(self.plan.study_id, work_dir=str(self.root)).status, 'succeeded')
        # Only the executor that owns a pending job can report on it.
        other.wait_count = 0
        with self.assertRaises(StudyExecutionInterrupted):
            self.retry()
        with self.assertRaisesRegex(ValueError, 'different executor'):
            first.inspect_execution(self.plan.study_id, work_dir=str(self.root))
        report = self.service.collect_study(self.plan.study_id, work_dir=str(self.root))
        self.assertEqual([case['attempt_count'] for case in report.cases], [3, 1])

    def test_changed_review_request_is_saved_and_collect_recovers_by_study_id(self):
        self.initial()
        subset = self.subset()
        subset['cases'][0]['request']['runtime'] = {'max_cycle': 400}
        self.executor.wait_count = 0
        with self.assertRaises(StudyExecutionInterrupted):
            self.service.run_study(subset, work_dir=str(self.root), resume=False)
        saved = self.persisted('study-plan.json')
        self.assertEqual(len(saved['cases']), 2)
        self.assertEqual(saved['cases'][0]['request']['runtime']['max_cycle'], 400)
        state = self.persisted('study-state.json')
        case = state['cases']['case-0001']
        pending = case['runs'][-1]
        self.assertIn('runtime.max_cycle', pending['changed_parameters'])
        self.assertEqual(pending['request']['runtime']['max_cycle'], 400)
        # Simulate interruption after the receipt write but before indexing job IDs.
        job_id = pending.pop('job_id')
        pending.pop('backend_job_id')
        pending['status'] = 'prepared'
        case['attempt_count'] = 1
        (self.study_dir / 'study-state.json').write_text(json.dumps(state))
        report = self.collect()
        recovered = self.persisted('study-state.json')['cases']['case-0001']['runs'][-1]
        self.assertEqual(recovered['job_id'], job_id)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual([case['attempt_count'] for case in report.cases], [2, 1])
        self.assertEqual(self.executor.submit_count, 2)

    def test_pending_retry_updates_status_until_web_collect_by_id(self):
        from computational_study_agent.web_api import handle_study_execution_collect_request

        first = self.initial()
        self.executor.wait_count = 0
        with self.assertRaises(StudyExecutionInterrupted):
            self.retry()
        self.assertEqual(self.persisted()['status'], 'completed_with_issues')
        case = self.persisted('study-state.json')['cases']['case-0001']
        self.assertTrue(case['execution']['pending'])
        self.assertEqual((case['current_run'], case['current_result']), (1, 0))
        self.assertEqual([run['status'] for run in case['runs']], ['succeeded', 'pending'])
        self.assertNotIn('previous', case['execution'])
        self.assertNotIn('pending_request', case['execution'])
        with patch('computational_study_agent.web_api.get_study_application_service', return_value=self.service):
            status, _, body = handle_study_execution_collect_request(json.dumps({
                'study_id': self.plan.study_id, 'work_dir': str(self.root),
            }).encode())
        self.assertEqual(status.value, 200, body)
        report = json.loads(body)['report']
        self.assertEqual(report['study_id'], self.plan.study_id)
        self.assertEqual(len(report['cases']), 2)
        self.assertNotEqual(report['cases'][0]['task_report']['run_id'], first.cases[0]['task_report']['run_id'])
        self.assertEqual(report['status'], 'succeeded')
        self.assertEqual(self.executor.submit_count, 2)
        collected = self.persisted('study-state.json')['cases']['case-0001']
        self.assertEqual((collected['current_run'], collected['current_result']), (1, 1))
        self.assertEqual(collected['runs'][0], case['runs'][0])
        self.assertEqual(collected['runs'][1]['run_id'], case['runs'][1]['run_id'])

    def test_automatic_resume_preserves_the_reviewed_method_and_runtime(self):
        from tests.computational_study_agent.test_study_background import H2_STUDY, inline_launcher

        root = str(self.root)
        service = StudyApplicationService(
            task_executor=self.executor, execution_config={'execution_target': 'remote'},
        )
        service._study_launcher = inline_launcher(service)
        task = dict(H2_STUDY['base_task'], method='dft', xc='pbe', restricted=True)
        study_id = service.prepare_study(dict(H2_STUDY, base_task=task, sweep={}), work_dir=root)['study_id']
        service.start_study(study_id, work_dir=root)
        method = {'name': 'dft', 'xc': 'b3lyp', 'restricted': False}
        action = {
            'study_id': study_id,
            'case_ids': ['case-0001'],
            'case_overrides': {'case-0001': {'method': method, 'runtime.max_cycle': 1600}},
        }
        preview = service.prepare_retry(action, work_dir=root)
        # A historical flat restriction must survive an edit to the functional alone.
        from computational_study_agent.retry import RetryAction, compile_retry
        from computational_study_agent.schema import StudyPlan
        from pyscf_agent.backend.parsing import task_spec_from_partial

        legacy = StudyPlan.from_dict(service.load_plan(study_id, work_dir=root))
        legacy.cases[0].request['method'] = {'name': 'dft', 'restricted': False}
        partial = dict(action, case_overrides={'case-0001': {'method.xc': 'b3lyp'}})
        updated, edits, _ = compile_retry(legacy, RetryAction.from_dict(partial))
        self.assertEqual(edits[0]['before'], 'pbe')
        self.assertTrue(task_spec_from_partial(updated.cases[0].request).method.restricted)
        effective = preview['plan']['cases'][0]['prepared_task']['task_spec']
        change = next(item for item in preview['changes'] if item['path'] == 'method')
        self.assertEqual(change['before'], {'name': 'dft', 'xc': 'pbe', 'restricted': True})
        self.assertEqual(change['after'], effective['method'])
        self.assertEqual(effective['method'], method)
        self.assertEqual(effective['runtime']['max_cycle'], 1600)
        collect = self.executor.collect_independent_tasks

        def fail_once(batches):
            result = collect(batches)
            result.reports['case-0001']['execution_status'] = 'failed'
            return result

        with patch.object(self.executor, 'collect_independent_tasks', side_effect=fail_once):
            service.start_retry(study_id, preview['action_id'], work_dir=root)
        saved = service.load_plan(study_id, work_dir=root)
        self.assertEqual(saved['cases'][0]['request']['xc'], 'pbe')
        service.run_study(saved, work_dir=root, max_case_attempts=3)
        report = self.service.collect_study(study_id, work_dir=root)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual(report.cases[0]['attempt_count'], 3)
        self.assertEqual(self.executor.submit_count, 3)
        history = json.loads(Path(report.execution['checkpoint']).read_text())['cases']['case-0001']['runs']
        self.assertEqual([run['status'] for run in history], ['succeeded', 'failed', 'succeeded'])
        self.assertEqual(history[1]['overrides'], history[2]['overrides'])
        self.assertTrue(history[2]['overrides'])
        for tasks in self.executor.submissions[1:]:
            submitted = json.loads(tasks[0].request)
            self.assertEqual(submitted['method'], method)
            self.assertEqual(submitted['runtime']['max_cycle'], 1600)

    def test_run_recovers_other_pending_tasks_before_starting_another_retry(self):
        self.initial()
        self.executor.wait_count = 0
        with self.assertRaises(StudyExecutionInterrupted):
            self.retry(1)
        report = self.retry(0)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual([case['attempt_count'] for case in report.cases], [1, 2])
        self.assertEqual(self.executor.submit_count, 2)
        report = self.retry(0)
        self.assertEqual([case['attempt_count'] for case in report.cases], [2, 2])
        self.assertEqual(self.executor.submit_count, 3)

    def test_collect_rebuilds_cached_rows_from_current_checkpoint_results(self):
        self.initial()
        saved = self.persisted()
        saved['cases'][0]['task_report']['run_id'] = 'obsolete'
        saved['cases'][0]['task_report']['structured_results']['final_energy'] = -999
        saved['comparison_table'][1]['final_energy'] = '-999 Ha'
        saved['cases'].append({'case_id': 'cached-extra', 'task_report': {'execution_status': 'succeeded'}})
        saved['comparison_table'].append({'case_id': 'cached-extra', 'status': 'succeeded'})
        saved['status'] = 'failed'
        (self.study_dir / 'study-report.json').write_text(json.dumps(saved))
        report = self.collect()
        self.assertEqual(len(report.cases), 2)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual([row['final_energy'] for row in report.comparison_table], ['-1.0 Ha', '-1.0 Ha'])
        self.assertEqual(self.executor.submit_count, 1)

    def test_failed_task_and_missing_rows_are_reflected_in_full_report(self):
        self.initial()
        state = self.persisted('study-state.json')
        case = state['cases']['case-0001']
        state_path = self.study_dir / 'study-state.json'
        for index in (False, 0.0, 1):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'Result does not match'):
                case['current_result'] = index
                state_path.write_text(json.dumps(state))
                self.collect()
        case['current_result'] = 0
        state_path.write_text(json.dumps(state))
        report_path = self.study_dir / case['task_report_ref']['path']
        task = json.loads(report_path.read_text())
        task['execution_status'] = 'failed'
        report_path.write_text(json.dumps(task))
        with self.assertRaisesRegex(ValueError, 'TaskReport does not match'):
            self.collect()
        run = case['runs'][case['current_result']]
        run['status'] = run['task_summary']['execution_status'] = 'failed'
        case['task_summary'] = run['task_summary']
        state_path.write_text(json.dumps(state))
        saved = self.persisted()
        saved['comparison_table'] = []
        (self.study_dir / 'study-report.json').write_text(json.dumps(saved))
        report = self.collect()
        self.assertEqual(report.status, 'completed_with_issues')
        self.assertEqual([row['status'] for row in report.comparison_table], ['failed', 'succeeded'])
        self.assertEqual(self.executor.submit_count, 1)

    def test_unselected_comparison_annotations_and_report_extensions_survive(self):
        self.plan.observables = ['energy', 'energy_per_site']
        self.initial()
        saved = self.persisted()
        saved['comparison_table'][1]['path_branch'] = 'forward'
        saved['adaptive'] = {'decision_log': [{'stage': 'initial'}]}
        saved['postprocessing'] = {'status': 'skipped', 'reason': 'preserved evidence'}
        saved['custom_analysis'] = {'note': 'keep'}
        (self.study_dir / 'study-report.json').write_text(json.dumps(saved))
        subset = self.subset()
        subset['observables'] = ['energy']
        after = self.service.run_study(subset, work_dir=str(self.root), resume=False).to_dict()
        self.assertEqual(after['comparison_table'][1], saved['comparison_table'][1])
        for key in ('adaptive', 'postprocessing', 'custom_analysis'):
            self.assertEqual(after[key], saved[key])
        self.assertIn('energy_per_site', self.persisted('study-plan.json')['observables'])
        self.assertEqual(len((self.study_dir / 'comparison-table.tsv').read_text().splitlines()), 3)

    def test_adaptive_review_updates_the_same_study_and_keeps_scientific_stage_evidence(self):
        first = self.initial().to_dict()
        first['schema'] = ADAPTIVE_STUDY_REPORT_SCHEMA
        first['adaptive'] = {'mode': 'adaptive_scan', 'decision_log': [{'stage': 'initial'}]}
        path = self.study_dir / 'adaptive-study-report.json'
        path.write_text(json.dumps(first))
        report = self.service.run_study(
            self.subset(kind='recovery'), work_dir=str(self.root), resume=False,
        ).to_dict()
        self.assertEqual(report['study_id'], self.plan.study_id)
        self.assertEqual(report['adaptive']['recovery_report']['study_id'], self.plan.study_id)
        self.assertEqual(report['adaptive']['decision_log'], first['adaptive']['decision_log'])
        self.assertEqual(self.service.load_report(self.plan.study_id, work_dir=str(self.root))['cases'], report['cases'])
        # This legacy layout has both reports but no resumable adaptive request.
        reopened = self.service.open_study(self.plan.study_id, work_dir=str(self.root))
        self.assertEqual(reopened['mode'], 'static')
        self.assertEqual(reopened['report']['cases'], report['cases'])
        self.assertEqual(len(report['cases']), 2)

    def test_direct_review_scaffold_starts_tasks_without_a_child_study(self):
        scaffold = {
            'study_id': self.plan.study_id, 'system_type': self.plan.system_type,
            'status': 'pending_review', 'cases': [], 'comparison_table': [],
            'adaptive': {'mode': 'direct_casscf_review'},
        }
        payload = {**self.plan.to_dict(), '_review_kind': 'direct_casscf_review'}
        report = self.service.run_study(payload, work_dir=str(self.root), study_report=scaffold)
        self.assertEqual(report.study_id, self.plan.study_id)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual(len(report.cases), 2)
        self.assertEqual([path.name for path in self.root.iterdir()], [self.plan.study_id])

    def test_unknown_review_case_and_wrong_study_are_rejected_before_submission(self):
        first = self.initial().to_dict()
        subset = self.subset()
        subset['cases'][0]['case_id'] = 'outside'
        with self.assertRaisesRegex(ValueError, 'outside the Study'):
            self.service.run_study(subset, work_dir=str(self.root))
        subset = self.subset()
        subset['study_id'] = 'other-study'
        with self.assertRaisesRegex(ValueError, 'same Study'):
            self.service.run_study(subset, work_dir=str(self.root), study_report=first)
        self.assertEqual(self.executor.submit_count, 1)
        self.assertEqual(self.persisted()['status'], 'succeeded')

    def test_explicit_subset_does_not_restore_an_old_unselected_request(self):
        self.initial()
        subset = self.subset()
        subset['cases'][0]['request']['runtime'] = {'max_cycle': 400}
        changed = self.service.run_study(subset, work_dir=str(self.root), resume=False)
        report = self.service.run_study(self.plan, work_dir=str(self.root), rerun_case_ids=['case-0002'])
        saved = self.persisted('study-plan.json')
        self.assertEqual(saved['cases'][0]['request']['runtime']['max_cycle'], 400)
        self.assertEqual(report.cases[0]['task_report'], changed.cases[0]['task_report'])
        self.assertEqual(self.collect().status, 'succeeded')

    def test_web_run_returns_full_report_without_a_second_merge(self):
        from computational_study_agent.web_api import handle_study_run_request
        self.initial()
        with patch('computational_study_agent.web_api.get_study_application_service', return_value=self.service):
            status, _, body = handle_study_run_request(json.dumps({
                'plan': self.subset(), 'work_dir': str(self.root), 'resume': False,
            }).encode())
        self.assertEqual(status.value, 200, body)
        report = json.loads(body)['report']
        self.assertEqual(report['study_id'], self.plan.study_id)
        self.assertEqual([case['attempt_count'] for case in report['cases']], [2, 1])

    def test_completed_legacy_child_results_are_imported_without_resubmission(self):
        initial = self.initial().to_dict()
        legacy = copy.deepcopy(self.plan)
        legacy.study_id = 'old-review-execution'
        legacy.cases[0].request['runtime'] = {'max_cycle': 400}
        old = self.service.run_study(legacy, work_dir=str(self.root))
        old_path = Path(old.execution['checkpoint'])
        old_state = json.loads(old_path.read_text())
        old_state['parent_study'] = {'study_id': self.plan.study_id, 'report_path': str(self.study_dir / 'study-report.json')}
        old_path.write_text(json.dumps(old_state))
        initial['cases'][0]['task_reference'] = {'study_id': legacy.study_id, 'checkpoint': str(old_path)}
        (self.study_dir / 'study-report.json').write_text(json.dumps(initial))
        report = self.collect()
        self.assertEqual(self.persisted('study-plan.json')['cases'][0]['request']['runtime']['max_cycle'], 400)
        self.assertEqual(report.cases[0]['task_report']['structured_results']['final_energy'], -2.0)
        self.assertNotIn('task_reference', report.cases[0])
        self.assertEqual(self.executor.submit_count, 2)
        retry = self.retry()
        self.assertEqual(retry.cases[0]['attempt_count'], 2)
        self.assertEqual(retry.cases[0]['task_report']['work_dir'], str(self.study_dir / 'cases'))
        self.assertTrue(old_path.exists())

    def test_adaptive_report_can_start_same_study_tasks_from_its_completed_stage(self):
        study_id = 'adaptive-scan'
        study_dir = self.root / study_id
        study_dir.mkdir()
        self.plan.study_id = 'refined'
        completed = self.service.run_study(self.plan, work_dir=str(study_dir)).to_dict()
        completed.update(study_id=study_id, work_dir=str(study_dir), schema=ADAPTIVE_STUDY_REPORT_SCHEMA,
                         adaptive={'mode': 'adaptive_scan', 'decision_log': [{'stage': 'initial'}]})
        (study_dir / 'adaptive-study-report.json').write_text(json.dumps(completed))
        subset = self.subset(kind='recovery')
        subset['study_id'] = study_id
        report = self.service.run_study(subset, work_dir=str(self.root), resume=False)
        self.assertEqual(report.study_id, study_id)
        self.assertEqual([case['attempt_count'] for case in report.cases], [2, 1])
        self.assertEqual(report.cases[1]['task_report'], completed['cases'][1]['task_report'])
        collected = self.service.collect_study(study_id, work_dir=str(self.root))
        self.assertEqual(collected.status, 'succeeded')
        self.assertEqual(self.executor.submit_count, 2)
        # A nested receipt still requires the original stage's run identity.
        stage = study_dir / 'refined' / 'study-state.json'
        source = json.loads(stage.read_text())
        source['cases']['case-0002']['request']['basis'] = 'changed'
        stage.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, 'does not match its run'):
            self.service.collect_study(study_id, work_dir=str(self.root))
        self.assertEqual(self.executor.submit_count, 2)


if __name__ == '__main__':
    unittest.main()
