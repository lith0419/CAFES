import copy
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from computational_study_agent.executor import run_study, collect_study
from computational_study_agent.planner import build_study_plan
from computational_study_agent.grid.refinement import normalize_policy
from computational_study_agent.grid.retries import advance, resolve, normalize_steps
from computational_study_agent.schema import StudyCase
from tests.computational_study_agent.test_grid_convergence_barrier import spec, DampedExecutor
from tests.computational_study_agent.test_dmet_branches import record


def sequence_spec(steps=None):
    value = spec()
    value['grid_refinement'].pop('convergence_retry')
    value['grid_refinement']['convergence_retries'] = steps or [
        {'options': {'max_iterations': 400}},
        {'initialization': 'neighbor_density'},
        {'options': {'correlation_potential_mixing': .1}},
    ]
    return value


class SequenceTests(unittest.TestCase):
    def test_sequence_skips_missing_donor_and_preserves_results_on_resume(self):
        plan, executor = build_study_plan(sequence_spec()), DampedExecutor()
        with tempfile.TemporaryDirectory() as root:
            report = run_study(plan, work_dir=root, task_executor=executor, grid_round_target=0)
            self.assertEqual(len(executor.calls), 4)
            self.assertEqual(report.grid_refinement['status'], 'awaiting_round_barrier')
            history = report.grid_refinement['convergence_retry_history']['case-0002']
            self.assertEqual([s['status'] for s in history], ['completed', 'skipped', 'completed'])
            self.assertEqual(history[1]['reason'], 'no_qualified_same_branch_donor')
            self.assertNotEqual(history[0]['run_id'], history[2]['run_id'])
            self.assertEqual(executor.calls[-1]['solver']['options']['max_iterations'], 400)
            self.assertEqual(executor.calls[-1]['solver']['options']['reference_density_guess'], 'af')
            collect_study(plan, work_dir=root, task_executor=executor)
            run_study(plan, work_dir=root, task_executor=executor, grid_round_target=0)
            self.assertEqual(len(executor.calls), 4)

    def test_exhaustion_and_identical_step_do_not_loop(self):
        plan = build_study_plan(sequence_spec([{'options': {'max_iterations': 200}},
                                               {'options': {'max_iterations': 400}}]))
        executor = DampedExecutor(stuck=True)
        with tempfile.TemporaryDirectory() as root:
            report = run_study(plan, work_dir=root, task_executor=executor)
            self.assertEqual(report.grid_refinement['status'], 'awaiting_convergence')
            self.assertEqual(len(executor.calls), 3)
            self.assertEqual(report.grid_refinement['convergence_retry_history']['case-0002'][0]['reason'], 'unchanged_request')
            run_study(plan, work_dir=root, task_executor=executor)
            self.assertEqual(len(executor.calls), 3)

    def test_opposite_success_remains_diagnostic(self):
        class Opposite(DampedExecutor):
            def execute_task(self, request_text, **kwargs):
                r = super().execute_task(request_text, **kwargs)
                if json.loads(request_text)['solver']['options']['reference_density_guess'] == 'cdw':
                    r['execution_status'] = 'succeeded'
                    r['structured_results']['converged'] = True
                    r['structured_results']['quality_checks'][0]['observed'] = True
                return r
        plan = build_study_plan(sequence_spec([{'initialization': 'opposite_seed'}]))
        executor = Opposite(stuck=True)
        with tempfile.TemporaryDirectory() as root:
            report = run_study(plan, work_dir=root, task_executor=executor)
            self.assertEqual(report.grid_refinement['status'], 'awaiting_convergence')
            self.assertEqual(report.grid_refinement['awaiting_convergence'], ['case-0002'])
            self.assertEqual(report.grid_refinement['new_point_count'], 0)
            self.assertEqual(report.cases[1]['task_report']['execution_status'], 'succeeded')
            run_study(plan, work_dir=root, task_executor=executor)
            self.assertEqual(len(executor.calls), 3)

    def test_infrastructure_failure_does_not_consume_steps(self):
        class Broken(DampedExecutor):
            def execute_task(self, request_text, **kwargs):
                r = super().execute_task(request_text, **kwargs)
                if r['execution_status'] == 'unconverged':
                    r['execution_status'] = 'failed'
                    r['errors'] = [{'code': 'scheduler_job_failed', 'message': 'startup failed'}]
                return r
        with tempfile.TemporaryDirectory() as root:
            executor = Broken()
            report = run_study(build_study_plan(sequence_spec()), work_dir=root, task_executor=executor)
            self.assertEqual(len(executor.calls), 2)
            self.assertEqual(report.grid_refinement['convergence_retry_history']['case-0002'], [])

    def test_resume_after_step_saved_before_submission(self):
        from computational_study_agent.grid import execution
        original = execution._write
        def interrupt(path, payload, kind):
            result = original(path, payload, kind)
            if kind == 'grid-refinement-state' and payload['status'] == 'retrying_convergence':
                raise InterruptedError('simulated controller exit')
            return result
        plan, executor = build_study_plan(sequence_spec()), DampedExecutor()
        with tempfile.TemporaryDirectory() as root:
            with patch.object(execution, '_write', side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    run_study(plan, work_dir=root, task_executor=executor, grid_round_target=0)
            self.assertEqual(len(executor.calls), 2)
            report = run_study(plan, work_dir=root, task_executor=executor, grid_round_target=0)
            self.assertEqual(len(executor.calls), 4)
            self.assertEqual(report.grid_refinement['status'], 'awaiting_round_barrier')

    def test_invalid_policies(self):
        for steps in [[], [{'options': {'beta': 100}}], [{'options': {'diis_enabled': 1}}],
                      [{'initialization': 'opposite_seed'}, {'options': {'max_iterations': 400}}],
                      [{'initialization': 'anneal'}], [{}]]:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                normalize_steps(steps)
        with self.assertRaises(ValueError):
            normalize_policy({'axes': ['U'], 'require_converged': True,
                              'convergence_retry': {'max_iterations': 400},
                              'convergence_retries': [{'options': {'max_iterations': 400}}]})

    def test_quality_failure_exhausts_sequence_without_refining(self):
        with tempfile.TemporaryDirectory() as root:
            executor = DampedExecutor(quality_failed=True)
            report = run_study(build_study_plan(sequence_spec()), work_dir=root, task_executor=executor)
            self.assertEqual(report.grid_refinement['status'], 'awaiting_convergence')
            self.assertEqual(report.grid_refinement['new_point_count'], 0)
            self.assertEqual(len(executor.calls), 6)

    def test_fixed_beta_and_persisted_override_validation(self):
        case = build_study_plan(sequence_spec()).cases[0]
        case.request['solver']['options']['impurity_solver_options'] = {'beta': 1000, 'smearing': True}
        policy = {'convergence_retries': normalize_steps([{'options': {'max_iterations': 400}}])}
        saved = {'step': 0, 'options': {'max_iterations': 400}, 'density_source': None}
        resolved = resolve(case, policy, saved)
        self.assertEqual(resolved.request['solver']['options']['impurity_solver_options'], {'beta': 1000, 'smearing': True})
        for options in [{'beta': 100}, {}, {'max_iterations': 800}, {'max_iterations': True}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                resolve(case, policy, {**saved, 'options': options})

    def test_neighbor_pinned_by_actual_branch_and_retained_for_damping(self):
        target = record('target', .3)
        target['task_report']['execution_status'] = 'unconverged'
        target['task_report']['structured_results']['converged'] = False
        opposite = record('near-opposite', .29, branch='cdw', seed='af')
        donor = record('far-qualified', .1, branch='afm', seed='cdw')
        history_donor = copy.deepcopy(donor)
        donor['task_report'] = {**donor['task_report'], 'run_id': 'failed-new', 'execution_status': 'failed'}
        donor['candidate_runs'] = [history_donor]
        case = StudyCase(case_id='target', label='target', request=target['request'], model_spec=target['request']['model_hamiltonian']['spec'])
        policy = {'convergence_retries': normalize_steps([
            {'initialization': 'neighbor_density'}, {'options': {'correlation_potential_mixing': .1}},
            {'initialization': 'opposite_seed'}])}
        plan = SimpleNamespace(cases=[case], grid_refinement=policy)
        report = SimpleNamespace(cases=[target]);state={}
        cp={'cases':{'target':target,'near-opposite':opposite,'far-qualified':donor}}
        self.assertTrue(advance(plan, report, state, cp, ['target']))
        first = resolve(case, policy, state['convergence_retry_overrides']['target'])
        source = first.request['solver']['options']['reference_density_source']
        self.assertEqual(source['source_run_id'], 'far-qualified')
        self.assertEqual(source['sha256'], 'a'*64)
        target['task_report']['run_id'] = 'target-retry-1'
        self.assertTrue(advance(plan, report, state, cp, ['target']))
        second = resolve(case, policy, state['convergence_retry_overrides']['target'])
        self.assertEqual(second.request['solver']['options']['reference_density_source'], source)
        target['task_report']['run_id'] = 'target-retry-2'
        advance(plan, report, state, cp, ['target'])
        third = resolve(case, policy, state['convergence_retry_overrides']['target'])
        self.assertNotIn('reference_density_source', third.request['solver']['options'])
        self.assertEqual(third.request['solver']['options']['reference_density_guess'], 'cdw')
        self.assertNotIn('reference_density_source', case.request['solver']['options'])

if __name__ == '__main__':
    unittest.main()
