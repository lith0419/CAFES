"""Backend state and reporting checks shared by the workflow runners."""

import unittest
from unittest.mock import patch

from pyscf_agent import contracts
from pyscf_agent.backend import execution, parsing, state, workflow


class BackendStateTests(unittest.TestCase):
    def test_symmetry_strings_are_parsed_as_booleans(self):
        for text, expected in (('true', True), ('false', False)):
            with self.subTest(text=text):
                spec = contracts.task_spec_from_dict({'system': {'symmetry': text}})
                self.assertIs(spec.system.symmetry, expected)

    def test_state_starts_pending_with_empty_history(self):
        initial = state.default_state('hello')
        self.assertEqual(initial['execution_status'], 'pending')
        for key in ('attempts', 'errors', 'applied_defaults'):
            self.assertEqual(initial[key], [], key)

    def test_parse_molecular_requests(self):
        cases = (
            ('Calculate single point energy and dipole with b3lyp/6-31g* for water',
             '6-31g*', 'dft', 'b3lyp', ['dipole', 'energy']),
            ('Run a DFT single point with pbe0 and cc-pvdz on CO2',
             'cc-pvdz', 'dft', 'pbe0', ['energy']),
            ('Do an hf single point with sto-3g on H2', 'sto-3g', 'hf', None, ['energy']),
        )
        for request, basis, method, xc, outputs in cases:
            with self.subTest(request=request):
                parsed = parsing.parse_user_request(request)
                self.assertEqual(parsed['basis'], basis)
                self.assertEqual(parsed['method'], method)
                self.assertEqual(parsed.get('xc'), xc)
                self.assertEqual(parsed['outputs'], outputs)

    def test_invalid_task_collects_errors_and_blocks_runner(self):
        task = state.default_state('validator')
        task['task_spec'] = contracts.task_spec_to_dict(parsing.task_spec_from_partial({
            'method': 'dft',
            'outputs': ['dipole', 'analysis_text', 'analysis_text'],
        }))
        validated = parsing.spec_validator(task)
        codes = {error['code'] for error in validated['errors']}
        self.assertLessEqual({'missing_atom', 'missing_basis', 'missing_xc', 'unsupported_analysis_outputs'}, codes)
        questions = validated['clarification_questions']
        self.assertEqual(len(questions), len(set(questions)))
        self.assertTrue(validated['applied_defaults'])
        with patch.object(execution, '_run_pyscf_task') as run:
            blocked = execution.runner(validated)
        run.assert_not_called()
        self.assertEqual(blocked['execution_status'], 'blocked')
        self.assertEqual([attempt['stage'] for attempt in blocked['attempts']], ['validation'])

    def test_blocked_reports_match_across_orchestrators(self):
        try:
            graph = workflow.build_workflow()
        except ImportError:
            self.skipTest('LangGraph is unavailable')
        request = '{"method": "dft"}'
        sequential = workflow.run_workflow_sequential(state.default_state(request))['task_report']
        graphed = workflow.execute_request(request, workflow=graph)['task_report']
        self.assertEqual(sequential['execution_status'], 'blocked')
        self.assertEqual(sequential['attempts'][0]['stage'], 'validation')
        self.assertEqual(graphed['attempts'][0]['stage'], 'validation')
        for key in ('execution_status', 'raw_stderr', 'analysis_summary'):
            self.assertTrue(sequential[key])
            self.assertEqual(graphed[key], sequential[key], key)

    def molecular_state(self):
        task = state.default_state('hydrogen')
        task['task_spec'] = contracts.task_spec_to_dict(contracts.TaskSpec(
            system=contracts.SystemSpec(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g'),
            method=contracts.MethodSpec(name='hf', restricted=True),
        ))
        return task

    def test_runner_appends_execution_errors_to_history(self):
        for domain, method in (('molecular', 'hf'), ('molecular', 'ccsd'), ('periodic', 'hf')):
            with self.subTest(domain=domain, method=method):
                task = self.molecular_state()
                task['task_spec']['task_type'] = domain
                task['task_spec']['method']['name'] = method
                task['errors'] = [state._make_error('validation', 'preexisting_validation', 'previous error')]
                with patch.object(execution, '_run_pyscf_task', side_effect=RuntimeError('boom')):
                    failed = execution.runner(task)
                codes = [error['code'] for error in failed['errors']]
                self.assertIn('preexisting_validation', codes)
                self.assertIn('execution_exception', codes)
                self.assertEqual(failed['attempts'][-1]['errors'][-1]['details']['solver'], method)
                self.assertEqual(state._latest_error_message(failed, stage='execution'), 'PySCF execution failed: boom')

    def test_task_report_preserves_attempts_defaults_and_output(self):
        task = self.molecular_state()
        task.update(
            attempts=[{'index': 1, 'status': 'blocked'}],
            applied_defaults=[{'field': 'method.restricted', 'value': True, 'reason': 'inferred_from_spin'}],
            raw_scf_output='SCF\n',
            analysis_text='ANALYZE\n',
            execution_status='succeeded',
            structured_results={'converged': True, 'energy': -1.0},
        )
        task['raw_stdout'] = state._compose_raw_stdout(task['raw_scf_output'], task['analysis_text'])
        report = execution.task_reporter(task)['task_report']
        for key in ('attempts', 'applied_defaults', 'raw_scf_output', 'analysis_text'):
            self.assertEqual(report[key], task[key], key)
        self.assertEqual(report['raw_stdout'], 'SCF\n[analysis_text]\nANALYZE\n')


if __name__ == '__main__':
    unittest.main()
