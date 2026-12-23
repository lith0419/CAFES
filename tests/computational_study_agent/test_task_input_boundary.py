"""The reviewed Study plan must be executable by the same task runtime."""
from __future__ import annotations

import importlib.util
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from computational_study_agent.application.service import StudyApplicationService
from computational_study_agent.executor import run_study
from computational_study_agent.llm_planner import STUDY_SPEC_JSON_SCHEMA, _build_contract_repair_payload
from computational_study_agent.planner import build_study_plan
from computational_study_agent.schema import StudyPlan
from computational_study_agent.task_input import (
    ACTIVE_SPACE_REVIEW_FIELDS, cached_task_spec, prepare_molecular_task, prepare_study_task,
)
from computational_study_agent.validation import validate_study_plan
from computational_study_agent.web_api import handle_study_plan_request, handle_study_llm_draft_request
from pyscf_agent.backend.parsing import task_spec_from_partial
from pyscf_agent.backend.request_parser import parse_user_request
from pyscf_agent.registry.platform import (
    default_registry, preferred_task_input_fields, preferred_task_input_map, task_input_alias_map, task_input_fields,
)
from pyscf_agent.backend.state import default_state
from pyscf_agent.backend.workflow import run_workflow_sequential
from pyscf_agent.executors import LocalProcessExecutor


def h2_spec():
    return {
        'name': 'h2-input-boundary', 'objective': 'Compare RHF and FCI bond curves',
        'system_type': 'molecular',
        'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g',
                      'method': 'hf', 'restricted': True, 'spin': 0, 'outputs': ['energy']},
        'case_design': {
            'mode': 'grid', 'variables': {'method': ['hf', 'fci'], 'bond_factor': [0.8, 2.4]},
            'template': {'request_updates': {
                'method': '$method', 'atom': 'H 0 0 0; H 0 0 $(bond_factor * 0.74)',
            }},
        },
        'observables': ['energy'],
    }


class StudyTaskInputBoundaryTests(unittest.TestCase):
    def test_model_validation_reports_each_invalid_task_before_any_submission(self):
        from tests.computational_study_agent.test_batch_execution import _plan, _RecordingBatchExecutor

        plan = _plan(6)
        plan.cases[0].request.pop('task_type')  # Older inline model requests infer their type.
        plan.cases[1].request['runtime'] = {'max_cycle': -3}
        plan.cases[2].request['runtime'] = {'conv_toll': 1e-8}
        plan.cases[3].request['solver'] = {'name': 'fci', 'options': {'total_spin': 0}}
        plan.cases[4].request['workflow'] = {'modules': ['unknown.module']}
        plan.cases[5].request['model_hamiltonian']['input_file'] = 'replacement.py'
        issues = validate_study_plan(plan)
        self.assertEqual([(issue.path, issue.code) for issue in issues], [
            ('cases[1].request', 'invalid_max_cycle'),
            ('cases[2].request', 'invalid_task_input'),
            ('cases[3].request', 'total_spin_requires_restricted_fci_cas'),
            ('cases[4].request', 'workflow_invalid'),
            ('cases[5].request.model_hamiltonian.spec', 'invalid_case_model_spec'),
        ])
        self.assertIn('conv_toll', issues[1].message)
        self.assertEqual(plan.cases[0].prepared_task['task_spec']['task_type'], 'model_hamiltonian')
        self.assertFalse(any(case.prepared_task for case in plan.cases[1:]))
        executor = _RecordingBatchExecutor()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'conv_toll'):
            run_study(plan, task_executor=executor, work_dir=tmp, batch_independent=False)
        self.assertFalse(executor.single_calls)

    def test_model_grid_submits_canonical_tasks_and_resumes_without_the_cache(self):
        from tests.computational_study_agent.test_grid_refinement import FunctionExecutor, grid_spec

        spec = grid_spec()
        spec['base_task']['runtime'] = {'max_cycle': '17'}
        plan = StudyApplicationService().build_plan(spec)
        saved = StudyPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
        case = saved.cases[0]
        self.assertEqual(case.request['solver'], 'fci')
        task, errors = prepare_study_task(case, saved.system_type)
        self.assertFalse(errors)
        self.assertEqual(task['solver']['name'], 'fci')
        self.assertEqual(task['runtime']['max_cycle'], 17)
        case.prepared_task['task_spec'] = None
        rebuilt, errors = prepare_study_task(case, saved.system_type)
        self.assertFalse(errors)
        self.assertEqual(rebuilt, task)
        executor = FunctionExecutor(lambda model: model['sites'][0]['U'])
        with tempfile.TemporaryDirectory() as tmp:
            run_study(saved, work_dir=tmp, task_executor=executor)
            self.assertEqual(executor.calls[0], json.loads(json.dumps(task)))
            for point in saved.cases:
                point.prepared_task = {}
            count = len(executor.calls)
            run_study(saved, work_dir=tmp, task_executor=executor)
            self.assertEqual(len(executor.calls), count)

    def test_absolute_n2_scan_draft_reaches_validated_plan_without_variable_leakage(self):
        goal = 'Scan N2 bond length from 0.8 Å to 2.4 Å, with a step of 0.2 Å, use sto-3g'
        lengths = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]
        draft = {
            'name': 'n2-absolute-scan', 'objective': goal, 'system_type': 'molecular',
            'base_task': {'atom': 'N 0 0 0; N 0 0 $bond_length', 'unit': 'Angstrom',
                          'basis': 'sto-3g', 'method': 'hf'},
            'sweep': {'bond_length': lengths}, 'observables': ['energy'],
        }
        original = copy.deepcopy(draft)
        with patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://scan.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'test',
        }), patch('computational_study_agent.llm_planner._default_http_post',
                  return_value={'choices': [{'message': {'parsed': draft}}]}):
            status, _, body = handle_study_llm_draft_request(json.dumps({'goal': goal}).encode())
        payload = json.loads(body)
        self.assertEqual(status, 200, payload)
        plan = StudyPlan.from_dict(payload['plan'])
        self.assertEqual(len(plan.cases), 9)
        self.assertFalse(validate_study_plan(plan))
        for case, length in zip(plan.cases, lengths):
            task, errors = prepare_molecular_task(case)
            self.assertFalse(errors)
            self.assertEqual(float(task['system']['atom'].split()[-1]), length)
            self.assertEqual(task['system']['unit'], 'Angstrom')
            self.assertEqual(case.variables, {'bond_length': length})
            self.assertNotIn('bond_length', case.request)
        self.assertEqual(draft, original)

    def test_molecular_sweep_handles_templates_and_registered_fields_together(self):
        for coordinate in ('$distance', '${distance}', '$(distance * 1.0)', '${distance * 1.0}'):
            with self.subTest(coordinate=coordinate):
                spec = {
                    'name': 'mixed-sweep', 'objective': 'Compare methods along a bond scan',
                    'system_type': 'molecular',
                    'base_task': {'atom': 'H 0 0 0; H 0 0 ' + coordinate,
                                  'basis': 'sto-3g', 'method': 'hf'},
                    'sweep': {'distance': [0.8, 1.2], 'method': ['hf', 'mp2']},
                    'observables': ['energy'],
                }
                plan = build_study_plan(spec)
                self.assertFalse(validate_study_plan(plan))
                self.assertEqual([case.request['method'] for case in plan.cases],
                                 ['hf', 'mp2', 'hf', 'mp2'])
                self.assertEqual([float(case.request['atom'].split()[-1]) for case in plan.cases],
                                 [0.8, 0.8, 1.2, 1.2])
                self.assertTrue(all('distance' not in case.request for case in plan.cases))

    def test_unknown_sweep_fields_cannot_be_silently_discarded(self):
        spec = h2_spec()
        spec.pop('case_design')
        for name in ('bond_length', 'conv_toll'):
            with self.subTest(name=name):
                spec['sweep'] = {name: [0.8, 1.2]}
                with self.assertRaisesRegex(ValueError, 'neither a registered task input nor referenced'):
                    build_study_plan(spec)
        spec['sweep'] = {'distance': [0.8, 1.2]}
        spec['base_task']['bond_length'] = '$distance'
        issues = validate_study_plan(build_study_plan(spec))
        self.assertTrue(issues)
        self.assertTrue(all('bond_length' in issue.message for issue in issues))

    def test_deferred_density_is_plan_only_and_requires_a_preceding_case(self):
        plan = build_study_plan(h2_spec())
        case = plan.cases[1]
        case.request['initial_state'] = {
            'mode': 'projected_1rdm', 'source_case_id': plan.cases[0].case_id,
            'source_artifact': {'kind': 'one_particle_state',
                                'deferred_case_id': plan.cases[0].case_id},
        }
        self.assertFalse(validate_study_plan(plan))
        self.assertFalse(case.prepared_task)
        task, errors = prepare_molecular_task(case)
        self.assertIsNone(task)
        self.assertTrue(errors)  # No unresolved dependency can be submitted.
        case.request['runtime'] = {'conv_toll': 1e-8}
        self.assertTrue(any('conv_toll' in issue.message for issue in validate_study_plan(plan)))
        del case.request['runtime']
        for source in (case.case_id, plan.cases[2].case_id, 'unknown-case'):
            case.request['initial_state']['source_case_id'] = source
            case.request['initial_state']['source_artifact']['deferred_case_id'] = source
            self.assertTrue(validate_study_plan(plan), source)

    def test_review_evidence_is_preserved_but_not_submitted_as_task_parameters(self):
        from tests.computational_study_agent.test_review_actions import molecular_case, recovery_plan
        from computational_study_agent.gates.review_actions import apply_study_review_action

        case = molecular_case()
        active = case['request']['active_space']
        for name in ACTIVE_SPACE_REVIEW_FIELDS:
            active.setdefault(name, {'source': 'ActiveSpaceAudit'})
        active['initial_mo_coeff'] = [[1.0, 0.0], [0.0, 1.0]]
        plan = recovery_plan(case)
        approved = apply_study_review_action(
            'approve_active_space', plan=plan,
            study_state={'study_id': plan['study_id'], 'lifecycle': plan['lifecycle'],
                         'adaptive': {'refined_plan': plan}},
            case_ids=[case['case_id']], plan_kind='refined',
        )
        prepared = StudyPlan.from_dict(approved['plan'])
        original = copy.deepcopy(prepared.cases[0].request)
        self.assertFalse(validate_study_plan(prepared))
        task, errors = prepare_molecular_task(prepared.cases[0])
        self.assertFalse(errors)
        self.assertEqual(prepared.cases[0].request, original)
        for name in ACTIVE_SPACE_REVIEW_FIELDS:
            self.assertIn(name, prepared.cases[0].request['active_space'])
            self.assertNotIn(name, task['active_space'])
        for name in ('ncas', 'nelecas', 'orbital_indices', 'initial_mo_coeff', 'approved'):
            self.assertEqual(task['active_space'][name], original['active_space'][name])
        prepared.cases[0].request['active_space']['ncaas'] = 2
        task, errors = prepare_molecular_task(prepared.cases[0])
        self.assertIsNone(task)
        self.assertIn('ncaas', errors[0]['message'])
        del prepared.cases[0].request['active_space']['ncaas']
        prepared.cases[0].request['active_space']['approved'] = False
        task, errors = prepare_molecular_task(prepared.cases[0])
        self.assertIsNone(task)
        self.assertTrue(any('approv' in error['message'].lower() for error in errors))

    def test_unknown_and_malformed_fields_are_blocked_for_every_case(self):
        for layer, update in (
            ('base_task', {'reference': 'rhf'}),
            ('base_task', {'conv_toll': 1e-8}),
            ('base_task', {'runtime': {'max_cycle': 'invalid'}}),
            ('base_task', {'spin': True}),
            ('template', {'runtime': {'conv_toll': 1e-8}}),
        ):
            with self.subTest(layer=layer, update=update):
                spec = h2_spec()
                if layer == 'template':
                    spec['case_design']['template']['request_updates'].update(update)
                else:
                    spec['base_task'].update(update)
                plan = build_study_plan(spec)
                issues = validate_study_plan(plan)
                self.assertEqual({issue.path for issue in issues},
                                 {'cases[{0}].request'.format(i) for i in range(4)})
                if layer == 'template':
                    self.assertEqual(len(issues), 4)
                    self.assertTrue(all('conv_toll' in issue.message for issue in issues))
                self.assertTrue(all(not case.prepared_task for case in plan.cases))
                with tempfile.TemporaryDirectory() as tmp, patch(
                    'computational_study_agent.executor._execute_contexts'
                ) as execute:
                    with self.assertRaises(ValueError):
                        run_study(plan, work_dir=tmp)
                    execute.assert_not_called()

    def test_nonfinite_modified_request_returns_a_validation_issue(self):
        plan = StudyApplicationService().prepare_plan(h2_spec()).plan
        plan.cases[0].request['runtime'] = {'conv_tol': float('nan')}
        issues = validate_study_plan(plan)
        self.assertTrue(issues)
        self.assertEqual(issues[0].path, 'cases[0].request')
        self.assertFalse(plan.cases[0].prepared_task)

    def test_web_build_plan_exposes_original_field_error(self):
        spec = h2_spec()
        spec['base_task']['reference'] = 'rhf'
        status, _headers, body = handle_study_plan_request(
            json.dumps({'study_spec': spec}).encode())
        payload = json.loads(body)
        self.assertEqual(status.value, 400)
        self.assertNotIn('plan', payload)
        self.assertIn('Unknown task_spec field(s): reference', payload['error'])
        self.assertEqual(len(payload['validation_issues']), 4)

    def test_preparation_saves_canonical_tasks_and_invalidates_changed_inputs(self):
        service = StudyApplicationService()
        plan = service.prepare_plan(h2_spec()).plan
        saved = StudyPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
        case = saved.cases[0]
        self.assertIsNone(cached_task_spec(case))
        live = plan.cases[0]
        self.assertIsNotNone(cached_task_spec(live))
        live.prepared_task['task_spec']['runtime']['max_cycle'] = 1234
        self.assertIsNone(cached_task_spec(live))
        self.assertNotEqual(prepare_molecular_task(live)[0]['runtime']['max_cycle'], 1234)
        self.assertEqual(case.prepared_task['task_spec']['method']['name'], 'hf')
        self.assertTrue(case.prepared_task['task_spec']['method']['restricted'])
        self.assertEqual(case.prepared_task['task_spec']['system']['atom'], case.request['atom'])
        case.request['atom'] = 'H 0 0 0; H 0 0 1.2'
        task, errors = prepare_molecular_task(case)
        self.assertFalse(errors)
        self.assertEqual(task['system']['atom'], case.request['atom'])
        case.request['reference'] = 'rhf'
        task, errors = prepare_molecular_task(case)
        self.assertIsNone(task)
        self.assertIn('reference', errors[0]['message'])
        self.assertFalse(case.prepared_task)

    def test_registry_owns_planner_vocabulary_and_reference_variants(self):
        schema = STUDY_SPEC_JSON_SCHEMA['schema']['properties']['base_task']
        fields = set(schema['properties'])
        self.assertEqual(fields, set(preferred_task_input_fields()))
        self.assertTrue({'method', 'xc', 'basis', 'max_cycle', 'outputs', 'solver', 'active_space'} <= fields)
        self.assertFalse(fields.intersection({'system', 'runtime', 'analysis', 'df', 'active_orbitals'}))
        preferred = preferred_task_input_map()
        for alias, path in task_input_alias_map().items():
            self.assertIn(alias, task_input_fields())
            self.assertIn(preferred[path].split('.')[0], fields)
        self.assertFalse(schema['additionalProperties'])
        self.assertNotIn('reference', schema['properties'])

        registry = default_registry()
        contract = registry.capability('shorthand', namespace='task.input')
        self.assertEqual(tuple(contract.metadata['fields']), task_input_fields())
        seed = {'base_task': {
            'method': {'name': 'Kohn-Sham', 'xc': 'pbe'}, 'system': {'basis': 'sto-3g'},
            'runtime': {'max_cycle': 30}, 'df': True,
        }}
        payload = _build_contract_repair_payload(
            'Compare RHF and Full CI', seed_spec=seed, structured_output=True, wiki_evidence={},
            invalid_payload={'base_task': {'max_cyle': 30}},
            validation_error=ValueError('Unknown field base_task.max_cyle'),
        )
        repair = json.loads(payload['messages'][-1]['content'])
        self.assertIn('max_cyle', repair['validation_error'])
        self.assertEqual(set(repair['preferred_task_input_fields']), fields)
        context = json.loads(payload['messages'][1]['content'])
        self.assertEqual(context['seed_study_spec']['base_task'], {
            'method': 'dft', 'xc': 'pbe', 'basis': 'sto-3g', 'max_cycle': 30,
            'density_fitting': {'enabled': True},
        })
        self.assertIn('df', seed['base_task'])
        context = context['registry_contracts']
        methods = {entry['id']: entry for entry in context['molecular.method']}
        self.assertEqual(registry.canonical_capability_id('full ci', namespace='molecular.method'), 'fci')
        self.assertNotIn('"aliases"', json.dumps(context))
        self.assertIn("keep the user's name", payload['messages'][0]['content'])
        variants = methods['hf']['contract']['metadata']['request_variants']
        for name, settings in variants.items():
            request = parse_user_request(json.dumps({'method': name}))
            self.assertEqual(request['method'], 'hf')
            self.assertEqual(request['restricted'], settings['restricted'])
        self.assertEqual(context['task.input'][0]['contract']['metadata'],
                         {'fields': list(preferred_task_input_fields())})
        with self.assertRaisesRegex(ValueError, 'reference'):
            task_spec_from_partial({'method': 'hf', 'reference': 'rhf'})

    def test_rejected_input_keeps_original_error_through_finalization(self):
        for update in ({'reference': 'rhf'}, {'runtime': {'max_cycle': 'invalid'}},
                       {'method': {'nam': 'hf'}}, {'job': {'nam': 'single_point'}}):
            with self.subTest(update=update), tempfile.TemporaryDirectory() as tmp:
                request = dict(h2_spec()['base_task'], **update)
                report = run_workflow_sequential(default_state(
                    json.dumps(request), work_dir=tmp,
                ))['task_report']
                self.assertEqual(report['execution_status'], 'blocked')
                self.assertEqual(report['errors'][0]['code'], 'invalid_task_input')
                self.assertIn(report['errors'][0]['message'], report['analysis_summary'])
                self.assertFalse(report['task_spec'])
                for key, value in request.items():
                    self.assertEqual(report['rejected_input'][key], value)
                self.assertIsNone(report['generated_input'])
                self.assertIsNone(report['approval'])

    def test_worker_returns_validation_report_instead_of_crashing(self):
        request = dict(h2_spec()['base_task'], reference='rhf')
        with tempfile.TemporaryDirectory() as tmp:
            report = LocalProcessExecutor(wall_time_seconds=30).execute_task(
                json.dumps(request), work_dir=tmp, run_id='invalid-input',
            )
            self.assertEqual(report['execution_status'], 'blocked')
            self.assertEqual(report['errors'][0]['code'], 'invalid_task_input')
            self.assertIn('reference', report['errors'][0]['message'])

    @unittest.skipUnless(importlib.util.find_spec('pyscf'), 'PySCF numerical runtime required')
    def test_h2_plan_executes_hf_and_fci_in_real_workers(self):
        spec = h2_spec()
        factors = [0.8, 1.2, 1.6, 2.0, 2.4]
        spec['case_design']['variables']['bond_factor'] = factors
        plan = StudyApplicationService().prepare_plan(spec).plan
        with tempfile.TemporaryDirectory() as tmp:
            report = run_study(plan, work_dir=tmp,
                               task_executor=LocalProcessExecutor(wall_time_seconds=60))
            self.assertEqual(report.status, 'succeeded')
            self.assertEqual(len(report.comparison_table), 10)
            energies = {}
            for case in plan.cases:
                directory = Path(tmp) / plan.study_id / 'cases' / case.case_id
                submitted = json.loads((directory / 'job-request.json').read_text())
                self.assertEqual(json.loads(submitted['request']),
                                 json.loads(json.dumps(case.prepared_task['task_spec'])))
                result = json.loads((directory / 'job-task-report.json').read_text())
                self.assertEqual(result['execution_status'], 'succeeded')
                energies[(case.variables['method'], case.variables['bond_factor'])] = result['structured_results']['energy']
            for factor in factors:
                self.assertLess(energies[('fci', factor)], energies[('hf', factor)])


if __name__ == '__main__':
    unittest.main()
