from __future__ import annotations

import json
import tempfile
import unittest.mock
from types import SimpleNamespace
from pathlib import Path

from computational_study_agent import StudyCase, StudyPlan
from computational_study_agent.application import StudyApplicationService
from computational_study_agent.executor import run_study
from computational_study_agent.gates.presentation import build_initial_plan_workflow, build_report_workflow
from computational_study_agent.costing import (
    CostApprovalRequired,
    approve_plan_cost,
    bind_execution_resources,
    ensure_plan_cost_estimate,
    estimate_plan_cost,
    normalize_resource_policy,
    require_plan_cost_approval,
)
from computational_study_agent.validation import validate_study_plan
from tests.computational_study_agent.support import StudyAgentTestCase, hubbard_dimer_spec


class StudyExecutionAndCostingTests(StudyAgentTestCase):
    def test_equivalent_system_inputs_preserve_fci_cost_review(self):
        service = StudyApplicationService()
        system = {'atom': 'H 0 0 0; H 0 0 1.4', 'basis': 'sto-3g', 'unit': 'Bohr'}
        for request in (system, {'system': system},
                        {**system, 'system': {'unit': 'a.u.'}, 'unit': None}):
            with self.subTest(request=request):
                plan = service.build_plan({
                    'system_type': 'molecular', 'base_task': {**request, 'method': 'fci'},
                    'resource_policy': {'determinant_review_threshold': 2, 'approved': 'false'},
                })
                resolved = plan.cases[0].prepared_task['task_spec']['system']
                self.assertEqual(resolved['unit'], 'Bohr')
                self.assertEqual(plan.cost_estimate['cases'][0]['determinant_count'], 4)
                self.assertEqual(plan.cost_estimate['status'], 'review_required')
                plan.cost_estimate['approved'] = 'false'
                with self.assertRaises(CostApprovalRequired):
                    require_plan_cost_approval(plan)

    def test_targeted_roots_share_cost_and_approval_across_input_forms(self):
        molecule = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'}
        cas = {**molecule, 'active_space': {'enabled': True, 'ncas': 2, 'nelecas': 2, 'approved': True}}
        model = {'model_hamiltonian': {'spec': hubbard_dimer_spec()}}
        for domain, base, solver in (
            ('molecular', {**molecule, 'method': 'fci'}, 'fci'),
            ('molecular', {**cas, 'method': 'casscf'}, 'fci'),
            ('molecular', {**cas, 'method': 'casci'}, 'block2_dmrg'),
            ('model_hamiltonian', {**model, 'method': 'fci'}, None),
            ('model_hamiltonian', model, 'block2_dmrg'),
        ):
            with self.subTest(domain=domain, method=base.get('method'), solver=solver):
                options = {}
                request = {**base, 'task_type': domain, 'solver': {'options': options}}
                if solver:
                    request['solver']['name'] = solver
                plan = StudyPlan(
                    study_id='roots', name='roots', objective='compare root budgets', system_type=domain,
                    cases=[StudyCase(case_id='point', label='point', request=request)], observables=['energy'],
                    resource_policy={'review_work_estimates': True, 'total_work_review_threshold': 1},
                )
                ground = ensure_plan_cost_estimate(plan)['cases'][0]
                self.assertEqual(ground['nroots'], 1)
                approve_plan_cost(plan, require_preview_match=True)
                request['outputs'] = ['energy', 'excited_states']
                inferred = ensure_plan_cost_estimate(plan)
                self.assertEqual(inferred['cases'][0]['nroots'], 2)
                self.assertEqual(inferred['totals']['work_units'], 2 * ground['work_units'])
                self.assertFalse(inferred['can_execute'])
                self.assertNotIn('nroots', options)
                approve_plan_cost(plan, require_preview_match=True)
                options['nroots'] = 2
                self.assertTrue(ensure_plan_cost_estimate(plan)['approved'])
                if solver == 'block2_dmrg':
                    module = 'solver.block2.excited_states'
                    override = {'nroots': 3}
                    request['workflow'] = {'modules': [module], 'module_config': {
                        'solver.block2.dmrg': {'bond_dimensions': [80]}, module: override,
                    }}
                    changed = ensure_plan_cost_estimate(plan)
                    self.assertFalse(changed['approved'])
                    self.assertEqual(changed['cases'][0]['nroots'], 3)
                    self.assertEqual(changed['cases'][0]['bond_dimension'], 80)
                    override['nroots'] = 5
                    code = 'block2_nroots_exceeds_spin_sector' if domain == 'molecular' else 'model_nroots_exceeds_spin_sector'
                    self.assertIn(code, [issue.code for issue in validate_study_plan(plan)])
                    self.assertEqual(options, {'nroots': 2})
                    request.pop('workflow')
                    ensure_plan_cost_estimate(plan)
                    approve_plan_cost(plan, require_preview_match=True)
                options['nroots'] = 3
                self.assertFalse(ensure_plan_cost_estimate(plan)['approved'])

    def test_block2_active_space_cost_uses_tensor_network_proxy(self):
        case = StudyCase(
            case_id='case-dmrg',
            label='DMRG CAS(18, 18)',
            request={
                'task_type': 'molecular',
                'atom': 'H 0 0 0; H 0 0 1',
                'basis': 'sto-3g',
                'method': 'casci',
                'solver': {'name': 'block2_dmrg', 'options': {'bond_dimensions': [100]}},
                'active_space': {'ncas': 18, 'nelecas': 18},
            },
        )

        # Work alone only requires approval when the policy explicitly asks for it.
        default_estimate = estimate_plan_cost([case], 'molecular')
        reviewed_estimate = estimate_plan_cost(
            [case],
            'molecular',
            {'total_work_review_threshold': 1, 'review_work_estimates': True},
        )

        self.assertGreater(default_estimate['totals']['work_units'], 10_000_000)
        self.assertFalse(default_estimate['approval_required'])
        self.assertTrue(default_estimate['can_execute'])
        self.assertTrue(reviewed_estimate['approval_required'])

        case.request['solver']['options'] = {'bond_dimensions': [100, 250], 'sweeps': 8, 'nroots': 2}
        estimate = estimate_plan_cost([case], 'molecular')
        item = estimate['cases'][0]
        self.assertEqual(item['solver'], 'block2_dmrg')
        self.assertEqual(item['estimation_model'], 'block2_dmrg_sweep_proxy')
        self.assertEqual(item['active_norb'], 18)
        self.assertEqual(item['bond_dimension'], 250)
        self.assertEqual(item['sweeps'], 8)
        self.assertEqual(item['nroots'], 2)
        self.assertGreater(item['work_units'], 0)
        self.assertGreater(item['memory_mb'], 0)

        # The Study shorthand and the executable solver must produce the
        # same estimate, including the schedule and the hard memory gate.
        solver = case.request.pop('solver')
        case.request.update(active_space_solver='block2', active_space_solver_options=solver['options'])
        case.request['active_space']['audit'] = {'reviewed': True}
        alias = estimate_plan_cost([case], 'molecular', {'memory_limit_mb': 128})
        self.assertEqual(alias['cases'][0], item)
        self.assertTrue(alias['resource_limit_exceeded'])
        self.assertNotIn('solver', case.request)
        self.assertIn('audit', case.request['active_space'])

        from computational_study_agent.gates.evaluators import active_space_approval_items
        case.request['workflow'] = {'module_config': {'solver.block2.dmrg': {'bond_dimensions': [20, 40]}}}
        case.request['active_space']['enabled'] = True
        estimate = estimate_plan_cost([case], 'molecular')['cases'][0]
        report = {'adaptive': {'refined_plan': {'cases': [case.to_dict()]}}}
        approval = active_space_approval_items(report, 'refined')[0]
        self.assertEqual(approval['solver'], estimate['solver'])
        self.assertEqual(estimate['bond_dimension'], 40)
        self.assertIn('max bond dimension=40', approval['detail'])

    def test_dmet_block2_cost_uses_embedded_impurity_dimensions(self):
        model_spec = {
            'model': 'hubbard',
            'nelec': [16, 16],
            'primitive_cell': {'basis_size': 2},
            'sites': [
                {'id': index, 'x': index, 'y': 0}
                for index in range(32)
            ],
            'bonds': [],
        }
        case = StudyCase(
            case_id='case-dmet-dmrg',
            label='DMET with a block2 impurity solver',
            request={
                'task_type': 'model_hamiltonian',
                'solver': {
                    'name': 'dmet',
                    'options': {
                        'impurity_solver': 'block2_dmrg',
                        'impurity_shape': [2, 1],
                        'impurity_solver_options': {'preset': 'screening'},
                    },
                },
                'model_hamiltonian': {'spec': model_spec},
            },
        )

        estimate = estimate_plan_cost([case], 'model_hamiltonian')
        item = estimate['cases'][0]

        self.assertEqual(item['method'], 'dmet')
        self.assertEqual(item['solver'], 'dmet')
        self.assertEqual(item['impurity_solver'], 'block2_dmrg')
        self.assertEqual(item['estimation_model'], 'dmet_block2_impurity_sweep_proxy')
        self.assertEqual(item['fragment_norb'], 4)
        self.assertEqual(item['norb'], 8)
        self.assertEqual(item['dimension_source'], 'dmet_fragment_plus_bath_upper_bound')
        self.assertEqual(item['bond_dimension'], 200)
        self.assertGreater(item['memory_mb'], 0)
        case.request['outputs'] = ['energy', 'gap']
        self.assertEqual(estimate_plan_cost([case], 'model_hamiltonian')['cases'][0], item)

    def test_slurm_memory_limit_is_a_hard_gate(self):
        case = StudyCase(
            case_id='case-dmrg',
            label='DMRG CAS(18, 18)',
            request={
                'task_type': 'molecular',
                'atom': 'H 0 0 0; H 0 0 1',
                'basis': 'sto-3g',
                'method': 'casci',
                'solver': {'name': 'block2_dmrg', 'options': {'bond_dimensions': [250]}},
                'active_space': {'ncas': 18, 'nelecas': 18},
            },
        )

        blocked = estimate_plan_cost(
            [case],
            'molecular',
            {'memory_limit_mb': 128, 'memory_limit_source': 'slurm_profile'},
        )
        allowed = estimate_plan_cost(
            [case],
            'molecular',
            {'memory_limit_mb': 256, 'memory_limit_source': 'slurm_profile'},
        )

        self.assertTrue(blocked['resource_limit_exceeded'])
        self.assertFalse(blocked['approval_allowed'])
        self.assertFalse(blocked['can_execute'])
        self.assertEqual(blocked['status'], 'blocked')
        self.assertFalse(allowed['approval_required'])
        self.assertTrue(allowed['can_execute'])

    def test_requested_memory_cap_survives_every_executor(self):
        def slurm(memory):
            return SimpleNamespace(describe=lambda: {'default_resource_limits': {'memory_mb': memory}})

        for requested, bound, source in ((1, 1, None), (128000, 64000, 'slurm_profile')):
            with self.subTest(requested=requested):
                remote, _ = bind_execution_resources({'memory_limit_mb': requested}, slurm(64000), None)
                self.assertEqual(remote['memory_limit_mb'], bound)
                self.assertEqual(remote.get('memory_limit_source'), source)
                local, _ = bind_execution_resources(normalize_resource_policy(remote), None, None)
                self.assertEqual(local['memory_limit_mb'], requested)

    def test_active_space_approval_does_not_invalidate_cost_approval(self):
        plan = StudyPlan(
            study_id='cas-cost',
            name='cas-cost',
            objective='keep scientific and resource approvals independent',
            system_type='molecular',
            cases=[StudyCase(
                case_id='case-0001',
                label='CAS(14, 14)',
                request={
                    'task_type': 'molecular',
                    'atom': 'N 0 0 0; N 0 0 1.1',
                    'basis': 'sto-3g',
                    'method': 'casscf',
                    'active_space': {'ncas': 14, 'nelecas': 14, 'approved': False},
                },
            )],
            observables=['energy'],
        )
        first = ensure_plan_cost_estimate(plan)
        self.assertTrue(first['approval_required'])
        approve_plan_cost(plan, require_preview_match=True)
        request = plan.cases[0].request
        request['active_space']['approved'] = True
        self.assertTrue(ensure_plan_cost_estimate(plan)['approved'])
        request['active_space_approved'] = request['active_space'].pop('approved')
        refreshed = ensure_plan_cost_estimate(plan)

        self.assertTrue(refreshed['approved'])
        self.assertNotIn('approval_invalidated', refreshed)

    def test_study_checkpoint_reuses_succeeded_cases_and_invalidates_changed_case(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = self._resumable_molecular_plan()
            with unittest.mock.patch(
                'pyscf_agent.executors.local.run_workflow_sequential',
                side_effect=self._mock_succeeded_workflow,
            ) as execute:
                first_report = run_study(plan, work_dir=tmpdir)
                resumed_report = run_study(plan, work_dir=tmpdir)
                changed_plan = self._resumable_molecular_plan()
                changed_plan.cases[0].request['method'] = 'ccsd'
                changed_report = run_study(changed_plan, work_dir=tmpdir)

            self.assertEqual(execute.call_count, 3)
            self.assertEqual(first_report.execution['executor']['executor_id'], 'local')
            self.assertEqual(first_report.execution['executor']['execution_mode'], 'synchronous')
            self.assertEqual(first_report.execution['counts']['executed'], 2)
            self.assertEqual(resumed_report.execution['counts']['resumed'], 2)
            changed_sources = {
                row['case_id']: row['execution_source']
                for row in changed_report.comparison_table
            }
            self.assertEqual(changed_sources['case-0001'], 'executed')
            self.assertEqual(changed_sources['case-0002'], 'resumed')
            state_path = Path(tmpdir) / plan.study_id / 'study-state.json'
            state_payload = json.loads(state_path.read_text(encoding='utf-8'))
            self.assertEqual(state_payload['schema'], 'pyscf-agent.study-state.v1')
            self.assertEqual(len(state_payload['cases']), 2)

    def test_study_resolves_adjacent_case_1rdm_before_execution(self):
        plan = self._resumable_molecular_plan(method='ccsd')
        plan.study_id = 'adjacent-1rdm-continuation'
        # The donor's implicit closed-shell reference and explicit RHF must match.
        plan.cases[1].request['restricted'] = True
        plan.cases[1].request['initial_state'] = {
            'mode': 'projected_1rdm',
            'source_case_id': 'case-0001',
            'source_artifact': {
                'kind': 'one_particle_state',
                'deferred_case_id': 'case-0001',
            },
        }
        executor = unittest.mock.Mock()
        executor.describe.return_value = {
            'executor_id': 'test',
            'execution_mode': 'synchronous',
        }

        def execute_task(request_text, **kwargs):
            request = json.loads(request_text)
            run_id = kwargs['run_id']
            if run_id.startswith('case-0001'):
                self.assertEqual(request['initial_state']['mode'], 'none')
                artifact = {
                    'kind': 'one_particle_state',
                    'path': '/tmp/generated-' + run_id + '.npz',
                }
            else:
                initial_state = request['initial_state']
                self.assertEqual(initial_state['source_case_id'], 'case-0001')
                self.assertEqual(
                    initial_state['source_artifact']['path'],
                    '/tmp/generated-case-0001.npz',
                )
                artifact = {
                    'kind': 'one_particle_state',
                    'path': '/tmp/generated-case-0002.npz',
                }
            return {
                'execution_status': 'succeeded',
                'work_dir': kwargs['work_dir'],
                'run_id': run_id,
                'structured_results': {
                    'task_type': 'molecular',
                    'method': 'ccsd',
                    'final_energy': -1.0,
                },
                'artifacts': [artifact],
            }

        executor.execute_task.side_effect = execute_task
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study(
                plan,
                work_dir=tmpdir,
                task_executor=executor,
            )
            self.assertEqual(executor.execute_task.call_count, 2)
            from tests.computational_study_agent.test_study_background import inline_launcher

            service = StudyApplicationService(task_executor=executor, execution_config={'execution_target': 'local'})
            service._study_launcher = inline_launcher(service)
            for selected in ('case-0002', 'case-0001'):
                action = dict(study_id=plan.study_id,
                              case_ids=[selected], case_overrides={})
                preview = service.prepare_retry(action, work_dir=tmpdir)
                self.assertEqual(preview['execution_case_ids'], [selected])
                service.start_retry(plan.study_id, preview['action_id'], work_dir=tmpdir)
            # Collect the child from its actual donor, even after a new parent Run.
            collected = service.collect_study(plan.study_id, work_dir=tmpdir)
            self.assertEqual([case['attempt_count'] for case in collected.cases], [2, 2])
            pinned = collected.cases[1]['request']['initial_state']['source_artifact']
            self.assertEqual(pinned['source_run_id'], 'case-0001')
            self.assertEqual(pinned['path'], '/tmp/generated-case-0001.npz')
            saved_path = Path(tmpdir) / plan.study_id / 'study-plan.json'
            saved = json.loads(saved_path.read_text())
            for edit, reason in (({'restricted': False}, 'reference policy'), ({'basis': '6-31g'}, 'same molecular basis')):
                with self.subTest(edit=edit):
                    changed = json.loads(json.dumps(saved))
                    changed['cases'][1]['request'].update(edit)
                    saved_path.write_text(json.dumps(changed))
                    action = dict(study_id=plan.study_id,
                                  case_ids=['case-0002'], case_overrides={})
                    with self.assertRaisesRegex(ValueError, 'case-0001.*' + reason):
                        service.prepare_retry(action, work_dir=tmpdir)

        self.assertEqual(executor.execute_task.call_count, 4)
        self.assertEqual(report.status, 'succeeded')
        resolved_state = report.cases[1]['request']['initial_state']
        self.assertEqual(
            resolved_state['source_artifact']['path'],
            '/tmp/generated-case-0001.npz',
        )

    def test_study_checkpoint_limits_automatic_failed_case_retries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = self._resumable_molecular_plan()
            plan.cases = [plan.cases[0]]
            with unittest.mock.patch(
                'pyscf_agent.executors.local.run_workflow_sequential',
                side_effect=self._mock_failed_workflow,
            ) as execute:
                run_study(plan, work_dir=tmpdir, max_case_attempts=2)
                run_study(plan, work_dir=tmpdir, max_case_attempts=2)
                limited_report = run_study(plan, work_dir=tmpdir, max_case_attempts=2)
                forced_report = run_study(
                    plan,
                    work_dir=tmpdir,
                    max_case_attempts=2,
                    rerun_case_ids=['case-0001'],
                )

            self.assertEqual(execute.call_count, 3)
            self.assertEqual(limited_report.execution['counts']['attempt_limit_reached'], 1)
            self.assertEqual(limited_report.cases[0]['attempt_count'], 2)
            self.assertEqual(forced_report.cases[0]['attempt_count'], 3)
            approval_sources = [
                item.get('details', {}).get('source')
                for item in forced_report.lifecycle['history']
                if item.get('event') == 'approval_granted'
            ]
            self.assertIn('automatic_retry', approval_sources)
            self.assertIn('explicit_rerun', approval_sources)

    def test_large_fci_plan_needs_approval_before_execution(self):
        model_spec = {
            'model': 'hubbard', 'nelec': [12, 12], 'bonds': [],
            'sites': [{'id': index, 'x': index, 'y': 0} for index in range(24)],
        }
        case = StudyCase(
            case_id='case-0001', label='large fci', model_spec=model_spec,
            request={'task_type': 'model_hamiltonian', 'solver': 'fci', 'model_hamiltonian': {'spec': model_spec}},
        )
        estimate = estimate_plan_cost([case], 'model_hamiltonian')
        self.assertTrue(estimate['approval_required'])
        self.assertFalse(estimate['can_execute'])
        self.assertGreater(estimate['cases'][0]['determinant_count'], 1_000_000)
        for approved, expected in ((False, CostApprovalRequired), (True, RuntimeError)):
            plan = StudyPlan(
                study_id='cost-gate', name='cost-gate', objective='validate cost approval',
                system_type='model_hamiltonian', cases=[case], observables=['energy'],
                resource_policy={'approved': approved},
            )
            with self.subTest(approved=approved), tempfile.TemporaryDirectory() as tmpdir, unittest.mock.patch(
                'pyscf_agent.executors.local.run_workflow_sequential', side_effect=RuntimeError('executor reached'),
            ) as runner, self.assertRaises(expected):
                run_study(plan, work_dir=tmpdir)
            self.assertEqual(runner.called, approved)

    def test_full_fci_diagonalization_uses_dense_cost_and_limit(self):
        def model_spec(site_count, nelec):
            return {
                'model': 'hubbard',
                'nelec': nelec,
                'sites': [{'id': index, 'x': index, 'y': 0} for index in range(site_count)],
                'bonds': [],
            }

        supported_case = StudyCase(
            case_id='case-0001',
            label='8-site full spectrum',
            request={
                'task_type': 'model_hamiltonian',
                'solver': 'fci',
                'model_hamiltonian': {'spec': model_spec(8, [4, 4])},
                'analysis': {'outputs': ['energy', 'strong_correlation_diagnostics']},
            },
        )
        supported_estimate = estimate_plan_cost([supported_case], 'model_hamiltonian')
        supported_cost = supported_estimate['cases'][0]
        self.assertEqual(supported_cost['estimation_model'], 'fci_full_diagonalization')
        self.assertTrue(supported_cost['full_diagonalization_supported'])
        self.assertGreater(supported_cost['memory_mb'], 512)
        self.assertTrue(supported_estimate['approval_required'])

        supported_case.request['analysis']['outputs'].append('excited_states')
        multi = estimate_plan_cost([supported_case], 'model_hamiltonian')['cases'][0]
        self.assertEqual(multi['nroots'], 2)
        self.assertEqual(multi['work_units'] - supported_cost['work_units'], supported_cost['determinant_count'])
        self.assertEqual(multi['dense_matrix_memory_mb'], supported_cost['dense_matrix_memory_mb'])

        supported_case.request.update(analysis={'outputs': ['energy']}, outputs='gap')
        supported_case.request.pop('solver')
        for alias in ('model', 'model-hamiltonian'):
            with self.subTest(alias=alias):
                self.assertEqual(estimate_plan_cost([supported_case], alias)['cases'][0], supported_cost)

        unsupported_plan = StudyPlan(
            study_id='full-diag-limit',
            name='full-diag-limit',
            objective='reject excessive full diagonalization',
            system_type='model_hamiltonian',
            cases=[StudyCase(
                case_id='case-0001',
                label='10-site full spectrum',
                request={
                    'task_type': 'model_hamiltonian',
                    'solver': 'fci',
                    'model_hamiltonian': {'spec': model_spec(10, [5, 5])},
                    'analysis': {'outputs': ['strong_correlation_diagnostics']},
                },
            )],
            observables=['strong_correlation_diagnostics'],
        )
        issues = validate_study_plan(unsupported_plan)
        self.assertTrue(any(issue.code == 'unsupported_full_fci_diagonalization' for issue in issues))

    def test_cost_approval_is_invalidated_when_the_cost_changes(self):
        model_spec = {
            'model': 'hubbard',
            'nelec': [4, 4],
            'sites': [{'id': index, 'x': index, 'y': 0, 'U': 4} for index in range(8)],
            'bonds': [],
        }
        plan = StudyPlan(
            study_id='cost-approval',
            name='cost-approval',
            objective='verify cost approval binding',
            system_type='model_hamiltonian',
            cases=[StudyCase(
                case_id='case-0001',
                label='full spectrum',
                request={
                    'task_type': 'model_hamiltonian',
                    'solver': 'fci',
                    'model_hamiltonian': {'spec': model_spec},
                    'analysis': {'outputs': ['strong_correlation_diagnostics']},
                },
            )],
            observables=['strong_correlation_diagnostics'],
        )
        first = ensure_plan_cost_estimate(plan)
        self.assertTrue(first['approval_required'])
        approve_plan_cost(plan, require_preview_match=True)
        self.assertTrue(ensure_plan_cost_estimate(plan)['approved'])

        with tempfile.TemporaryDirectory() as tmpdir, self.assertRaises(CostApprovalRequired):
            run_study(plan, work_dir=tmpdir, resource_profile='other')

        spec = plan.cases[0].request['model_hamiltonian']['spec']
        spec['sites'].append({'id': 8, 'x': 8, 'y': 0, 'U': 4})

        refreshed = ensure_plan_cost_estimate(plan)
        self.assertTrue(refreshed['approval_invalidated'])
        self.assertFalse(refreshed['approved'])
        with self.assertRaises(CostApprovalRequired):
            require_plan_cost_approval(plan)

    def test_adaptive_workflow_exposes_cost_review_before_execution(self):
        estimate = {
            'approval_required': True,
            'approved': False,
            'review_reason': 'case-0001: determinant space reaches the review threshold',
            'cases': [{
                'case_id': 'case-0001',
                'label': 'large fci',
                'method': 'fci',
                'determinant_count': 2_000_000,
                'memory_mb': 128.0,
            }],
        }
        plan = {'cases': [{'case_id': 'case-0001'}], 'cost_estimate': estimate}
        initial_workflow = build_initial_plan_workflow(plan)
        self.assertEqual(initial_workflow['stage'], 'cost_review_required')
        self.assertEqual(initial_workflow['allowed_actions'][0]['id'], 'approve_cost_estimate')

        report = {
            'system_type': 'molecular',
            'adaptive': {
                'refined_plan': plan,
                'recovery_plan': None,
            },
        }
        self.assertEqual(build_report_workflow(report)['stage'], 'cost_review_required')
