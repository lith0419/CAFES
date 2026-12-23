from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from computational_study_agent.planner import build_study_plan
from computational_study_agent.application.service import StudyApplicationService
from computational_study_agent.module_runtime import get_study_module_runtime_registry
from computational_study_agent.schema import StudySpec

from pyscf_agent.application.calculation_service import CalculationApplicationService
from pyscf_agent.backend.parsing import task_spec_from_partial
from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.backend.artifacts import write_text_artifact
from pyscf_agent.backend.execution import generate_input_script, task_reporter
from pyscf_agent.backend.module_compilation import module_compiler
from pyscf_agent.backend.module_runtime import (
    get_default_runtime_dispatcher,
    get_default_runtime_registry,
)
from pyscf_agent.backend.probe_modules import active_space_probe_refinement_decision
from pyscf_agent.backend.state import default_state
from pyscf_agent.registry import default_registry
from pyscf_agent.workflow_modules import (
    DataPortContract,
    ModuleCompatibility,
    ResolvedModuleContract,
    ModuleRuntimeAdapter,
    ModuleRuntimeRegistry,
    WorkflowCompilationError,
    WorkflowRuntimeDispatcher,
    WorkflowRuntimeError,
    compile_study_workflow,
    compile_task_workflow,
    validate_runtime_configuration,
)
from pyscf_agent.workflow_modules.runtime import (
    ModuleInvocation,
    RuntimeIssue,
    record_module_observation,
)


def _port(name):
    return DataPortContract(name=name)


def _module(
    module_id,
    *,
    required=(),
    provided=(),
    always=True,
    stage='task.diagnose',
    **kwargs
):
    return ResolvedModuleContract(
        module_id=module_id,
        version='1.0',
        permitted_stages=(stage,),
        default_stage=stage,
        required_inputs=tuple(_port(item) for item in required),
        provided_outputs=tuple(_port(item) for item in provided),
        always_select=always,
        provider_id='provider.tests',
        runtime_id='tests.' + module_id,
        **kwargs
    )


class WorkflowModuleCompilerTests(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()

    @staticmethod
    def _spec(payload=None):
        return task_spec_to_dict(task_spec_from_dict(payload or {
            'task_type': 'molecular',
            'method': {'name': 'mp2'},
        }))

    def test_default_registry_exposes_strongly_typed_module_contracts(self):
        contract = self.registry.module('core.execution')
        self.assertIsNotNone(contract)
        self.assertEqual(contract.default_stage, 'task.execute')
        self.assertIn('task.generated_input', [item.name for item in contract.required_inputs])
        payload = self.registry.as_dict()
        entries = payload['registry']['entries']
        task_modules = [
            item['contract']
            for item in entries
            if item['kind'] == 'module' and item['namespace'] == 'task.module'
        ]
        study_modules = [
            item['contract']
            for item in entries
            if item['kind'] == 'module' and item['namespace'] == 'study.module'
        ]
        self.assertIn('core.execution', [item['module_id'] for item in task_modules])
        self.assertIn('molecular.active_space_probe', [
            item['module_id'] for item in task_modules
        ])
        self.assertIn('core.study_plan', [item['module_id'] for item in study_modules])
        self.assertIn('analysis.block2.state_tracking', [
            item['module_id'] for item in study_modules
        ])

    def test_runtime_observations_share_one_uniform_contract(self):
        state = {'execution_status': 'running'}
        invocation = ModuleInvocation(
            workflow_id='workflow-test',
            module_id='tests.module',
            runtime_id='tests.runtime',
            stage='task.analyze',
            configuration={'threshold': 0.1},
        )

        observation = record_module_observation(
            state,
            invocation,
            'completed',
            provided_result_paths=('diagnostics',),
            provider='tests',
        )

        self.assertEqual(observation['execution_status'], 'running')
        self.assertEqual(observation['configuration'], {'threshold': 0.1})
        self.assertEqual(observation['provided_result_paths'], ['diagnostics'])
        self.assertEqual(observation['provider'], 'tests')
        self.assertEqual(state['module_runtime_observations'], [observation])

    def test_default_molecular_workflow_is_compiled_in_dependency_order(self):
        result = compile_task_workflow(self._spec(), self.registry.modules_for(scope='task'))
        self.assertEqual(result.execution_order[0], 'core.input_generation')
        self.assertEqual(result.execution_order[-1], 'core.task_report')
        self.assertIn('molecular.correlation_diagnostics', result.execution_order)
        self.assertEqual(result.provenance['status'], 'compiled')
        self.assertTrue(result.workflow_id.startswith('workflow-'))

        configuration = result.to_dict()
        runtime_registry = get_default_runtime_registry()
        self.assertEqual(validate_runtime_configuration(configuration, runtime_registry), ())
        self.assertTrue(all(
            runtime_registry.resolve(node['runtime_id']) is not None
            for node in configuration['nodes']
        ))

        reversed_modules = list(reversed(self.registry.modules_for(scope='task')))
        second = compile_task_workflow(self._spec(), reversed_modules)
        self.assertNotEqual(result.workflow_id, second.workflow_id)
        self.assertEqual(result.execution_order, second.execution_order)
        self.assertNotIn('registry_sha256', configuration)
        self.assertNotIn('task_spec_sha256', configuration)

        configuration['nodes'][0]['runtime_id'] = 'missing.runtime'
        issues = validate_runtime_configuration(configuration, runtime_registry)
        self.assertIn('unknown_runtime_adapter', [issue.code for issue in issues])

    def test_numerical_modules_use_independent_runtime_handlers(self):
        runtime_registry = get_default_runtime_registry()
        for runtime_id in (
            'pyscf_agent.backend.correlation_diagnostics',
            'pyscf_agent.backend.orbital_processing',
            'pyscf_agent.backend.active_space.audit',
            'pyscf_agent.backend.model_hamiltonian.diagnostics',
            'pyscf_agent.backend.periodic.band_analysis',
        ):
            with self.subTest(runtime_id=runtime_id):
                self.assertEqual(runtime_registry.resolve(runtime_id).mode, 'handler')

    def test_model_and_periodic_modules_activate_only_for_requested_outputs(self):
        model_base = {
            'task_type': 'model_hamiltonian',
            'solver': {'name': 'fci'},
            'analysis': {'outputs': ['energy']},
        }
        energy_only = compile_task_workflow(model_base, self.registry.modules_for(scope='task'))
        self.assertNotIn('model.correlation_diagnostics', energy_only.execution_order)
        model_base['analysis']['outputs'].append('strong_correlation_diagnostics')
        diagnostics = compile_task_workflow(model_base, self.registry.modules_for(scope='task'))
        self.assertIn('model.correlation_diagnostics', diagnostics.execution_order)

        periodic = {
            'task_type': 'periodic',
            'method': {'name': 'hf'},
            'analysis': {'outputs': ['energy', 'band_structure']},
        }
        band_workflow = compile_task_workflow(periodic, self.registry.modules_for(scope='task'))
        self.assertIn('periodic.band_analysis', band_workflow.execution_order)

    def test_dmet_reference_density_strategy_is_an_exclusive_prepare_module(self):
        for strategy in ('pm', 'af', 'fm', 'cdw'):
            with self.subTest(strategy=strategy):
                spec = {
                    'task_type': 'model_hamiltonian',
                    'solver': {
                        'name': 'dmet',
                        'options': {'reference_density_guess': strategy},
                    },
                }
                workflow = compile_task_workflow(
                    spec,
                    self.registry.modules_for(scope='task'),
                )
                selected = [
                    module_id for module_id in workflow.execution_order
                    if module_id.startswith('embedding.libdmet.reference_density.')
                ]

                self.assertEqual(
                    selected,
                    ['embedding.libdmet.reference_density.{0}'.format(strategy)],
                )
                self.assertLess(
                    workflow.execution_order.index(selected[0]),
                    workflow.execution_order.index('embedding.libdmet.dmet'),
                )

    def test_molecular_numerical_modules_run_before_result_analysis(self):
        spec = self._spec({
            'task_type': 'molecular',
            'method': {'name': 'hf'},
            'orbital_processing': {'enabled': True},
            'active_space': {'enabled': True},
        })
        order = list(compile_task_workflow(spec, self.registry.modules_for(scope='task')).execution_order)
        analysis_index = order.index('core.result_analysis')
        for module_id in (
            'molecular.correlation_diagnostics',
            'molecular.orbital_processing',
            'molecular.active_space_audit',
        ):
            self.assertLess(order.index(module_id), analysis_index)

    def test_active_space_probe_is_independent_from_target_block2_solver(self):
        spec = self._spec({
            'task_type': 'molecular',
            'method': {'name': 'mp2'},
            'active_space': {
                'enabled': True,
                'selection_method': 'occupation_window',
                'target_method': 'casscf',
                'target_solver': 'block2_dmrg',
                'target_solver_options': {'nroots': 2},
            },
            'workflow': {'modules': ['molecular.active_space_probe']},
        })

        workflow = compile_task_workflow(spec, self.registry.modules_for(scope='task'))

        self.assertIn('molecular.active_space_probe', workflow.execution_order)
        self.assertNotIn('solver.block2.dmrg', workflow.execution_order)
        self.assertLess(
            workflow.execution_order.index('molecular.active_space_probe'),
            workflow.execution_order.index('core.input_generation'),
        )
        self.assertEqual(
            validate_runtime_configuration(
                workflow.to_dict(),
                get_default_runtime_registry(),
            ),
            (),
        )

    def test_auto_active_space_probe_compiles_scf_first_refinement(self):
        prepared = CalculationApplicationService().prepare_active_space_probe({
            'task_type': 'molecular',
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'casscf',
        })
        spec = task_spec_to_dict(task_spec_from_partial(prepared['probe_request']))
        workflow = compile_task_workflow(spec, self.registry.modules_for(scope='task'))

        self.assertEqual(spec['method']['name'], 'hf')
        self.assertIn('molecular.active_space_probe_refinement', workflow.execution_order)
        self.assertLess(
            workflow.execution_order.index('core.result_extraction'),
            workflow.execution_order.index('molecular.active_space_probe_refinement'),
        )
        self.assertLess(
            workflow.execution_order.index('molecular.active_space_probe_refinement'),
            workflow.execution_order.index('molecular.active_space_audit'),
        )
        script = generate_input_script(task_spec_from_dict(spec))
        self.assertIn('run_workflow_sequential', script)
        self.assertNotIn('_run_pyscf_task', script)

    def test_active_space_probe_refinement_uses_candidate_and_scf_risks(self):
        risks = {
            'scf_stability': {'status': 'completed', 'stable': False},
            'frontier_orbital_degeneracy': {'status': 'available', 'score': 0.5},
            'molecular_correlation_risk': {'overall_score': 0.36},
        }
        for flags, diagnostics, reasons in (
            ([], None, []),
            (['orbital_mapping_ambiguous'], None, ['orbital_mapping_ambiguous']),
            ([], risks, ['scf_instability', 'frontier_orbital_degeneracy', 'near_correlation_decision_boundary']),
        ):
            with self.subTest(reasons=reasons):
                decision = active_space_probe_refinement_decision({
                    'ncas': 6, 'nelecas': 6,
                    'audit': {
                        'selected_candidate_method': 'chemical_valence',
                        'candidate_active_spaces': [{
                            'method': 'chemical_valence', 'status': 'available',
                            'evaluation': {'risk_flags': flags},
                        }],
                        'ncas_nelecas_consistency': {'consistent': True},
                    },
                    'audit_summary': None if flags else {'selection_confidence': 'high'},
                }, diagnostics=diagnostics)
                self.assertEqual(decision['refinement_required'], bool(reasons))
                for reason in reasons:
                    self.assertIn(reason, decision['reasons'])
                if not reasons:
                    self.assertEqual(decision['status'], 'review_ready')

    def test_active_space_probe_runtime_records_target_without_loading_solver(self):
        module = 'molecular.active_space_probe'
        for method, solver in (('mp2', 'block2_dmrg'), ('fci', 'fci')):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as work_dir:
                workflow = {'modules': [module]}
                space = {
                    'enabled': True, 'selection_method': 'occupation_window',
                    'target_method': 'casscf', 'target_solver': solver,
                }
                if method == 'fci':
                    workflow['module_config'] = {module: {
                        'requested_strategy': 'fci', 'probe_method': 'fci',
                        'occupation_window': [0.02, 1.98],
                    }}
                else:
                    space['target_solver_options'] = {'nroots': 2}
                spec = self._spec({
                    'task_type': 'molecular',
                    'system': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'},
                    'method': {'name': method, 'restricted': False},
                    'active_space': space, 'workflow': workflow,
                })
                state = default_state('{}', work_dir=work_dir, run_id='probe-runtime')
                state['task_spec'] = spec
                state['workflow_configuration'] = compile_task_workflow(
                    spec, self.registry.modules_for(scope='task'),
                ).to_dict()
                result = get_default_runtime_dispatcher().run_stage(state, 'task.prepare')
                probe = result['active_space_probe']
                self.assertEqual(probe['probe_method'], method)
                self.assertEqual(probe['target_method'], 'casscf')
                self.assertEqual(probe['target_solver'], solver)
                if method == 'fci':
                    self.assertEqual(probe['requested_strategy'], 'fci')
                self.assertNotIn('solver_provider', result)
                self.assertEqual(result['calculation_role'], 'active_space_probe')
                report = task_reporter(result)['task_report']
                self.assertEqual(report['calculation_role'], 'active_space_probe')
                self.assertEqual(report['task_spec']['method']['name'], method)
                observation = next(item for item in result['module_runtime_observations']
                                   if item.get('module_id') == module)
                self.assertEqual(observation['role'], 'active_space_probe')
                self.assertEqual(observation['status'], 'completed')

    def test_rewriting_artifact_path_replaces_stale_provenance(self):
        with tempfile.TemporaryDirectory() as work_dir:
            state = default_state('{}', work_dir=work_dir, run_id='artifact-refresh')
            write_text_artifact(state, 'structured_results', 'result.json', 'first')
            write_text_artifact(state, 'structured_results', 'result.json', 'second')
            matching = [item for item in state['artifacts'] if Path(item['path']).name == 'result.json']
            self.assertEqual(len(matching), 1)
            self.assertEqual(matching[0]['size_bytes'], len('second'))

    def test_dispatcher_invokes_compiled_hook_order_and_records_trace(self):
        calls = []

        def handler(state, invocation):
            state = dict(state)
            calls.append(invocation.module_id)
            state.setdefault('values', []).append(invocation.configuration['value'])
            return state

        runtime_registry = ModuleRuntimeRegistry([
            ModuleRuntimeAdapter('tests.runtime', handler, ('task.diagnose',)),
        ])
        configuration = {
            'workflow_id': 'workflow-test',
            'nodes': [
                {
                    'module_id': 'module.a',
                    'runtime_id': 'tests.runtime',
                    'stage': 'task.diagnose',
                    'configuration': {'value': 'a'},
                    'required_inputs': [],
                    'provided_outputs': [{'name': 'data.a'}],
                },
                {
                    'module_id': 'module.b',
                    'runtime_id': 'tests.runtime',
                    'stage': 'task.diagnose',
                    'configuration': {'value': 'b'},
                    'required_inputs': [{'name': 'data.a'}],
                    'provided_outputs': [{'name': 'data.b'}],
                },
            ],
            'hooks': {'task.diagnose': ['module.a', 'module.b']},
            'execution_order': ['module.a', 'module.b'],
        }
        result = WorkflowRuntimeDispatcher(runtime_registry).run_stage(
            {'workflow_configuration': configuration, 'module_execution_trace': []},
            'task.diagnose',
        )
        self.assertEqual(calls, ['module.a', 'module.b'])
        self.assertEqual(result['values'], ['a', 'b'])
        self.assertEqual(
            [entry['module_id'] for entry in result['module_execution_trace']],
            ['module.a', 'module.b'],
        )
        self.assertTrue(all(
            entry['status'] == 'completed'
            for entry in result['module_execution_trace']
        ))

    def test_dispatcher_rejects_hook_order_that_differs_from_compiler_order(self):
        runtime_registry = ModuleRuntimeRegistry([
            ModuleRuntimeAdapter(
                'tests.runtime',
                lambda state, _invocation: state,
                ('task.diagnose',),
            ),
        ])
        configuration = {
            'workflow_id': 'workflow-test',
            'nodes': [
                {'module_id': 'module.a', 'runtime_id': 'tests.runtime', 'stage': 'task.diagnose'},
                {'module_id': 'module.b', 'runtime_id': 'tests.runtime', 'stage': 'task.diagnose'},
            ],
            'hooks': {'task.diagnose': ['module.b', 'module.a']},
            'execution_order': ['module.a', 'module.b'],
        }
        with self.assertRaises(WorkflowRuntimeError):
            WorkflowRuntimeDispatcher(runtime_registry).run_stage(
                {'workflow_configuration': configuration},
                'task.diagnose',
            )

    def test_dispatcher_preserves_failed_module_trace_and_identity(self):
        def fail(_state, _invocation):
            raise ValueError('invalid provider option')

        def structured(state, _invocation):
            raise WorkflowRuntimeError(
                (RuntimeIssue('provider_failed', 'provider retained diagnostic output'),),
                state=dict(state, provider_failure_artifact='/tmp/provider.log'),
            )

        for stage, handler, options in (
            ('task.prepare', fail, {'nroots': 4}),
            ('task.execute', structured, {}),
        ):
            with self.subTest(stage=stage):
                runtime_registry = ModuleRuntimeRegistry([
                    ModuleRuntimeAdapter('tests.failure', handler, (stage,)),
                ])
                configuration = {
                    'workflow_id': 'workflow-test',
                    'nodes': [{
                        'module_id': 'module.failure', 'runtime_id': 'tests.failure',
                        'stage': stage, 'configuration': options,
                    }],
                    'hooks': {stage: ['module.failure']},
                    'execution_order': ['module.failure'],
                }
                with self.assertRaises(WorkflowRuntimeError) as caught:
                    WorkflowRuntimeDispatcher(runtime_registry).run_stage(
                        {'workflow_configuration': configuration, 'module_execution_trace': []}, stage,
                    )
                self.assertEqual(caught.exception.issues[0].module_id, 'module.failure')
                state = caught.exception.state
                self.assertEqual(state['module_execution_trace'][0]['status'], 'failed')
                if handler is structured:
                    self.assertEqual(state['provider_failure_artifact'], '/tmp/provider.log')
                else:
                    self.assertIn('invalid provider option', state['module_execution_trace'][0]['error'])

    def test_explicit_module_configuration_is_merged_and_validated(self):
        spec = self._spec({
            'task_type': 'molecular',
            'method': {'name': 'casscf'},
            'active_space': {'enabled': True},
            'workflow': {
                'modules': ['molecular.active_space_audit'],
                'module_config': {
                    'molecular.active_space_audit': {'candidate_limit': 7},
                },
            },
        })
        result = compile_task_workflow(spec, self.registry.modules_for(scope='task'))
        node = next(item for item in result.nodes if item['module_id'] == 'molecular.active_space_audit')
        self.assertEqual(node['configuration']['candidate_limit'], 7)
        self.assertTrue(node['configuration']['require_approval'])

    def test_unique_data_provider_is_inserted_in_auto_mode(self):
        contracts = [
            _module('provider', provided=('data.x',), always=False),
            _module('consumer', required=('data.x',), provided=('data.y',), always=False),
        ]
        spec = self._spec({'workflow': {'modules': ['consumer'], 'dependency_policy': 'auto'}})
        result = compile_task_workflow(spec, contracts)
        self.assertEqual(result.execution_order, ('provider', 'consumer'))
        provider = next(item for item in result.provenance['selected_modules'] if item['module_id'] == 'provider')
        self.assertIn('data_dependency:consumer:data.x', provider['selection_reasons'])

    def test_workflow_compilation_reports_specific_contract_errors(self):
        strict = {'workflow': {'modules': ['consumer'], 'dependency_policy': 'strict'}}
        cases = (
            ('missing_input', strict, [_module('consumer', required=('data.missing',), always=False)]),
            ('incompatible_method', None, [_module(
                'casscf.only',
                compatibility=ModuleCompatibility(task_types=('molecular',), methods=('casscf',)),
            )]),
            ('module_conflict', None, [
                _module('choice.a', conflicts_with=('choice.b',)),
                _module('choice.b'),
            ]),
            ('module_dependency_cycle', None, [
                _module('cycle.a', required=('data.b',), provided=('data.a',)),
                _module('cycle.b', required=('data.a',), provided=('data.b',)),
            ]),
            ('invalid_module_stage', None, [ResolvedModuleContract(
                module_id='bad.hook', version='1.0', permitted_stages=('task.execute',),
                default_stage='task.diagnose', always_select=True,
                provider_id='provider.tests', runtime_id='tests.bad.hook',
            )]),
            ('duplicate_module_id', None, [_module('duplicate'), _module('duplicate')]),
        )
        for code, payload, contracts in cases:
            with self.subTest(code=code):
                with self.assertRaises(WorkflowCompilationError) as caught:
                    compile_task_workflow(self._spec(payload), contracts)
                self.assertIn(code, [item.code for item in caught.exception.issues])

    def test_casscf_compiles_block2_modules_with_requested_options(self):
        excited = {
            'nroots': 3, 'excited_state_mode': 'state_averaged',
            'state_average_weights': [0.5, 0.3, 0.2],
        }
        restart = {'restart_manifest': {'checkpoint_components': ['mps', 'optimized_orbitals']}}
        for module, options, config in (
            ('solver.block2.excited_states', {}, excited),
            ('solver.block2.mps_continuation', restart, {}),
        ):
            with self.subTest(module=module):
                spec = self._spec({
                    'task_type': 'molecular', 'method': {'name': 'casscf'},
                    'solver': {'name': 'block2_dmrg', 'options': options},
                    'active_space': {'enabled': True},
                    'workflow': {'modules': [module], 'module_config': {module: config}},
                })
                workflow = compile_task_workflow(spec, self.registry.modules_for(scope='task'))
                self.assertIn(module, workflow.execution_order)
                node = next(item for item in workflow.nodes if item['module_id'] == module)
                for key, value in config.items():
                    self.assertEqual(node['configuration'][key], value)

    def test_task_spec_round_trip_preserves_workflow_request(self):
        task_spec = task_spec_from_dict({
            'workflow': {
                'modules': ['molecular.active_space_audit'],
                'module_config': {'molecular.active_space_audit': {'candidate_limit': 3}},
                'dependency_policy': 'strict',
            },
        })
        payload = task_spec_to_dict(task_spec)
        self.assertEqual(payload['workflow']['modules'], ['molecular.active_space_audit'])
        self.assertEqual(payload['workflow']['dependency_policy'], 'strict')

    def test_backend_node_writes_configuration_and_provenance_artifacts(self):
        with tempfile.TemporaryDirectory() as work_dir:
            state = default_state('{}', work_dir=work_dir)
            state['task_spec'] = self._spec()
            compiled = module_compiler(state)
            self.assertTrue(compiled['workflow_configuration'])
            self.assertEqual(compiled['workflow_provenance']['status'], 'compiled')
            kinds = [item['kind'] for item in compiled['artifacts']]
            self.assertIn('workflow-configuration', kinds)
            self.assertIn('workflow-provenance', kinds)

    def test_application_service_can_compile_without_execution(self):
        service = CalculationApplicationService()
        result = service.compile_task_spec(self._spec())
        self.assertIn('execution_order', result)
        self.assertIn('core.execution', result['execution_order'])

    def test_study_workflow_request_is_propagated_to_every_case(self):
        spec = StudySpec.from_dict({
            'name': 'workflow-study',
            'objective': 'test module propagation',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'mp2',
            },
            'sweep': {'charge': [0, 1]},
            'workflow': {
                'modules': ['molecular.correlation_diagnostics'],
                'dependency_policy': 'auto',
            },
        })
        plan = build_study_plan(spec)
        self.assertEqual(len(plan.cases), 2)
        self.assertTrue(all(
            case.request['workflow']['modules'] == ['molecular.correlation_diagnostics']
            for case in plan.cases
        ))

        order = plan.workflow_configuration['execution_order']
        self.assertEqual(plan.workflow_configuration['schema'], 'pyscf-agent.study-workflow-configuration.v1')
        self.assertIn('study.static_execution', order)
        self.assertNotIn('study.initial_scan', order)
        self.assertEqual(plan.workflow_provenance['status'], 'compiled')

    def test_adaptive_study_workflow_compiles_routing_and_recovery(self):
        spec = {
            'name': 'adaptive-workflow',
            'objective': 'adaptive bond scan',
            'system_type': 'molecular',
            'study_mode': 'adaptive',
            'base_task': {'method': 'mp2'},
            'study_workflow': {'modules': ['study.path_continuity']},
        }
        configuration = compile_study_workflow(
            spec,
            self.registry.modules_for(scope='study'),
        )
        order = list(configuration.execution_order)
        for module_id in (
            'study.initial_scan',
            'study.correlation_routing',
            'study.method_refinement',
            'study.adaptive_execution',
            'study.recovery',
            'study.path_continuity',
        ):
            self.assertIn(module_id, order)
        self.assertLess(order.index('study.initial_scan'), order.index('study.correlation_routing'))
        self.assertLess(order.index('study.method_refinement'), order.index('study.adaptive_execution'))
        self.assertLess(order.index('study.adaptive_execution'), order.index('study.recovery'))

        nodes = configuration.to_dict()
        runtime_registry = get_study_module_runtime_registry()
        self.assertEqual(validate_runtime_configuration(nodes, runtime_registry), ())
        for node in nodes['nodes']:
            with self.subTest(runtime=node['runtime_id']):
                adapter = runtime_registry.resolve(node['runtime_id'])
                self.assertTrue(adapter.owner.endswith('StudyApplicationService'))
                self.assertTrue(hasattr(StudyApplicationService, adapter.operation))

    def test_study_application_service_compiles_without_execution(self):
        configuration = StudyApplicationService().compile_study_spec({
            'name': 'compile-only',
            'objective': 'compile a static study',
            'system_type': 'molecular',
        })
        self.assertIn('study.static_execution', configuration['execution_order'])
        self.assertTrue(configuration['workflow_id'].startswith('study-workflow-'))


if __name__ == '__main__':
    unittest.main()
