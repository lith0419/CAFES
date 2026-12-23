#!/usr/bin/env python

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from pyscf_agent import contracts
from pyscf_agent.backend import execution as backend_execution
from pyscf_agent.backend import parsing as backend_parsing
from pyscf_agent.backend import state as backend_state
from pyscf_agent.backend import workflow as backend_workflow


class DummyWorkflow:
    '''Minimal workflow stub used to verify LangGraph orchestration calls.'''

    def __init__(self):
        self.calls = []

    def invoke(self, state):
        self.calls.append(state)
        final_state = dict(state)
        final_state['execution_status'] = 'stubbed'
        final_state['task_report'] = {
            'channel': state.get('channel'),
            'messages': list(state.get('messages', [])),
        }
        return final_state


class BackendWorkflowTests(unittest.TestCase):
    def setUp(self):
        backend_workflow.get_workflow.cache_clear()

    def tearDown(self):
        backend_workflow.get_workflow.cache_clear()

    def test_run_workflow_invokes_supplied_workflow(self):
        workflow = DummyWorkflow()
        initial_state = backend_state.default_state(
            'atom: H 0 0 0', channel='test',
            work_dir='/tmp/pyscf-agent-work/builder-run', run_id='builder-run',
        )
        self.assertEqual(initial_state['work_dir'], os.path.abspath('/tmp/pyscf-agent-work'))
        self.assertEqual(initial_state['run_id'], 'builder-run')

        result = backend_workflow.run_workflow(initial_state, workflow=workflow)

        self.assertEqual(result['execution_status'], 'stubbed')
        self.assertEqual(len(workflow.calls), 1)
        self.assertEqual(workflow.calls[0]['channel'], 'test')

    def test_execute_request_uses_cached_langgraph_workflow_by_default(self):
        workflow = DummyWorkflow()
        with mock.patch.object(backend_workflow, 'build_workflow', return_value=workflow) as mock_build_workflow:
            first = backend_workflow.execute_request('basis: sto-3g', channel='cli')
            second = backend_workflow.execute_request('basis: 6-31g', channel='web')

        self.assertEqual(mock_build_workflow.call_count, 1)
        self.assertEqual(first['execution_status'], 'stubbed')
        self.assertEqual(second['execution_status'], 'stubbed')
        self.assertEqual(workflow.calls[0]['channel'], 'cli')
        self.assertEqual(workflow.calls[1]['channel'], 'web')

    def test_run_workflow_sequential_keeps_existing_pipeline_behavior(self):
        result = backend_workflow.run_workflow_sequential(backend_state.default_state('basis: sto-3g', channel='test'))

        self.assertEqual(result['execution_status'], 'blocked')
        self.assertIn('Missing molecular geometry', result['raw_stderr'])
        self.assertIn('task_report', result)

    def test_missing_geometry_blocks_execution_and_requests_clarification(self):
        report = backend_workflow.execute_request('{"method": "dft"}', channel='web')['task_report']

        self.assertEqual(report['execution_status'], 'blocked')
        self.assertTrue(report['analysis_summary'].startswith('Task was not executed:'))
        self.assertEqual(len(report['attempts']), 1)
        self.assertEqual(report['attempts'][0]['stage'], 'validation')
        self.assertIn('Missing molecular geometry', report['raw_stderr'])
        self.assertIn('Please provide the molecular structure', report['clarification_questions'][0])
        self.assertEqual(report['messages'][-1]['content'], report['analysis_summary'])

    def test_invalid_atom_type_explains_coordinate_format(self):
        report = backend_workflow.execute_request('{"atom": ["C", 0, 0, 0], "basis": "sto-3g"}', channel='web')['task_report']

        self.assertEqual(report['execution_status'], 'blocked')
        self.assertIn('atom coordinates must be specified as strings', report['validation_errors'][0])
        self.assertIn('not as Python list/tuple', report['validation_errors'][0])
        self.assertTrue(report['analysis_summary'].startswith('Task was not executed:'))

    def test_execute_request_accepts_standard_xyz_header(self):
        state = backend_state.default_state('hydrogen xyz header', channel='web')
        state['task_spec'] = {
            'atom': '2\nHydrogen\nH 0 0 0\nH 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'hf',
        }
        report = backend_workflow.run_workflow_sequential(state)['task_report']

        self.assertNotEqual(report['execution_status'], 'blocked')
        self.assertFalse(any('Element x y z' in message for message in report.get('validation_errors', [])))
        self.assertFalse(any('atom coordinates must be specified as strings' in message for message in report.get('validation_errors', [])))

    def test_molecular_default_outputs_include_homo_lumo_and_dipole(self):
        request = '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", "method": "hf"}'
        report = backend_workflow.execute_request(request, channel='test')['task_report']
        results = report['structured_results']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertEqual(report['task_spec']['analysis']['outputs'], ['energy', 'homo_lumo', 'dipole'])
        self.assertIsInstance(results['homo'], float)
        self.assertIsInstance(results['lumo'], float)
        self.assertIsInstance(results['gap'], float)
        self.assertIsInstance(results['dipole'], list)
        self.assertEqual(results['dipole_source'], 'scf_reference_1rdm')
        self.assertEqual(
            [entry['module_id'] for entry in report['module_execution_trace']],
            list(report['workflow_configuration']['execution_order']),
        )
        self.assertIn(
            'workflow-execution-trace',
            [artifact['kind'] for artifact in report['artifacts']],
        )

    def test_molecular_newton_scf_runtime_is_executed_and_reported(self):
        request = {
            'task_type': 'molecular',
            'system': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
            },
            'method': {'name': 'hf', 'restricted': False},
            'analysis': {'outputs': ['energy']},
            'runtime': {
                'max_cycle': 50,
                'scf_algorithm': 'newton',
            },
        }

        report = backend_workflow.execute_request(
            json.dumps(request),
            channel='test',
        )['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertEqual(report['task_spec']['runtime']['scf_algorithm'], 'newton')
        self.assertEqual(report['structured_results']['scf_algorithm'], 'newton')

    def test_newton_uhf_reference_remains_compatible_with_spin_adapted_casscf(self):
        task_spec = contracts.TaskSpec(
            system=contracts.SystemSpec(
                atom='H 0 0 0; H 0 0 0.74',
                basis='sto-3g',
            ),
            method=contracts.MethodSpec(name='casscf', restricted=True),
            analysis=contracts.AnalysisSpec(outputs=['energy']),
            runtime=contracts.RuntimeSpec(
                max_cycle=50,
                scf_algorithm='newton',
            ),
            solver=contracts.SolverSpec(name='fci'),
            active_space=contracts.ActiveSpaceSpec(
                enabled=True,
                selection_method='manual',
                ncas=2,
                nelecas=2,
                orbital_indices=[0, 1],
                approved=True,
            ),
        )

        results = backend_execution._run_pyscf_task(task_spec)

        self.assertTrue(results['reference_converged'])
        self.assertTrue(results['solver_converged'])
        self.assertTrue(results['converged'])
        self.assertEqual(results['scf_algorithm'], 'newton')
        self.assertEqual(results['initial_reference'], 'uhf')
        self.assertEqual(results['cas_reference'], 'rhf')

    def test_casscf_convergence_is_independent_of_initial_reference_status(self):
        casscf = contracts.TaskSpec(
            method=contracts.MethodSpec(name='casscf', restricted=True),
            solver=contracts.SolverSpec(name='block2_dmrg'),
        )
        casci = contracts.TaskSpec(
            method=contracts.MethodSpec(name='casci', restricted=True),
            solver=contracts.SolverSpec(name='block2_dmrg'),
        )

        self.assertTrue(backend_execution._molecular_task_converged(
            casscf,
            reference_converged=False,
            solver_converged=True,
        ))
        self.assertFalse(backend_execution._molecular_task_converged(
            casci,
            reference_converged=False,
            solver_converged=True,
        ))

    def test_active_space_probe_reference_scf_recovers_independently(self):
        task_spec = contracts.TaskSpec(
            method=contracts.MethodSpec(name='hf', restricted=False),
            runtime=contracts.RuntimeSpec(max_cycle=50),
        )
        state = backend_state.default_state('{}', channel='test')
        state.update({
            'calculation_role': 'active_space_probe',
            'task_spec': contracts.task_spec_to_dict(task_spec),
            'execution_status': 'unconverged',
            'retry_count': 0,
            'max_retries': 1,
            'structured_results': {
                'reference_converged': False,
            },
            'raw_stderr': 'The mean-field reference did not converge.',
            'errors': [{
                'stage': 'execution',
                'code': 'scf_unconverged',
                'message': 'The mean-field reference did not converge.',
            }],
        })

        recovered = backend_execution.repair_or_retry(state)

        self.assertEqual(recovered['execution_status'], 'pending')
        self.assertEqual(recovered['retry_count'], 1)
        self.assertEqual(recovered['task_spec']['runtime']['max_cycle'], 100)
        self.assertEqual(recovered['task_spec']['runtime']['scf_algorithm'], 'standard')

    def test_active_space_approval_carries_recovered_runtime(self):
        task_spec = contracts.TaskSpec(
            method=contracts.MethodSpec(name='hf', restricted=False),
            runtime=contracts.RuntimeSpec(
                max_cycle=100,
                conv_tol=1e-8,
                scf_algorithm='newton',
            ),
            active_space=contracts.ActiveSpaceSpec(
                enabled=True,
                target_method='casscf',
                target_solver='block2_dmrg',
            ),
        )
        state = backend_state.default_state('{}', channel='test')
        state.update({
            'calculation_role': 'active_space_probe',
            'retry_count': 1,
            'structured_results': {
                'reference_converged': False,
                'active_space': {
                    'ncas': 6,
                    'nelecas': 6,
                    'orbital_indices': [1, 2, 3, 4, 5, 6],
                    'target_method': 'casscf',
                    'target_solver': 'block2_dmrg',
                    'approved': False,
                    'audit': {
                        'selection_parameters': {},
                    },
                },
            },
        })

        approval = backend_execution._active_space_approval_contract(state, task_spec)

        self.assertIsNotNone(approval)
        self.assertEqual(approval['runtime_contract'], {
            'max_cycle': 100,
            'conv_tol': 1e-8,
            'verbose': 4,
            'scf_algorithm': 'newton',
        })
        self.assertEqual(approval['probe_reference_status'], {
            'reference_converged': False,
            'retry_count': 1,
        })

    def test_molecular_projected_1rdm_restart_is_saved_and_reused(self):
        for restricted, label in ((True, 'rks'), (False, 'uks')):
            task = contracts.TaskSpec(method=contracts.MethodSpec(name='dft', restricted=restricted))
            self.assertEqual(backend_execution.molecular_reference_label(task), label)
        with tempfile.TemporaryDirectory() as tmpdir:
            source_request = {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'restricted': False,
                'outputs': ['energy'],
            }
            source = backend_workflow.execute_request(
                json.dumps(source_request),
                channel='test',
                work_dir=tmpdir,
                run_id='one-particle-source',
            )['task_report']
            source_artifact = next(
                artifact for artifact in source['artifacts']
                if artifact.get('kind') == 'one_particle_state'
            )

            restart_request = {
                **source_request,
                'atom': 'H 0 0 0; H 0 0 0.80',
                'initial_state': {
                    'mode': 'projected_1rdm',
                    'source_case_id': 'case-0001',
                    'source_artifact': source_artifact,
                },
            }
            restarted = backend_workflow.execute_request(
                json.dumps(restart_request),
                channel='test',
                work_dir=tmpdir,
                run_id='one-particle-restart',
            )['task_report']

        self.assertEqual(source['execution_status'], 'succeeded')
        self.assertEqual(source['structured_results']['one_particle_state']['spin_mode'], 'unrestricted')
        self.assertEqual(restarted['execution_status'], 'succeeded')
        self.assertEqual(restarted['task_spec']['initial_state']['mode'], 'projected_1rdm')
        self.assertEqual(restarted['structured_results']['initial_state']['status'], 'applied')
        self.assertEqual(
            restarted['structured_results']['initial_state']['source_case_id'],
            'case-0001',
        )

    def test_molecular_post_hf_methods_support_closed_and_open_shells(self):
        for reference, system, methods in (
            ('rhf', {'atom': 'H 0 0 0; H 0 0 0.74'}, ('mp2', 'ccsd', 'ccsd_t', 'fci')),
            ('uhf', {'atom': 'H 0 0 0', 'spin': 1}, ('mp2', 'ccsd', 'fci')),
        ):
            for method_name in methods:
                with self.subTest(reference=reference, method=method_name):
                    task = {**system, 'basis': 'sto-3g', 'method': method_name, 'outputs': ['energy']}
                    if reference == 'rhf' and method_name == 'mp2':
                        task['xc'] = ''  # Empty form fields must not interfere with post-HF methods.
                    report = backend_workflow.execute_request(json.dumps(task), channel='test')['task_report']
                    self.assertFalse(any('xc' in message.lower() for message in report.get('validation_errors', [])))
                    results = report['structured_results']

                    self.assertEqual(report['execution_status'], 'succeeded')
                    self.assertEqual((results['method'], results['reference']), (method_name, reference))
                    self.assertIsInstance(results['energy'], float)
                    self.assertIsInstance(results['reference_energy'], float)
                    self.assertNotIn('correlation_energy', results)
                    self.assertNotIn('correlation_energy=', report['analysis_summary'])
                    if method_name == 'ccsd_t':
                        self.assertIsInstance(results['triples_correction'], float)

    def test_molecular_fci_supports_requested_low_energy_roots(self):
        request = json.dumps({
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'fci',
            'solver': {'name': 'fci', 'options': {'nroots': 2}},
            'outputs': ['energy', 'excited_states', 'dipole'],
        })

        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        results = report['structured_results']
        self.assertEqual(results['requested_root_count'], 2)
        self.assertEqual(results['dipole_source'], 'scf_reference_1rdm')
        self.assertIn('SCF reference', report['analysis_summary'])
        self.assertEqual(results['computed_root_count'], 2)
        self.assertEqual(len(results['state_energies']), 2)
        manifold = results['correlation_diagnostics']['low_energy_manifold']
        self.assertEqual(manifold['classification'], 'isolated_within_computed_sector')
        self.assertEqual(
            manifold['state_sector']['scope'],
            'fixed_particle_spin_projection_sector',
        )

    def test_unsupported_method_requests_are_blocked_with_the_reason(self):
        hydrogen, h2 = {'atom': 'H 0 0 0', 'spin': 1, 'restricted': False}, {'atom': 'H 0 0 0; H 0 0 0.74'}

        def space(**fields):
            return {'enabled': True, 'selection_method': 'manual', 'approved': True, **fields}

        def nevpt2(root):
            return {'sc_nevpt2': {'enabled': True, 'root': root, 'density_fit': True}}

        for request, reasons in (
            ({**h2, 'method': 'cisd'}, ['Unsupported method "cisd"']),
            ({**h2, 'method': 'CCSDT'}, ['Unsupported method "CCSDT"']),
            ({**h2, 'method': 'casci'}, ['active_space.ncas', 'active_space.nelecas']),
            ({**hydrogen, 'method': 'casci', 'post_cas': nevpt2(0),
              'active_space': space(ncas=1, nelecas=[1, 0], orbital_indices=[0])},
             ['unrestricted CAS is not supported']),
            ({**h2, 'method': 'casscf', 'post_cas': nevpt2(2),
              'active_space': space(ncas=2, nelecas=2, orbital_indices=[0, 1])}, ['supports root=0 only']),
            ({**h2, 'method': 'casscf', 'restricted': True,
              'active_space': space(ncas=1, nelecas=[1, 0], orbital_indices={'alpha': [0], 'beta': [0]})},
             ['restricted=false']),
        ):
            with self.subTest(reasons=reasons):
                report = backend_workflow.execute_request(
                    json.dumps({'basis': 'sto-3g', 'outputs': ['energy'], **request}), channel='test')['task_report']
                self.assertEqual(report['execution_status'], 'blocked')
                for reason in reasons:
                    self.assertTrue(any(reason in message for message in report['validation_errors']))

    def test_generated_script_delegates_to_shared_execution_path(self):
        task_spec = backend_parsing.task_spec_from_partial({
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'hf',
            'density_fitting': {'enabled': True, 'auxbasis': 'def2-svp-jkfit', 'apply_to': 'scf'},
        })
        script = backend_execution.generate_input_script(task_spec)

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, PYSCF_AGENT_RUNS_DIR=root), \
                mock.patch.object(backend_execution, '_run_pyscf_task', return_value={'energy': -1.0}) as run, \
                contextlib.redirect_stdout(output):
            exec(compile(script, '<exported-input>', 'exec'), {})
            result = json.loads(output.getvalue())
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0].density_fitting, task_spec.density_fitting)
            self.assertEqual(run.call_args.kwargs['execution_directory'], backend_execution.get_run_dir(result))

    def test_density_fitting_validates_auxiliary_basis_and_reports_scf_use(self):
        for auxiliary, reason in (
            (None, None),
            ('cc-pvdz-jkfit', 'not recommended for basis sto-3g'),
            ('cc-pvdz-ri', 'Unsupported density fitting auxbasis'),
        ):
            with self.subTest(auxiliary=auxiliary):
                request = json.dumps({
                    'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf',
                    'density_fitting': {'enabled': True, 'auxbasis': auxiliary, 'apply_to': 'scf'},
                    'outputs': ['energy'],
                })
                report = backend_workflow.execute_request(request, channel='test')['task_report']
                if reason:
                    self.assertEqual(report['execution_status'], 'blocked')
                    self.assertTrue(any(reason in item for item in report['validation_errors']))
                else:
                    self.assertEqual(report['execution_status'], 'succeeded')
                    fitting = report['structured_results']['density_fitting']
                    self.assertTrue(fitting['enabled'])
                    self.assertEqual(fitting['apply_to'], 'scf')
                    self.assertIn('density_fitting=SCF', report['analysis_summary'])

    def test_request_text_resolves_molecular_jobs_and_methods(self):
        for text, expected in (
            ('calculate H2 HF/STO-3G with density fitting', {'density_fitting': True}),
            ('Run QH9 molecular dynamics on this molecule', {'job': 'molecular_dynamics', 'outputs': ['trajectory']}),
            ('calculate H2 with RHF/STO-3G', {'method': 'hf', 'restricted': True}),
            ('calculate H2 with UHF/STO-3G', {'method': 'hf', 'restricted': False}),
            ('calculate H2 with CCSD(T) sto-3g', {'method': 'ccsd_t'}),
            ('calculate H2 with CCSD-T sto-3g', {'method': 'ccsd_t'}),
            ('calculate H2 with ccsd_t sto-3g', {'method': 'ccsd_t'}),
            ('calculate H2 with CCSDT sto-3g', {'method': 'CCSDT'}),
            ('switch from CCSDT to CCSD(T)', {'method': 'ccsd_t'}),
            ('Use CCSDT. Actually use CCSD(T).', {'method': 'ccsd_t'}),
            ('Use CCSD(T)/STO-3G. Actually switch to MP2.', {'method': 'mp2', 'basis': 'sto-3g'}),
            ('Use B3LYP, then switch to PBE.', {'method': 'dft', 'xc': 'pbe'}),
            (json.dumps({'method': 'hf', 'restricted': True, 'request': 'Use UHF. Actually switch to MP2.'}),
             {'method': 'hf', 'restricted': True}),
            ('calculate H2 with CCSD triples', {'method': 'CCSD triples'}),
        ):
            with self.subTest(text=text):
                parsed = backend_parsing.parse_user_request(text)
                for key, value in expected.items():
                    self.assertEqual(parsed[key], value)
        generic = backend_parsing.parse_user_request('calculate H2 with a coupled-cluster method')
        self.assertNotEqual(generic.get('method'), 'ccsd')

    def test_common_basis_names_are_parsed_from_request_text(self):
        for basis in ('6-311++g**', 'cc-pVDZ', 'cc-pVTZ', 'aug-cc-pVTZ', 'def2-TZVP', 'ANO-RCC', 'LANL2DZ'):
            with self.subTest(basis=basis):
                parsed = backend_parsing.parse_user_request('calculate H2 with ' + basis)
                self.assertEqual(parsed.get('basis'), basis.lower())
                self.assertNotEqual(parsed.get('method'), 'ccsd')

    def test_orbital_processing_is_independent_of_cas_methods(self):
        for method, natural in (('none', True), ('boys', False)):
            with self.subTest(localization=method):
                request = json.dumps({
                    'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf',
                    'outputs': ['energy'], 'orbital_processing': {
                        'enabled': True, 'localization_method': method, 'use_natural_orbitals': natural,
                    },
                })
                report = backend_workflow.execute_request(request, channel='test')['task_report']
                self.assertEqual(report['execution_status'], 'succeeded')
                self.assertEqual(report['structured_results']['method'], 'hf')
                orbital = report['structured_results']['orbital_processing']
                if natural:
                    self.assertIn('orbital_table', orbital)
                else:
                    self.assertEqual(orbital['localization_method'], 'boys')
                    self.assertEqual(orbital['localization_status'], 'completed')
                    self.assertIn('localized_orbital_shape', orbital)
                    self.assertIn('orbital_localization=boys(completed)', report['analysis_summary'])
                    self.assertTrue(any(item.get('kind') == 'orbital_processing' for item in report['artifacts']))

    def test_active_space_audit_is_written_as_generated_artifact(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "hf", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 2, "nelecas": 2, "orbital_indices": [0, 1], "approved": false}}'
        )
        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertNotIn('solver', report['task_spec'])
        active_space = report['structured_results']['active_space']
        self.assertIn('audit_summary', active_space)
        self.assertIn('audit', active_space)
        self.assertEqual(active_space['audit']['manual_approval']['status'], 'requires_user_review')
        self.assertEqual(active_space['audit']['selected_candidate_method'], 'manual')
        candidate_methods = [item['method'] for item in active_space['audit']['candidate_active_spaces']]
        self.assertEqual(set(candidate_methods), {
            'manual',
            'uno',
            'chemical_valence',
            'evidence_expanded',
            'frontier_fallback',
            'avas',
            'merged',
        })
        reviewable_sizes = [
            item['ncas']
            for item in active_space['audit']['candidate_active_spaces']
            if item.get('status') in ('available', 'mapping_ambiguous')
        ]
        self.assertEqual(reviewable_sizes, sorted(reviewable_sizes))
        diagnostics = report['structured_results']['correlation_diagnostics']
        self.assertIn('molecular_correlation_risk', diagnostics)
        self.assertIn('physics_score', diagnostics['molecular_correlation_risk'])
        self.assertIn('solver_stress_score', diagnostics['molecular_correlation_risk'])
        self.assertIn('scf_stability', report['structured_results'])
        artifact_kinds = {item.get('kind') for item in report['artifacts']}
        self.assertIn('active_space_audit', artifact_kinds)
        self.assertIn('active_space_audit_table', artifact_kinds)
        self.assertIn('correlation_diagnostics', artifact_kinds)
        self.assertIn('scf_stability', artifact_kinds)
        self.assertIn('active_space_audit=requires_user_review', report['analysis_summary'])
        self.assertIn('molecular_correlation_risk=', report['analysis_summary'])
        self.assertNotIn('physics=', report['analysis_summary'])
        self.assertNotIn('solver_stress=', report['analysis_summary'])
        completed_modules = {
            item.get('module_id')
            for item in report['module_runtime_observations']
            if item.get('status') == 'completed'
        }
        self.assertIn('molecular.correlation_diagnostics', completed_modules)
        self.assertIn('molecular.active_space_audit', completed_modules)
        self.assertNotIn('module_context_ref', report)
        self.assertNotIn('_module_results', report)

    def test_active_space_audit_preserves_composite_method_target(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "mp2", "restricted": false, "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "occupation_window", '
            '"ncas": null, "nelecas": null, "orbital_indices": [], '
            '"target_method": "casscf", "target_solver": "block2_dmrg", "approved": false}}'
        )

        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        active_space = report['structured_results']['active_space']
        self.assertEqual(active_space['target_method'], 'casscf')
        self.assertEqual(active_space['target_solver'], 'block2_dmrg')
        recommendation = active_space['audit']['method_recommendation']
        self.assertEqual(recommendation['recommended_next_step'], 'casscf')
        self.assertEqual(recommendation['target_solver'], 'block2_dmrg')
        approval = report['approval']
        self.assertEqual(approval['type'], 'active_space')
        self.assertEqual(approval['source'], 'active_space_audit')
        self.assertEqual(approval['status'], 'requires_user_review')
        self.assertEqual(approval['target_method'], 'casscf')
        self.assertEqual(approval['target_solver'], 'block2_dmrg')
        self.assertEqual(
            approval['active_space_contract']['target_solver_options']['preset'],
            'screening',
        )

    def test_explicit_dmrg_cas_probe_falls_back_to_reviewable_frontier_space(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "mp2", "restricted": false, "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "occupation_window", '
            '"ncas": null, "nelecas": null, "orbital_indices": [], '
            '"target_method": "casscf", "target_solver": "block2_dmrg", "approved": false}}'
        )

        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        active_space = report['structured_results']['active_space']
        self.assertEqual(active_space['ncas'], 2)
        self.assertEqual(active_space['nelecas'], 2)
        self.assertEqual(active_space['orbital_indices'], [0, 1])
        self.assertEqual(active_space['audit']['selected_candidate_method'], 'chemical_valence')
        self.assertIn('chemical-valence candidate', active_space['rationale'])
        self.assertIsNotNone(active_space['initial_mo_coeff'])
        candidates = {item['method']: item for item in active_space['audit']['candidate_active_spaces']}
        self.assertEqual(candidates['chemical_valence']['targets'], ['H 1s'])
        self.assertEqual(report['approval']['active_space_contract']['ncas'], 2)
        self.assertEqual(report['approval']['active_space_contract']['nelecas'], 2)

    def test_active_space_module_candidate_limit_is_applied(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "hf", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 2, "nelecas": 2, "orbital_indices": [0, 1], "approved": false}, '
            '"workflow": {"module_config": {"molecular.active_space_audit": '
            '{"candidate_limit": 2, "require_approval": true}}}}'
        )
        report = backend_workflow.execute_request(request, channel='test')['task_report']

        audit = report['structured_results']['active_space']['audit']
        self.assertEqual(len(audit['candidate_active_spaces']), 2)
        self.assertEqual(audit['module_policy']['candidate_limit'], 2)
        self.assertTrue(audit['module_policy']['require_approval'])
        self.assertIn(
            audit['selected_candidate_method'],
            [item['method'] for item in audit['candidate_active_spaces']],
        )

    def test_unapproved_cas_contract_is_preserved_for_web_approval(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "casscf", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 2, "nelecas": 2, "orbital_indices": [0, 1], "approved": false}}'
        )

        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'blocked')
        self.assertEqual(report['task_spec']['method']['name'], 'casscf')
        self.assertEqual(report['task_spec']['active_space']['ncas'], 2)
        self.assertEqual(report['task_spec']['active_space']['nelecas'], 2)
        self.assertFalse(report['task_spec']['active_space']['approved'])
        self.assertIn('active_space_not_approved', {
            item.get('code') for item in report['errors']
        })
        self.assertEqual(report['approval']['type'], 'active_space')
        self.assertEqual(report['approval']['source'], 'blocked_active_space_contract')
        self.assertEqual(report['approval']['active_space_contract']['ncas'], 2)
        self.assertEqual(report['approval']['active_space_contract']['nelecas'], 2)

    def test_casci_supports_minimal_closed_shell_active_space(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "casci", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 2, "nelecas": 2, "orbital_indices": [0, 1], "approved": true}}'
        )
        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertEqual(report['structured_results']['method'], 'casci')
        self.assertEqual(report['structured_results']['solver'], 'fci')
        self.assertIn('Solver=FCI', report['analysis_summary'])
        self.assertIn('cas_result', report['structured_results'])
        self.assertEqual(report['structured_results']['cas_result']['ncas'], 2)
        self.assertIsInstance(report['structured_results']['energy'], float)

    def test_open_shell_cas_defaults_to_rohf_spin_adapted_reference(self):
        request = (
            '{"atom": "H 0 0 0", "basis": "sto-3g", "spin": 1, '
            '"method": "casci", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 1, "nelecas": [1, 0], "orbital_indices": [0], "approved": true}}'
        )
        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertEqual(report['applied_defaults'][0]['field'], 'method.restricted')
        self.assertTrue(report['applied_defaults'][0]['value'])
        self.assertEqual(report['applied_defaults'][0]['reason'], 'spin_adapted_cas_default')
        self.assertEqual(report['structured_results']['reference'], 'uhf')
        self.assertEqual(report['structured_results']['initial_reference'], 'uhf')
        self.assertEqual(report['structured_results']['cas_reference'], 'rohf')
        cas_result = report['structured_results']['cas_result']
        self.assertEqual(cas_result['reference'], 'rohf')
        self.assertEqual(cas_result['initial_reference'], 'uhf')
        self.assertEqual(cas_result['cas_reference'], 'rohf')
        self.assertTrue(cas_result['spin_adapted'])

    def test_casscf_supports_sc_nevpt2_post_cas_correction(self):
        request = (
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g", '
            '"method": "casscf", "outputs": ["energy"], '
            '"active_space": {"enabled": true, "selection_method": "manual", '
            '"ncas": 2, "nelecas": 2, "orbital_indices": [0, 1], "approved": true}, '
            '"post_cas": {"sc_nevpt2": {"enabled": true, "root": 0, "density_fit": true}}}'
        )
        report = backend_workflow.execute_request(request, channel='test')['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        structured_results = report['structured_results']
        sc_nevpt2 = structured_results['post_cas_results']['sc_nevpt2']
        self.assertEqual(sc_nevpt2['method'], 'sc_nevpt2')
        self.assertIn('correction_energy', sc_nevpt2)
        self.assertIn('total_energy', sc_nevpt2)
        self.assertEqual(structured_results['energy_kind'], 'cas_energy')
        self.assertEqual(structured_results['reference'], 'uhf')
        self.assertEqual(structured_results['initial_reference'], 'uhf')
        self.assertEqual(structured_results['cas_reference'], 'rhf')
        self.assertTrue(structured_results['cas_spin_adapted'])
        self.assertEqual(structured_results['cas_result']['initial_reference'], 'uhf')
        self.assertEqual(structured_results['cas_result']['cas_reference'], 'rhf')
        self.assertEqual(structured_results['final_method'], 'casscf+sc_nevpt2')
        self.assertEqual(structured_results['final_energy'], sc_nevpt2['total_energy'])
        self.assertNotIn('sc_nevpt2', structured_results)
        self.assertNotIn('sc_nevpt2', structured_results['cas_result'])
        artifact_kinds = {artifact['kind'] for artifact in report['artifacts']}
        self.assertIn('sc_nevpt2', artifact_kinds)
        self.assertIn('SC-NEVPT2 correction=', report['analysis_summary'])

    def test_unrestricted_cas_supports_shared_and_spin_resolved_active_orbitals(self):
        resolved = {'alpha': [0], 'beta': [0]}
        for method_name, requested, indices, policy in (
            ('casci', [0], [0], 'shared_alpha_beta'), ('casscf', [0], [0], 'shared_alpha_beta'),
            ('casci', resolved, resolved, 'spin_resolved_alpha_beta'),
            ('casscf', resolved, resolved, 'spin_resolved_alpha_beta'),
            ('casci', 'alpha:0; beta:0', resolved, 'spin_resolved_alpha_beta'),
        ):
            with self.subTest(method=method_name, requested=requested):
                report = backend_workflow.execute_request(json.dumps({
                    'atom': 'H 0 0 0', 'basis': 'sto-3g', 'spin': 1, 'restricted': False,
                    'method': method_name, 'outputs': ['energy'],
                    'active_space': {'enabled': True, 'selection_method': 'manual', 'ncas': 1,
                                     'nelecas': [1, 0], 'orbital_indices': requested, 'approved': True},
                }), channel='test')['task_report']
                results = report['structured_results']

                self.assertEqual(report['execution_status'], 'succeeded')
                self.assertEqual((results['method'], results['reference']), (method_name, 'uhf'))
                self.assertIsInstance(results['energy'], float)
                self.assertEqual(results['active_space']['orbital_indices'], indices)
                cas_result = results['cas_result']
                self.assertEqual(cas_result['reference'], 'uhf')
                self.assertEqual((cas_result['ncas'], cas_result['nelecas']), (1, [1, 0]))
                self.assertEqual(cas_result['active_orbital_indices'], indices)
                self.assertEqual(cas_result['active_orbital_index_spin_policy'], policy)

    def test_append_message_ignores_blank_content(self):
        state = {'messages': []}

        backend_state.append_message(state, role='assistant', kind='summary', content='   ')

        self.assertEqual(state['messages'], [])


if __name__ == '__main__':
    unittest.main()
