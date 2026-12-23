from __future__ import annotations

import copy
import tempfile
import unittest
from unittest import mock

from pyscf_agent.backend.artifacts import compact_structured_results
from pyscf_agent.backend.execution import (
    PERIODIC_NUMERICAL_MODULES,
    TERMINAL_DEFERRED_NUMERICAL_MODULES,
    _correlated_subspace_approval_contract,
    generate_input_script,
    result_analyst,
    runner,
)
from pyscf_agent.backend.state import default_state
from pyscf_agent.backend.runtime_context import discard_runtime_context, get_runtime_context
from pyscf_agent.backend.periodic.solver import validate_periodic_task
from pyscf_agent.backend.parsing import task_spec_from_partial
from pyscf_agent.backend.validation import _validate_embedding_spec
from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.registry import default_registry
from pyscf_agent.registry.platform import result_analysis_output_contracts
from pyscf_agent.workflow_modules.compiler import compile_task_workflow
from pyscf_agent.workflow_modules.runtime import validate_runtime_configuration


HE_POSCAR = '''Helium primitive cell
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
He
1
Direct
0.0 0.0 0.0
'''


def periodic_dmet_request():
    return {
        'task_type': 'periodic',
        'method': {'name': 'hf', 'restricted': True},
        'analysis': {'outputs': ['energy']},
        'periodic': {
            'structure_text': HE_POSCAR,
            'basis': 'gth-szv',
            'pseudo': 'gth-pade',
            'density_fitting_method': 'gdf',
            'exxdiv': 'none',
            'kmesh': [1, 1, 1],
        },
        'solver': {'name': 'dmet', 'options': {'impurity_solver': 'fci'}},
        'embedding': {
            'enabled': True,
            'provider': 'libdmet2',
            'localization_method': 'iao_pao',
        },
    }


class LibDMET2RoutingTests(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()

    def compile(self, request):
        return compile_task_workflow(
            task_spec_to_dict(task_spec_from_dict(request)),
            self.registry.modules_for(scope='task'),
        )

    def test_registry_distinguishes_model_and_periodic_dmet(self):
        self.assertEqual(self.registry.registry_issues(), ())
        legacy = self.registry.capability('dmet', namespace='model_hamiltonian.solver')
        periodic = self.registry.capability('dmet', namespace='periodic.solver')
        self.assertEqual(legacy.required_provider_ids, ())
        self.assertEqual(legacy.metadata['default_provider'], 'libdmet')
        self.assertEqual(periodic.required_provider_ids, ('provider.libdmet2',))
        self.assertEqual(periodic.metadata['solver_options']['impurity_solver']['enum'], ['fci', 'ccsd'])
        artifacts = next(item for item in self.registry.artifact_contracts() if item.id == 'periodic_dmet')
        self.assertEqual(artifacts.payload_schemas['periodic_dmet_result'], 'pyscf-agent.periodic-dmet-result.v1')
        self.assertIn('periodic_dmet_checkpoint', artifacts.artifact_kinds)

    def test_periodic_dmet_roundtrip_retains_solver_and_embedding(self):
        request = periodic_dmet_request()
        request['solver']['options']['max_iterations'] = 7
        task = task_spec_from_partial(request)
        serialized = task_spec_to_dict(task)
        self.assertEqual(serialized['solver'], request['solver'])
        self.assertEqual(serialized['embedding']['provider'], 'libdmet2')
        restored = task_spec_from_dict(serialized)
        self.assertEqual(restored.solver.name, 'dmet')
        self.assertEqual(restored.solver.options['max_iterations'], 7)
        del request['periodic']['density_fitting_method']
        defaults = []
        inferred = task_spec_from_partial(request, applied_defaults=defaults)
        self.assertEqual(inferred.periodic.density_fitting_method, 'gdf')
        self.assertEqual(defaults, [{
            'field': 'periodic.density_fitting_method', 'value': 'gdf', 'reason': 'required_by_periodic_dmet',
        }])
        self.assertEqual(validate_periodic_task(inferred), [])

    def test_periodic_dmet_routes_only_to_new_provider_in_dependency_order(self):
        compiled = self.compile(periodic_dmet_request())
        order = compiled.execution_order
        modules = (
            'embedding.libdmet2.prepare', 'core.input_generation', 'core.execution',
            'embedding.libdmet2.prepare_subspace', 'embedding.libdmet2.dmet',
        )
        positions = [order.index(module) for module in modules]
        self.assertEqual(positions, sorted(positions))
        self.assertFalse(any(module.startswith('embedding.libdmet.') for module in order))
        self.assertFalse(any(module.startswith('embedding.fcdmft.') for module in order))

        from pyscf_agent.backend.module_runtime import get_default_runtime_registry

        self.assertEqual(validate_runtime_configuration(compiled.to_dict(), get_default_runtime_registry()), ())
        for module in ('embedding.libdmet2.prepare_subspace', 'embedding.libdmet2.dmet'):
            self.assertIn(module, PERIODIC_NUMERICAL_MODULES)
            self.assertIn(module, TERMINAL_DEFERRED_NUMERICAL_MODULES)

    def test_legacy_model_dmet_keeps_its_provider_and_reference_density(self):
        compiled = self.compile({'task_type': 'model_hamiltonian', 'solver': {'name': 'dmet'}})
        self.assertIn('embedding.libdmet.dmet', compiled.execution_order)
        self.assertIn('embedding.libdmet.reference_density.pm', compiled.execution_order)
        self.assertFalse(any(module.startswith('embedding.libdmet2.') for module in compiled.execution_order))

    def test_plain_periodic_hf_does_not_activate_embedding(self):
        request = periodic_dmet_request()
        request.pop('embedding')
        request.pop('solver')
        compiled = self.compile(request)
        self.assertFalse(any(module.startswith('embedding.') for module in compiled.execution_order))

    def test_validated_periodic_dmet_request_exports_complete_workflow(self):
        task = task_spec_from_dict(periodic_dmet_request())
        self.assertEqual(validate_periodic_task(task), [])
        self.assertEqual(_validate_embedding_spec(task), [])
        self.assertEqual(task.solver.options['max_iterations'], 50)
        script = generate_input_script(task)
        self.assertIn('run_workflow_sequential', script)
        self.assertIn('libdmet2', script)
        self.assertNotIn('run_hubbard_dmet', script)

    def test_periodic_validation_rejects_wrong_provider_and_unsupported_reference(self):
        invalid = (
            ('embedding', 'provider', 'libdmet'),
            ('method', 'name', 'dft'),
            ('method', 'restricted', False),
            ('periodic', 'density_fitting_method', 'fft'),
            ('periodic', 'exxdiv', 'ewald'),
            ('periodic', 'kpoint_shift', [0.5, 0, 0]),
            ('periodic', 'smearing_method', 'fermi'),
        )
        for section, field, value in invalid:
            with self.subTest(section=section, field=field, value=value):
                request = periodic_dmet_request()
                request[section][field] = value
                self.assertTrue(validate_periodic_task(task_spec_from_dict(request)))

    def test_libdmet2_provider_requires_periodic_dmet(self):
        request = periodic_dmet_request()
        request['solver']['name'] = 'fci'
        errors = validate_periodic_task(task_spec_from_dict(request))
        self.assertTrue(any('libdmet2 requires solver=dmet' in error for error in errors))
        request['task_type'] = 'molecular'
        errors = _validate_embedding_spec(task_spec_from_dict(request))
        self.assertIn('libdmet2_requires_embedding_task', [error['code'] for error in errors])

    def test_subspace_review_preserves_libdmet2_target(self):
        task = task_spec_from_dict(periodic_dmet_request())
        patch = {
            'embedding': {**copy.deepcopy(vars(task.embedding)), 'correlated_orbital_indices': [0]},
            'solver': copy.deepcopy(vars(task.solver)),
        }
        state = {'structured_results': {'embedding_preparation': {
            'status': 'review_required',
            'provider': 'libdmet2',
            'audit': {'approval': {'approved': False}},
            'task_spec_patch': patch,
        }}}
        approval = _correlated_subspace_approval_contract(state, task)
        self.assertEqual(approval['target_solver'], 'dmet')
        self.assertEqual(approval['target_method'], 'hf')
        self.assertEqual(approval['correlated_subspace_review']['provider'], 'libdmet2')
        task.embedding.approved = True
        self.assertIsNone(_correlated_subspace_approval_contract(state, task))

    def test_compact_results_preserve_correlated_result(self):
        result = {'periodic_dmet': {'provider': 'libdmet2', 'converged': True, 'energy': -1.2}}
        self.assertIn('periodic_dmet', result_analysis_output_contracts(system_type='periodic'))
        self.assertEqual(compact_structured_results(result), result)

    def test_summary_identifies_correlated_energy_and_reference(self):
        state = result_analyst({
            'execution_status': 'succeeded',
            'structured_results': {
                'task_type': 'periodic', 'method': 'hf', 'solver': 'dmet',
                'energy': -1.2, 'reference_energy': -1.1,
                'periodic_dmet': {'converged': True, 'impurity_solver': 'ccsd'},
            },
        })
        self.assertIn('Periodic DMET completed.', state['analysis_summary'])
        self.assertIn('DMET_energy=-1.2', state['analysis_summary'])
        self.assertIn('HF_reference_energy=-1.1', state['analysis_summary'])

    def test_periodic_reference_failure_does_not_call_legacy_model_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            state = default_state('', work_dir=directory)
            state['task_spec'] = task_spec_to_dict(task_spec_from_dict(periodic_dmet_request()))
            with (
                mock.patch('pyscf_agent.backend.execution._run_pyscf_task', side_effect=ValueError('reference failed')),
                mock.patch('pyscf_agent.providers.libdmet.recovery.dmet_scf_recovery') as legacy_recovery,
            ):
                result = runner(state)
            self.assertEqual(result['execution_status'], 'failed')
            self.assertIn('reference failed', result['errors'][-1]['message'])
            legacy_recovery.assert_not_called()

    def test_converged_reference_retains_context_and_waits_for_dmet(self):
        marker = object()
        with tempfile.TemporaryDirectory() as directory:
            request = periodic_dmet_request()
            state = default_state('', work_dir=directory)
            state['task_spec'] = task_spec_to_dict(task_spec_from_dict(request))
            state['workflow_configuration'] = self.compile(request).to_dict()
            reference = {
                'task_type': 'periodic', 'converged': True, 'energy': -1.1,
                '_transient_module_context': {'mean_field': marker},
            }
            with (
                mock.patch('pyscf_agent.backend.execution._run_pyscf_task', return_value=reference) as run,
                mock.patch('pyscf_agent.backend.execution.write_result_artifacts', side_effect=lambda state, task, result: result),
            ):
                result = runner(state)
            try:
                self.assertEqual(result['execution_status'], 'running')
                self.assertIn('embedding.libdmet2.dmet', run.call_args.kwargs['deferred_modules'])
                self.assertIs(get_runtime_context(result['module_context_ref'])['mean_field'], marker)
                self.assertEqual(result['_module_results']['energy'], -1.1)
            finally:
                discard_runtime_context(result.get('module_context_ref'))


if __name__ == '__main__':
    unittest.main()
