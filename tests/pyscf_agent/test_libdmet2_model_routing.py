"""Provider dispatch tests; no native DMET calculation or campaign is launched."""

import contextlib
import copy
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pyscf_agent.backend.execution import _run_pyscf_task, generate_input_script, runner
from pyscf_agent.backend.model_hamiltonian.solver import run_model_hamiltonian_solver
from pyscf_agent.backend.state import default_state
from pyscf_agent.backend.artifacts import get_run_dir
from pyscf_agent.backend.result_artifacts import register_model_dmet_provider_files
from pyscf_agent.backend.validation import _validate_embedding_spec, _validate_model_solver_spec
from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.registry import default_registry
from pyscf_agent.workflow_modules.compiler import compile_task_workflow
from pyscf_agent.workflow_modules.runtime import validate_runtime_configuration
from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec


def model_request(provider='libdmet2'):
    spec = _periodic_honeycomb_spec(4, 4)
    for bond in spec['bonds']:
        bond['V'] = bond['effective_V'] = 0.2
    return {
        'task_type': 'model_hamiltonian',
        'model_hamiltonian': {'spec': spec},
        'solver': {'name': 'dmet', 'options': {
            'reference': 'unrestricted', 'reference_density_guess': 'af',
            'execution_mode': 'translational',
            'impurity_shape': [1, 2], 'impurity_solver': 'fci',
            'interacting_bath': False,
            'impurity_solver_options': {'smearing': True, 'beta': 1000},
        }},
        'embedding': {'provider': provider},
        'analysis': {'outputs': ['energy']},
    }


class LibDMET2ModelRoutingTests(unittest.TestCase):
    def compile(self, request):
        return compile_task_workflow(task_spec_to_dict(task_spec_from_dict(request)),
                                     default_registry().modules_for(scope='task'))

    def test_explicit_selector_requires_no_embedding_preparation_or_legacy_module(self):
        task = task_spec_from_dict(model_request())
        self.assertFalse(task.embedding.enabled)
        self.assertEqual(_validate_embedding_spec(task), [])
        self.assertEqual(_validate_model_solver_spec(task, task.model_hamiltonian.spec), [])
        compiled = self.compile(model_request())
        self.assertIn('embedding.libdmet2.model_dmet', compiled.execution_order)
        self.assertFalse(any(module.startswith('embedding.libdmet.') for module in compiled.execution_order))
        self.assertNotIn('embedding.libdmet2.prepare_subspace', compiled.execution_order)
        node = next(node for node in compiled.nodes if node['module_id'] == 'embedding.libdmet2.model_dmet')
        self.assertEqual(node['runtime_id'], 'pyscf_agent.providers.libdmet2.model.prepare_model_dmet_provider')
        self.assertLess(compiled.execution_order.index('embedding.libdmet2.model_dmet'),
                        compiled.execution_order.index('core.input_generation'))

    def test_default_provider_keeps_legacy_seed_and_solver(self):
        request = model_request()
        request.pop('embedding')
        compiled = self.compile(request)
        self.assertIn('embedding.libdmet.reference_density.af', compiled.execution_order)
        self.assertIn('embedding.libdmet.dmet', compiled.execution_order)
        self.assertNotIn('embedding.libdmet2.model_dmet', compiled.execution_order)

    def test_model_module_is_bound_and_registry_has_one_capability_owner(self):
        from pyscf_agent.backend.module_runtime import get_default_runtime_registry

        registry = default_registry()
        self.assertEqual(registry.registry_issues(), ())
        self.assertEqual(validate_runtime_configuration(self.compile(model_request()).to_dict(),
                                                        get_default_runtime_registry()), ())
        capability = registry.capability('dmet', namespace='model_hamiltonian.solver')
        self.assertEqual(capability.required_provider_ids, ())
        self.assertEqual(capability.metadata['provider_selector'], 'embedding.provider')
        self.assertEqual(registry.module_for_capability('embedding.method.model_dmet_libdmet2').provider_id,
                         'provider.libdmet2')

    def test_new_prepare_uses_only_new_availability(self):
        from pyscf_agent.providers.libdmet2.model import prepare_model_dmet_provider

        state = {'task_spec': task_spec_to_dict(task_spec_from_dict(model_request()))}
        with mock.patch('pyscf_agent.providers.libdmet2.model.libdmet2_availability',
                        return_value={'available': True, 'model_dmet_available': True}), \
             mock.patch('pyscf_agent.providers.libdmet.module.libdmet_availability',
                        side_effect=AssertionError('legacy runtime must not be probed')):
            prepared = prepare_model_dmet_provider(state, SimpleNamespace(configuration={}))
        self.assertEqual(prepared['solver_provider']['provider'], 'libdmet2')
        self.assertEqual(prepared['solver_provider']['configuration']['reference_density_guess'], 'af')

    def test_periodic_api_alone_is_insufficient_for_model_prepare(self):
        from pyscf_agent.providers.libdmet2.model import prepare_model_dmet_provider

        state = {'task_spec': task_spec_to_dict(task_spec_from_dict(model_request()))}
        with mock.patch('pyscf_agent.providers.libdmet2.model.libdmet2_availability', return_value={
            'available': True, 'model_dmet_available': False, 'missing_model_files': ['dmet/udmet.py'],
        }), self.assertRaisesRegex(RuntimeError, 'RDMET/UDMET model API'):
            prepare_model_dmet_provider(state, SimpleNamespace(configuration={}))

    def test_validation_does_not_fall_back_for_unknown_provider(self):
        task = task_spec_from_dict(model_request('typo'))
        errors = _validate_model_solver_spec(task, task.model_hamiltonian.spec)
        self.assertEqual(errors[0]['code'], 'unsupported_model_dmet_provider')

    def test_non_dmet_model_rejects_new_provider(self):
        request = model_request()
        request['solver'] = {'name': 'fci'}
        task = task_spec_from_dict(request)
        errors = _validate_model_solver_spec(task, task.model_hamiltonian.spec)
        self.assertEqual(errors[0]['code'], 'unsupported_libdmet2_model_solver')

    def test_new_validation_enforces_common_model_constraints(self):
        for options in ({'impurity_solver': 'unsupported'}, {'reference': 'invalid'},
                        {'interacting_bath': True}, {'impurity_shape': [3, 2]}):
            with self.subTest(options=options):
                request = model_request()
                request['solver']['options'].update(options)
                task = task_spec_from_dict(request)
                errors = _validate_model_solver_spec(task, task.model_hamiltonian.spec)
                self.assertTrue(errors)
                self.assertEqual(errors[0]['details']['provider'], 'libdmet2')

    def test_direct_execution_dispatch_and_reference_provenance(self):
        for provider in ('libdmet', 'libdmet2'):
            with self.subTest(provider=provider):
                request = model_request(provider)
                payload = {'converged': True, 'energy': -16.0, 'energy_per_site': -0.5,
                           'configuration': {'reference': 'unrestricted'}, 'provider': provider}
                target = ('pyscf_agent.providers.libdmet2.model.run_hubbard_dmet'
                          if provider == 'libdmet2' else 'pyscf_agent.providers.libdmet.run_hubbard_dmet')
                other = ('pyscf_agent.providers.libdmet.run_hubbard_dmet'
                         if provider == 'libdmet2' else 'pyscf_agent.providers.libdmet2.model.run_hubbard_dmet')
                with mock.patch(target, return_value=copy.deepcopy(payload)) as selected, \
                     mock.patch(other, side_effect=AssertionError('wrong provider')), \
                     mock.patch('pyscf_agent.backend.model_hamiltonian.solver.assemble_dmet_local_observables',
                                return_value={'status': 'unavailable'}):
                    result = run_model_hamiltonian_solver(request['model_hamiltonian']['spec'], solver_name='dmet',
                                outputs=['energy'], solver_options=request['solver']['options'], embedding_provider=provider)
                selected.assert_called_once()
                self.assertEqual(result['reference'], provider + '_unrestricted')
                self.assertEqual(result['dmet_result']['provider'], provider)

    def test_backend_forwards_selector_to_numerical_solver(self):
        task = task_spec_from_dict(model_request())
        with mock.patch('pyscf_agent.backend.execution.run_model_hamiltonian_solver', return_value={}) as run:
            _run_pyscf_task(task)
        self.assertEqual(run.call_args.kwargs['embedding_provider'], 'libdmet2')

    def test_exported_input_executes_with_selected_provider(self):
        script = generate_input_script(task_spec_from_dict(model_request()))
        namespace = {}
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, PYSCF_AGENT_RUNS_DIR=root), \
             mock.patch('pyscf_agent.backend.model_hamiltonian.solver.run_model_hamiltonian_solver',
                        return_value={'energy': -1.0}) as run, contextlib.redirect_stdout(io.StringIO()):
            exec(compile(script, '<exported-model-input>', 'exec'), namespace)
            expected = get_run_dir(namespace['state']) / 'solver-dmet'
            self.assertEqual(Path(run.call_args.kwargs['scratch_directory']), expected)
        self.assertEqual(run.call_args.kwargs['embedding_provider'], 'libdmet2')
        self.assertEqual(run.call_args.kwargs['solver_options']['reference_density_guess'], 'af')

    def test_new_failure_never_invokes_legacy_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            state = default_state('', work_dir=directory)
            state['task_spec'] = task_spec_to_dict(task_spec_from_dict(model_request()))
            with mock.patch('pyscf_agent.backend.execution._run_pyscf_task', side_effect=ValueError('native failure')), \
                 mock.patch('pyscf_agent.providers.libdmet.recovery.dmet_scf_recovery') as old:
                result = runner(state)
            self.assertEqual(result['execution_status'], 'failed')
            self.assertIn('native failure', result['errors'][-1]['message'])
            old.assert_not_called()

    def test_checkpoint_registration_keeps_only_supported_in_run_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            state = default_state('', work_dir=directory)
            root = get_run_dir(state)
            inside = root / 'solver-dmet' / 'attempt'
            inside.mkdir(parents=True)
            hdf = inside / 'native.h5'
            hdf.write_bytes(b'native evidence')
            evidence = inside / 'scientific-evidence.json'
            evidence.write_text('{}')
            outside = Path(directory) / 'outside.h5'
            outside.write_bytes(b'outside')
            items = [{'kind': 'dmet_checkpoint', 'path': str(path), 'restart_supported': True}
                     for path in (hdf, evidence, outside)]
            items.append({'kind': 'unknown', 'path': str(hdf)})
            register_model_dmet_provider_files(state, items)
            references = [item for item in state['artifacts'] if item['kind'] == 'dmet_checkpoint']
            self.assertEqual({item['path'] for item in references}, {str(hdf.resolve()), str(evidence.resolve())})
            self.assertEqual({item['mime_type'] for item in references}, {'application/json', 'application/x-hdf5'})
            self.assertTrue(all(item['restart_supported'] is False for item in references))

    def test_failed_native_attempt_registers_nested_log_and_checkpoint(self):
        from pyscf_agent.providers.libdmet2.runtime import LibDMET2ExecutionError

        with tempfile.TemporaryDirectory() as directory:
            state = default_state('', work_dir=directory)
            state['task_spec'] = task_spec_to_dict(task_spec_from_dict(model_request()))
            attempt = get_run_dir(state) / 'solver-dmet' / 'libdmet2-model-attempt'
            attempt.mkdir(parents=True)
            log = attempt / 'log-libdmet2-output.log'
            log.write_text('failure')
            evidence = attempt / 'failure-evidence.json'
            evidence.write_text('{}')
            failure = LibDMET2ExecutionError('native failure', provider_log={'path': str(log)},
                provider_files=[{'kind': 'dmet_checkpoint', 'path': str(evidence)}], stage='impurity')
            with mock.patch('pyscf_agent.backend.execution._run_pyscf_task', side_effect=failure):
                result = runner(state)
            paths = {item['path'] for item in result['artifacts']}
            self.assertIn(str(log.resolve()), paths)
            self.assertIn(str(evidence.resolve()), paths)
            self.assertEqual(result['errors'][-1]['details']['provider_stage'], 'impurity')


if __name__ == '__main__':
    unittest.main()
