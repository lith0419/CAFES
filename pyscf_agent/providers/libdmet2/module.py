"""Task workflow stages for periodic libDMET2 calculations."""

from __future__ import annotations

import copy
import traceback
from typing import Any, NoReturn

from ...backend.artifacts import (
    get_run_dir, register_existing_artifact, retry_artifact_filename,
    serialize_npz_arrays, write_binary_artifact, write_json_artifact, write_text_artifact,
)
from ...backend.execution import complete_deferred_numerical_execution
from ...backend.result_artifacts import refresh_periodic_module_artifacts
from ...backend.runtime_context import get_runtime_context
from ...backend.state import append_log
from ...contracts import task_spec_from_dict, task_spec_to_dict
from ...workflow_modules.runtime import (
    ModuleInvocation, RuntimeIssue, WorkflowRuntimeError, record_module_observation,
)
from .availability import libdmet2_availability
from .contracts import validate_periodic_dmet_request
from .preparation import (
    load_approved_periodic_dmet_subspace, prepare_periodic_dmet_subspace_artifacts,
)


def _matches(task: Any) -> bool:
    return task.task_type == 'periodic' and task.solver.name == 'dmet' and task.embedding.provider == 'libdmet2'


def _context(state: dict) -> tuple:
    results = state.get('_module_results')
    context = get_runtime_context(state.get('module_context_ref'))
    if not isinstance(results, dict) or not isinstance(context, dict):
        raise RuntimeError('Periodic libDMET2 requires the process-local periodic HF context')
    return results, context


def prepare_periodic_dmet_provider(state: dict, _invocation: ModuleInvocation) -> dict:
    state = copy.deepcopy(state)
    task = task_spec_from_dict(state.get('task_spec') or {})
    if not _matches(task):
        return state
    availability = libdmet2_availability()
    if not availability['available']:
        raise RuntimeError('Periodic DMET requires the libDMET2 API in this execution environment: ' + availability['reason'])
    task.solver.options = validate_periodic_dmet_request(task)['options']
    state['task_spec'] = task_spec_to_dict(task)
    state['solver_provider'] = {
        'provider': 'libdmet2', 'method': 'dmet',
        'mode': 'approved_execution' if task.embedding.approved else 'correlated_subspace_proposal',
        'configuration': copy.deepcopy(task.solver.options),
    }
    append_log(state, 'info', 'provider.libdmet2.prepared', state['solver_provider'])
    return state


def prepare_periodic_dmet_subspace(state: dict, invocation: ModuleInvocation) -> dict:
    state = copy.deepcopy(state)
    task = task_spec_from_dict(state.get('task_spec') or {})
    if not _matches(task) or task.embedding.approved:
        return state
    results, context = _context(state)
    try:
        prepared = prepare_periodic_dmet_subspace_artifacts(state, task, context)
    except Exception as exc:
        _raise_provider_failure(state, results, invocation, exc, 'subspace_preparation')
    patch = prepared['task_spec_patch']
    payload = task_spec_to_dict(task)
    payload.update(copy.deepcopy(patch))
    task = task_spec_from_dict(payload)
    state['task_spec'] = task_spec_to_dict(task)
    updated = copy.deepcopy(results)
    updated['embedding_preparation'] = {
        'status': 'review_required', 'provider': 'libdmet2',
        'localization_method': 'iao_pao',
        'localized_orbital_count': prepared['localized_orbital_count'],
        'orbital_partition': prepared['orbital_partition'],
        'audit': prepared['audit'], 'task_spec_patch': patch,
    }
    updated['analysis_text'] = 'The periodic HF reference generated an IAO/PAO subspace. Review the complete unit-cell fragment before DMET execution.'
    state['_module_results'] = refresh_periodic_module_artifacts(state, updated)
    state = complete_deferred_numerical_execution(state, task, converged=True, label='periodic DMET subspace preparation')
    record_module_observation(state, invocation, 'review_required', provided_result_paths=('embedding_preparation',))
    return state


def _register_provider_files(state: dict, provider_log: dict, provider_files: list) -> None:
    if provider_log and provider_log.get('path'):
        register_existing_artifact(
            state, 'periodic_dmet_output_log', provider_log['path'], mime_type='text/plain',
            description='Complete libDMET2 and impurity solver output.',
        )
    for reference in provider_files or []:
        if reference.get('path'):
            register_existing_artifact(
                state, 'periodic_dmet_checkpoint', reference['path'],
                description='Native libDMET2 diagnostic state; automatic restart is not enabled.',
            )


def _raise_provider_failure(state: dict, results: dict, invocation: ModuleInvocation, exc: Exception, stage: str) -> NoReturn:
    stage = getattr(exc, 'stage', stage)
    provider_log = getattr(exc, 'provider_log', {})
    _register_provider_files(state, provider_log, getattr(exc, 'provider_files', []))
    if not provider_log:
        write_text_artifact(
            state, 'periodic_dmet_output_log', 'log-libdmet2-failure.log', traceback.format_exc(),
            description='libDMET2 preparation or approved-input validation failure.',
        )
    failure = {
        'schema': 'pyscf-agent.periodic-dmet-result.v1', 'provider': 'libdmet2',
        'method': 'dmet', 'status': 'failed', 'converged': False,
        'energy_available': False, 'energy': None, 'failure_stage': stage, 'message': str(exc),
    }
    write_json_artifact(state, 'periodic_dmet_result', 'result-periodic-dmet-failure.json', failure)
    updated = copy.deepcopy(results)
    updated.update({
        'method': 'dmet', 'solver': 'dmet', 'final_method': 'dmet',
        'reference_energy': results.get('final_energy', results.get('energy')),
        'reference_converged': bool(results.get('converged')),
        'energy': None, 'final_energy': None, 'converged': False,
        'energy_kind': 'periodic_dmet_total_energy_unavailable',
        'periodic_dmet': failure, 'analysis_text': str(exc),
        'quality_checks': [{
            'id': 'periodic_dmet_execution_completed', 'category': 'convergence',
            'source': 'libdmet2', 'observed': False, 'operator': 'equal',
            'expected': True, 'required': True,
        }],
    })
    state['_module_results'] = refresh_periodic_module_artifacts(state, updated)
    raise WorkflowRuntimeError((RuntimeIssue(
        'libdmet2_execution_failed', str(exc), module_id=invocation.module_id,
        runtime_id=invocation.runtime_id, details={'failure_stage': stage},
    ),), state=state) from exc


def execute_periodic_dmet(state: dict, invocation: ModuleInvocation) -> dict:
    from .adapter import run_periodic_dmet

    state = copy.deepcopy(state)
    task = task_spec_from_dict(state.get('task_spec') or {})
    if not _matches(task) or not task.embedding.approved:
        return state
    results, context = _context(state)
    scratch = get_run_dir(state) / ('solver-libdmet2-' + str(int(state.get('retry_count') or 0)))
    reference_energy = results.get('final_energy', results.get('energy'))
    try:
        prepared = load_approved_periodic_dmet_subspace(state, task, context)
        state['task_spec'] = task_spec_to_dict(task)
        result, arrays, provider_log, provider_files = run_periodic_dmet(
            prepared['mean_field'], task, scratch_directory=scratch,
            coefficients=prepared['coefficients'], fragments=prepared['fragments'],
            orbital_partition=prepared['orbital_partition'],
        )
    except Exception as exc:
        _raise_provider_failure(state, results, invocation, exc, 'approved_subspace_validation')
    _register_provider_files(state, provider_log, provider_files)
    retry = state.get('retry_count', 0)
    write_json_artifact(
        state, 'periodic_dmet_result', retry_artifact_filename('result-periodic-dmet', 'json', retry), result,
        description='Periodic DMET cell energy, convergence evidence, and provider provenance.',
    )
    write_json_artifact(
        state, 'periodic_dmet_iteration_history', retry_artifact_filename('periodic-dmet-iterations', 'json', retry),
        result['iteration_history'], description='Every native DMET iteration including the terminal cycle.',
    )
    if arrays:
        write_binary_artifact(
            state, 'periodic_dmet_arrays', retry_artifact_filename('periodic-dmet-arrays', 'npz', retry),
            serialize_npz_arrays(arrays, schema='pyscf-agent.periodic-dmet-arrays.v1'),
            mime_type='application/x-npz', description='Localized and embedding bases, densities and correlation potential.',
        )
    updated = copy.deepcopy(results)
    updated.update({
        'method': 'dmet', 'solver': 'dmet', 'final_method': 'dmet',
        'reference_method': 'hf', 'reference_energy': reference_energy,
        'mean_field_energy': reference_energy, 'reference_converged': True,
        'energy': result['energy'], 'final_energy': result['energy'],
        'energy_kind': 'periodic_dmet_total_energy_per_cell',
        'energy_unit': 'hartree', 'energy_normalization': 'per_unit_cell',
        'converged': bool(result['converged']), 'periodic_dmet': result,
        'quality_checks': result['quality_checks'],
        'analysis_text': 'Periodic DMET converged.' if result['converged'] else 'Periodic DMET did not satisfy all scientific convergence checks.',
    })
    state['_module_results'] = refresh_periodic_module_artifacts(state, updated)
    state = complete_deferred_numerical_execution(state, task, converged=bool(result['converged']), label='periodic DMET')
    record_module_observation(
        state, invocation, 'completed' if result['converged'] else 'unconverged',
        provided_result_paths=('periodic_dmet', 'final_energy', 'reference_energy', 'final_method'),
    )
    append_log(state, 'info', 'provider.libdmet2.completed', {'converged': result['converged'], 'energy_per_cell': result['energy']})
    return state
