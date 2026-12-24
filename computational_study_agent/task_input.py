"""Prepare Study case inputs through the single-task execution boundary."""
from __future__ import annotations

import copy
from dataclasses import dataclass

from pyscf_agent.application.calculation_service import CalculationApplicationService
from pyscf_agent.registry.solvers import solver_policy
from pyscf_agent.serialization import canonical_json, same_json

from .normalization import active_space_solver_contract_from_request, canonical_task_input


# These fields belong to the Study's ActiveSpaceAudit review contract, not
# to TaskSpec. Keep them in the saved request for review/expansion, but never
# submit them as calculation parameters. Unknown fields still reach strict
# TaskSpec validation rather than being silently discarded.
ACTIVE_SPACE_REVIEW_FIELDS = frozenset({
    'audit', 'audit_summary', 'candidate_options', 'candidate_provenance',
    'expansion', 'expansion_evidence', 'method_recommendation', 'study_active_space',
})


def molecular_execution_request(request):
    """Accept standalone public requests as well as planned Study inputs."""
    return _molecular_payload(canonical_task_input(request))


def _molecular_payload(payload):
    # A non-CAS diagnostic may still declare a provider for its later CAS stage.
    if 'active_space_solver_options' in payload or 'active_space_solver' in payload:
        name, _ = active_space_solver_contract_from_request(payload)
        if solver_policy(name):
            payload.pop('active_space_solver', None)
            payload.pop('active_space_solver_options', None)
    active_space = payload.get('active_space')
    if isinstance(active_space, dict):
        for field in ACTIVE_SPACE_REVIEW_FIELDS:
            active_space.pop(field, None)
    return payload


def effective_solver_options(task: dict) -> dict:
    """Honor the provider's workflow overrides in every pre-execution view."""
    solver = task.get('solver') or {}
    domain = task.get('task_type', 'molecular')
    policy = solver_policy(solver.get('name'), domain)
    if policy and policy.uses_block2:
        from pyscf_agent.contracts import task_spec_from_dict
        from pyscf_agent.providers.block2.module import block2_task_options

        return block2_task_options(task_spec_from_dict(task))
    return solver.get('options') or {}


@dataclass(frozen=True)
class _Compilation:
    """Process-local evidence of the exact validation and workflow binding."""

    request: str  # Saved text, so a later edit of the case cannot change it.
    task_spec: dict | None
    module_ids: tuple[str, ...]


def _matching_task(case, system_type):
    stamp = getattr(case, '_task_compilation', None)
    prepared = getattr(case, 'prepared_task', None)
    task = prepared.get('task_spec') if isinstance(prepared, dict) else None
    if not isinstance(stamp, _Compilation) or stamp.task_spec is None or not isinstance(task, dict):
        return None
    if system_type and task.get('task_type') != system_type:
        return None
    try:
        unchanged = stamp.request == canonical_json(case.request) and same_json(task, stamp.task_spec)
    except (TypeError, ValueError):
        return None
    return task if unchanged else None


def cached_task_spec(case, system_type=None):
    """Read-only view for cost and preflight. Never trust a serialized cache."""
    return _matching_task(case, system_type)


def _module_ids(result):
    configuration = result.get('workflow_configuration') or {}
    return tuple(node['module_id'] for node in configuration.get('nodes') or ())


def task_workflow_modules(case, request):
    """Return the compiled module IDs, including for standalone preflight callers."""
    stamp = getattr(case, '_task_compilation', None)
    if (isinstance(stamp, _Compilation) and stamp.task_spec is None
            and stamp.request == canonical_json(request)):
        return '', ()  # A deferred dependency has no executable workflow yet.
    task = cached_task_spec(case)
    if task is not None:
        return task['task_type'], stamp.module_ids
    payload = canonical_task_input(request)
    if payload.get('task_type', 'molecular') == 'molecular':
        payload = _molecular_payload(payload)
    result = CalculationApplicationService().validate_task_spec(payload)
    if not result['valid']:
        return '', ()
    return result['task_spec']['task_type'], _module_ids(result)


def prepare_molecular_task(case, *, refresh=False, deferred_case_ids=()):
    """Preserve the molecular preparation interface for existing callers."""
    return prepare_study_task(
        case, 'molecular', refresh=refresh, deferred_case_ids=deferred_case_ids,
    )


def prepare_study_task(case, system_type, *, refresh=False, deferred_case_ids=()):
    """Keep authoring input separate from the validated executable TaskSpec.

    Plan validation refreshes the snapshot. Dependency resolution and retries
    can change a request later, so reuse requires the exact same input.
    """
    if not refresh:
        cached = _matching_task(case, system_type)
        if cached is not None:
            return copy.deepcopy(cached), []
    resolved = resolve_study_task(case, system_type, deferred_case_ids=deferred_case_ids)
    return (resolved.task_spec if not resolved.errors and not resolved.deferred else None), resolved.errors


@dataclass(frozen=True)
class StudyTaskResolution:
    task_spec: dict | None
    errors: list
    deferred: bool = False


def _has_task_dependencies(task):
    """Inputs whose referents can change independently of the request."""
    options = (task.get('solver') or {}).get('options') or {}
    return bool(
        (task.get('initial_state') or {}).get('source_artifact')
        or (task.get('embedding') or {}).get('enabled')
        or isinstance((task.get('active_space') or {}).get('initial_mo_coeff'), dict)
        or options.get('reference_density_source')
        or options.get('restart_manifest')
        or options.get('orbital_restart_manifest')
    )


def resolve_study_task(case, system_type, *, deferred_case_ids=(), reuse_compiled=False):
    """Validate the authored request once, retaining normalized fields for review."""
    if reuse_compiled:
        cached = cached_task_spec(case, system_type)
        if cached is not None and not _has_task_dependencies(cached):
            return StudyTaskResolution(cached, [])
    case.prepared_task = {}
    case._task_compilation = None
    try:
        request_text = canonical_json(case.request)
        request = case.inputs
        if system_type == 'molecular':
            request = _molecular_payload(request)
        result = CalculationApplicationService().validate_task_spec(request)
    except (TypeError, ValueError) as exc:
        return StudyTaskResolution(None, [{'code': 'invalid_task_input', 'message': str(exc)}])
    task_spec = result['task_spec']
    if not result['valid']:
        if system_type != 'molecular':
            return StudyTaskResolution(task_spec, result['errors'])
        initial = request.get('initial_state')
        initial = initial if isinstance(initial, dict) else {}
        artifact = initial.get('source_artifact')
        artifact = artifact if isinstance(artifact, dict) else {}
        source = initial.get('source_case_id') or artifact.get('deferred_case_id')
        # A Study may name a preceding case whose density has not been produced
        # yet. Validate everything else now, then prepare the executable task
        # only after dependency resolution supplies the actual artifact path.
        deferred_density = (initial.get('mode') == 'projected_1rdm'
                            and artifact.get('kind') == 'one_particle_state'
                            and not artifact.get('path')
                            and isinstance(source, str)
                            and source != case.case_id and source in deferred_case_ids
                            and artifact.get('deferred_case_id', source) == source)
        errors = result['errors']
        if deferred_density:
            errors = [error for error in errors if error['code'] != 'invalid_initial_state_artifact']
            if not errors:
                case._task_compilation = _Compilation(request_text, None, ())
        return StudyTaskResolution(task_spec, errors, deferred=deferred_density)
    if task_spec['task_type'] != system_type:
        return StudyTaskResolution(None, [{
            'code': 'invalid_task_input',
            'message': 'Expected a {0} task in this Study.'.format(system_type),
        }])
    # StudyCase.to_dict serializes dataclass fields only. The stamp stays in
    # memory, so a saved request cannot supply its own provider or cost proof.
    case._task_compilation = _Compilation(request_text, copy.deepcopy(task_spec), _module_ids(result))
    case.prepared_task = {'task_spec': copy.deepcopy(task_spec)}
    return StudyTaskResolution(task_spec, [])
