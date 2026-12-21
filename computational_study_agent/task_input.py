"""Prepare Study case inputs through the single-task execution boundary."""
from __future__ import annotations

import copy

from pyscf_agent.application.calculation_service import CalculationApplicationService
from pyscf_agent.serialization import json_fingerprint


# These fields belong to the Study's ActiveSpaceAudit review contract, not
# to TaskSpec. Keep them in the saved request for review/expansion, but never
# submit them as calculation parameters. Unknown fields still reach strict
# TaskSpec validation rather than being silently discarded.
ACTIVE_SPACE_REVIEW_FIELDS = frozenset({
    'audit', 'audit_summary', 'candidate_options', 'candidate_provenance',
    'expansion', 'expansion_evidence', 'method_recommendation', 'study_active_space',
})


def molecular_execution_request(request):
    from .adaptive.active_space_contracts import (
        CAS_METHODS, active_space_solver_contract_from_request, normalize_active_space_solver_name,
        request_method_name,
    )

    payload = copy.deepcopy(request)
    # Study-level solver choices belong to the CAS stage. Materialize them
    # before removing their authoring fields from the executable TaskSpec.
    if request_method_name(payload) in CAS_METHODS and 'solver' not in payload:
        solver, options = active_space_solver_contract_from_request(payload)
        if solver:
            payload['solver'] = {'name': solver, 'options': options}
    if normalize_active_space_solver_name(payload.get('active_space_solver')):
        payload.pop('active_space_solver')
        payload.pop('active_space_solver_options', None)
    active_space = payload.get('active_space')
    if isinstance(active_space, dict):
        for field in ACTIVE_SPACE_REVIEW_FIELDS:
            active_space.pop(field, None)
    return payload


def prepare_molecular_task(case, *, refresh=False, deferred_case_ids=()):
    """Keep authoring input separate from the validated executable TaskSpec.

    Plan validation refreshes the snapshot. Dependency resolution and retries
    can change a request later, so reuse requires the exact same input.
    """
    try:
        fingerprint = json_fingerprint(case.request)
    except (TypeError, ValueError) as exc:
        case.prepared_task = {}
        return None, [{'code': 'invalid_task_input', 'message': str(exc)}]
    prepared = case.prepared_task
    if (not refresh and prepared.get('request_fingerprint') == fingerprint
            and prepared.get('task_spec')
            and prepared.get('task_spec_fingerprint') == json_fingerprint(prepared['task_spec'])):
        return copy.deepcopy(prepared['task_spec']), []
    case.prepared_task = {}
    try:
        result = CalculationApplicationService().validate_task_spec(
            molecular_execution_request(case.request),
        )
    except (TypeError, ValueError) as exc:
        return None, [{'code': 'invalid_task_input', 'message': str(exc)}]
    if not result['valid']:
        initial = case.request.get('initial_state')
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
                            and source in deferred_case_ids
                            and artifact.get('deferred_case_id', source) == source)
        if deferred_density:
            return None, [error for error in result['errors']
                          if error['code'] != 'invalid_initial_state_artifact']
        return None, result['errors']
    task_spec = result['task_spec']
    case.prepared_task = {
        'request_fingerprint': fingerprint,
        'task_spec_fingerprint': json_fingerprint(task_spec),
        'task_spec': copy.deepcopy(task_spec),
    }
    return copy.deepcopy(task_spec), []
