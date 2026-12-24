"""Bind dependency artifacts consistently for a Study run, resume or retry."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict

from .schema import StudyCase
from .study_state import checkpoint_artifact


@dataclass(frozen=True)
class CaseDependency:
    """Only live references follow a new run. A fixed path still needs validation."""
    option: str
    source_case_id: str | None


def case_dependencies(inputs: dict[str, Any]) -> tuple[CaseDependency, ...]:
    """Read canonical inputs before binding artifacts or choosing batch eligibility."""
    refs = []
    initial = inputs.get('initial_state') or {}
    if initial.get('mode') == 'projected_1rdm':
        artifact = initial.get('source_artifact') or {}
        source = initial.get('source_case_id') or artifact.get('deferred_case_id')
        refs.append(CaseDependency('initial_state', None if artifact.get('path') else source))
    options = (inputs.get('solver') or {}).get('options') or {}
    for key in ('reference_density_source', 'restart_manifest', 'orbital_restart_manifest'):
        value = options.get(key)
        if value:
            source = value.get('source_case_id') if isinstance(value, dict) and not value.get('path') else None
            refs.append(CaseDependency(key, source))
    return tuple(refs)


def live_dependencies(case: StudyCase) -> set[str]:
    return {ref.source_case_id for ref in case_dependencies(case.inputs) if ref.source_case_id}


def _resolve_case_density_state(
    case: StudyCase,
    study_state: Dict[str, Any],
    *,
    deferred_case_ids: Collection[str] = (),
) -> tuple[StudyCase, str | None]:
    """Resolve an adjacent-case 1RDM dependency immediately before execution."""
    resolved_case = copy.deepcopy(case)
    request = resolved_case.inputs
    initial_state = request['initial_state'] if isinstance(request.get('initial_state'), dict) else None
    if not initial_state or initial_state.get('mode') != 'projected_1rdm':
        return resolved_case, None
    artifact = initial_state.get('source_artifact')
    if isinstance(artifact, dict) and artifact.get('path'):
        return resolved_case, None

    source_case_id = str(
        initial_state.get('source_case_id')
        or (artifact.get('deferred_case_id') if isinstance(artifact, dict) else '')
        or ''
    ).strip()
    if not source_case_id:
        return resolved_case, 'Projected-1RDM continuation is missing source_case_id.'
    if source_case_id in deferred_case_ids:
        return resolved_case, None
    source_checkpoint = (
        study_state.get('cases', {}).get(source_case_id)
        if isinstance(study_state.get('cases'), dict)
        else None
    )
    source_report = (
        source_checkpoint['task_report']
        if isinstance(source_checkpoint, dict)
        and isinstance(source_checkpoint.get('task_report'), dict)
        else {}
    )
    source_status = str(source_report.get('execution_status') or '').strip().lower()
    source_artifact = checkpoint_artifact(source_checkpoint or {}, 'one_particle_state')
    if source_status != 'succeeded' or not source_artifact:
        return resolved_case, (
            'Projected-1RDM continuation for {0} requires the succeeded preceding branch case {1} '
            'and its one_particle_state artifact; the dependency is currently unavailable.'
        ).format(case.case_id, source_case_id)
    initial_state['source_case_id'] = source_case_id
    initial_state['source_artifact'] = source_artifact
    request['initial_state'] = initial_state
    resolved_case.inputs = request
    return resolved_case, None


def resolve_case_initial_state(
    case: StudyCase, study_state: Dict[str, Any], *, deferred_case_ids: Collection[str] = (),
) -> tuple[StudyCase, str | None]:
    """Resolve density and orbital artifact dependencies using the saved parent Run.

    An orbital_restart_manifest or restart_manifest may be a deferred reference containing
    source_case_id and artifact_kind. It becomes the parent's persisted artifact
    path; checkpoint compatibility remains the receiving solver's responsibility.
    """
    dependencies = case_dependencies(case.inputs)
    if not dependencies:
        return copy.deepcopy(case), None
    resolved, error = _resolve_case_density_state(case, study_state, deferred_case_ids=deferred_case_ids)
    if error:
        return resolved, error
    from .dmet_continuation import density_source, resolve_dmet_density
    source = density_source(resolved)
    if not (isinstance(source, dict) and source.get('source_case_id') in deferred_case_ids):
        error = resolve_dmet_density(resolved, study_state)
        if error:
            return resolved, error
    request = resolved.inputs
    solver = request['solver'] if isinstance(request.get('solver'), dict) else {}
    options = solver['options'] if isinstance(solver.get('options'), dict) else {}
    restarts = [ref for ref in dependencies if ref.option in ('restart_manifest', 'orbital_restart_manifest')]
    if len(restarts) > 1:
        return resolved, 'Orbital-only continuation cannot also request an MPS restart.'
    if not restarts:
        return resolved, None
    option_key = restarts[0].option
    reference = options.get(option_key)
    if not isinstance(reference, dict) or 'source_case_id' not in reference:
        return resolved, None
    source_id = str(reference.get('source_case_id') or '').strip()
    artifact_kind = str(reference.get('artifact_kind') or '').strip()
    if (set(reference) - {'source_case_id', 'artifact_kind'} or not source_id
            or not artifact_kind or source_id == case.case_id):
        return resolved, 'Invalid deferred orbital artifact reference: require a preceding source_case_id and artifact_kind only.'
    if source_id in deferred_case_ids:
        return resolved, None
    cases = study_state.get('cases') or {}
    checkpoint = cases.get(source_id) or {}
    source_report = checkpoint.get('task_report') or {}
    artifact = checkpoint_artifact(checkpoint, artifact_kind)
    if source_report.get('execution_status') != 'succeeded' or not artifact:
        return resolved, (
            'Orbital continuation for {0} requires the succeeded preceding case {1} '
            'and its {2} artifact; the dependency is currently unavailable.'
        ).format(case.case_id, source_id, artifact_kind)
    results = source_report.get('structured_results') or {}
    if results.get('converged') is False:
        return resolved, 'Orbital continuation requires a converged source case: {0}.'.format(source_id)
    options[option_key] = artifact['path']
    provenance_key = 'restart_provenance' if option_key == 'restart_manifest' else 'orbital_restart_provenance'
    provenance = copy.deepcopy(options.get(provenance_key) or {})
    provenance.update(source_case_id=source_id, source_run_id=source_report.get('run_id'),
                      source_artifact=artifact,
                      transfer='orbitals_and_mps' if option_key == 'restart_manifest' else 'orbitals_only')
    options[provenance_key] = provenance
    resolved.inputs = request
    return resolved, None


def blocked_dependency_report(
    case: StudyCase,
    *,
    message: str,
    work_dir: Path,
    run_id: str,
) -> Dict[str, Any]:
    request = case.inputs
    return {
        'execution_status': 'blocked',
        'work_dir': str(work_dir),
        'run_id': run_id,
        'validation_errors': [message],
        'analysis_summary': 'Task was not executed: {0}'.format(message),
        'structured_results': {
            'task_type': request.get('task_type') or 'molecular',
            'method': (request.get('method') or {}).get('name'),
        },
        'artifacts': [],
    }
