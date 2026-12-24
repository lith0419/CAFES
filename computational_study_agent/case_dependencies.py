"""Bind dependency artifacts consistently for a Study run, resume or retry."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict

from .schema import StudyCase
from .study_state import checkpoint_artifact
from .task_input import bind_solver_options, effective_solver_options


@dataclass(frozen=True)
class CaseDependency:
    """Only live references follow a new run. A fixed path still needs validation."""
    option: str
    source_case_id: str | None
    artifact_kind: str | None = None


def case_dependencies(inputs: dict[str, Any]) -> tuple[CaseDependency, ...]:
    """Read canonical inputs before binding artifacts or choosing batch eligibility."""
    refs = []
    initial = inputs.get('initial_state') or {}
    if initial.get('mode') == 'projected_1rdm':
        artifact = initial.get('source_artifact') or {}
        source = initial.get('source_case_id') or artifact.get('deferred_case_id')
        refs.append(CaseDependency('initial_state', None if artifact.get('path') else str(source or '').strip(),
                                   'one_particle_state'))
    options = (effective_solver_options(inputs) if (inputs.get('workflow') or {}).get('module_config')
               else (inputs.get('solver') or {}).get('options') or {})
    density = options.get('reference_density_source')
    if density is not None:
        live = isinstance(density, dict) and not density.get('path')
        refs.append(CaseDependency('reference_density_source', density.get('source_case_id') if live else None))
    for key in ('restart_manifest', 'orbital_restart_manifest'):
        value = options.get(key)
        if isinstance(value, dict) and 'source_case_id' in value:
            kind = '' if value.keys() - {'source_case_id', 'artifact_kind'} else str(value.get('artifact_kind') or '')
            refs.append(CaseDependency(key, str(value.get('source_case_id') or '').strip(), kind.strip()))
        elif value:
            refs.append(CaseDependency(key, None))
    return tuple(refs)


def live_dependencies(case: StudyCase) -> set[str]:
    return {ref.source_case_id for ref in case_dependencies(case.inputs) if ref.source_case_id}


def resolve_case_initial_state(
    case: StudyCase, study_state: Dict[str, Any], *, deferred_case_ids: Collection[str] = (),
) -> tuple[StudyCase, str | None]:
    """Bind live donors on the execution copy. Keep fixed paths and selected parents intact."""
    resolved = copy.deepcopy(case)
    request = resolved.inputs
    dependencies = case_dependencies(request)
    if sum(ref.option in ('restart_manifest', 'orbital_restart_manifest') for ref in dependencies) > 1:
        return resolved, 'Orbital-only continuation cannot also request an MPS restart.'
    for ref in dependencies:
        source = ref.source_case_id
        if ref.option == 'reference_density_source':
            from .dmet_continuation import resolve_dmet_density
            if source not in deferred_case_ids:
                error = resolve_dmet_density(resolved, study_state)
                if error:
                    return resolved, error
                request = resolved.inputs
            continue
        if source is None:
            continue
        density = ref.option == 'initial_state'
        if density and not source:
            return resolved, 'Projected-1RDM continuation is missing source_case_id.'
        if not source or not ref.artifact_kind or source == case.case_id:
            return resolved, 'Invalid deferred orbital artifact reference: require a preceding source_case_id and artifact_kind only.'
        if source in deferred_case_ids:
            continue
        checkpoint = (study_state.get('cases') or {}).get(source) or {}
        report = checkpoint.get('task_report') or {}
        artifact = checkpoint_artifact(checkpoint, ref.artifact_kind)
        if report.get('execution_status') != 'succeeded' or not artifact:
            label = 'Projected-1RDM' if density else 'Orbital'
            parent = 'branch case' if density else 'case'
            return resolved, (
                f'{label} continuation for {case.case_id} requires the succeeded preceding {parent} {source} '
                f'and its {ref.artifact_kind} artifact; the dependency is currently unavailable.'
            )
        if density:
            request['initial_state'].update(source_case_id=source, source_artifact=artifact)
        else:
            if (report.get('structured_results') or {}).get('converged') is False:
                return resolved, 'Orbital continuation requires a converged source case: ' + source
            joint = ref.option == 'restart_manifest'
            key = 'restart_provenance' if joint else 'orbital_restart_provenance'
            provenance = dict(effective_solver_options(request).get(key) or {})
            provenance.update(source_case_id=source, source_run_id=report.get('run_id'),
                              source_artifact=artifact, transfer='orbitals_and_mps' if joint else 'orbitals_only')
            bind_solver_options(request, {ref.option: artifact['path'], key: provenance})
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
