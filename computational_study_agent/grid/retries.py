"""Persisted scientific retry ladders; scheduling failures belong to executors."""
from __future__ import annotations

import copy
from collections.abc import Collection
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..schema import StudyCase, StudyPlan, StudyReport

NUMERICAL = {'max_iterations', 'correlation_potential_mixing', 'diis_enabled'}
INITIALIZATIONS = {'keep', 'neighbor_density', 'opposite_seed'}


def normalize_steps(raw: object) -> list[dict[str, Any]]:
    from .refinement import normalize_policy
    if not isinstance(raw, list) or not raw or len(raw) > 20:
        raise ValueError('convergence_retries requires 1 to 20 ordered steps')
    result = []
    for index, step in enumerate(raw):
        if not isinstance(step, dict) or set(step) - {'options', 'initialization'}:
            raise ValueError('Each convergence retry accepts options and initialization')
        initialization = step.get('initialization', 'keep')
        if not isinstance(initialization, str) or initialization not in INITIALIZATIONS:
            raise ValueError('Unsupported convergence retry initialization')
        options = step.get('options', {})
        if not isinstance(options, dict):
            raise ValueError('Retry options must be an object')
        if options:
            options = normalize_policy({'axes': ['U'], 'require_converged': True,
                                        'convergence_retry': options})['convergence_retry']
        elif initialization == 'keep':
            raise ValueError('A keep-initialization retry requires numerical options')
        if initialization == 'opposite_seed' and index != len(raw) - 1:
            raise ValueError('Opposite seed is diagnostic only and must be the final step')
        result.append({'options': dict(options), 'initialization': initialization})
    return result


def resolve(case: StudyCase, policy: dict[str, Any], saved: object) -> StudyCase:
    """Reconstruct only allowed changes; the frozen sampling case stays untouched."""
    from pyscf_agent.providers.libdmet.density_restart import normalize_density_source
    steps = policy['convergence_retries']
    if not isinstance(saved, dict) or set(saved) != {'step', 'options', 'density_source'}:
        raise ValueError('Invalid persisted grid retry')
    index = saved['step']
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(steps):
        raise ValueError('Invalid persisted grid retry step')
    options = saved['options']
    # Skipped donor steps must not change numerical settings. Each persisted value
    # must have been authorized by a prefix step; beta and physical inputs cannot vary.
    if not isinstance(options, dict) or set(options) - NUMERICAL:
        raise ValueError('Invalid persisted grid retry options')
    if options:
        from .refinement import normalize_policy
        normalize_policy({'axes': ['U'], 'require_converged': True, 'convergence_retry': options})
    if any(options.get(k) != v for k, v in steps[index]['options'].items()):
        raise ValueError('Persisted retry omits the current step settings')
    for key, value in options.items():
        if not any(key in s['options'] and s['options'][key] == value for s in steps[:index + 1]):
            raise ValueError('Persisted retry differs from the authorized sequence')
    resolved = copy.deepcopy(case)
    solver = resolved.request.get('solver')
    if not isinstance(solver, dict) or solver.get('name') != 'dmet':
        raise ValueError('Grid convergence retries require DMET')
    target = solver.setdefault('options', {})
    target.update(options)
    source = saved['density_source']
    if source is not None:
        if not any(s['initialization'] == 'neighbor_density' for s in steps[:index + 1]):
            raise ValueError('Unrequested neighbor density in retry')
        source = normalize_density_source(source)
        if not all(source.get(k) for k in ('source_case_id', 'source_run_id', 'path', 'sha256')) or source.get('allow_beta_change'):
            raise ValueError('Grid retry requires a pinned same-beta neighbor density')
        target['reference_density_source'] = source
        target.pop('correlation_potential_source', None)
    if steps[index]['initialization'] == 'opposite_seed':
        original = case.request['solver']['options'].get('reference_density_guess')
        if original not in ('af', 'cdw'):
            raise ValueError('Opposite-seed retry requires an AFM or CDW original seed')
        target['reference_density_guess'] = {'af': 'cdw', 'cdw': 'af'}[original]
        target.pop('reference_density_source', None)
        target.pop('correlation_potential_source', None)
    return resolved


def diagnostic_cases(policy: dict[str, Any], state: dict[str, Any]) -> set[str]:
    steps = policy.get('convergence_retries', [])
    return {cid for cid, saved in state.get('convergence_retry_overrides', {}).items()
            if steps and steps[saved['step']]['initialization'] == 'opposite_seed'}


def advance(
    plan: StudyPlan,
    report: StudyReport,
    state: dict[str, Any],
    checkpoint: dict[str, Any],
    blocked: Collection[str],
) -> bool:
    """Choose at most one executable next step per blocked case, atomically saved by caller."""
    from ..dmet_branches import candidates, select_donor
    steps = plan.grid_refinement['convergence_retries']
    overrides = state.setdefault('convergence_retry_overrides', {})
    histories = state.setdefault('convergence_retry_history', {})
    records = {c['case_id']: c for c in report.cases}
    available = None
    changed = False
    for case in plan.cases:
        cid = case.case_id
        if cid not in blocked:
            continue
        task = records.get(cid, {}).get('task_report') or {}
        history = histories.setdefault(cid, [])
        if history and history[-1]['status'] == 'scheduled':
            entry = history[-1]
            if task.get('run_id') == entry['previous_run_id']:
                raise ValueError('Scheduled grid retry did not produce a new Run: ' + cid)
            entry.update(status='completed', run_id=task.get('run_id'),
                         execution_status=task.get('execution_status'))
        # Never spend a scientific retry on infrastructure failure or absent evidence.
        if task.get('execution_status') not in ('succeeded', 'unconverged'):
            continue
        previous = overrides.get(cid)
        current = resolve(case, plan.grid_refinement, previous) if previous else case
        start = history[-1]['step'] + 1 if history else 0
        for index in range(start, len(steps)):
            step = steps[index]
            entry = {'step': index, 'initialization': step['initialization'],
                     'previous_run_id': task.get('run_id')}
            saved = copy.deepcopy(previous) if previous else {'options': {}, 'density_source': None}
            saved['step'] = index
            saved['options'].update(step['options'])
            if step['initialization'] == 'neighbor_density':
                seed = case.request['solver']['options'].get('reference_density_guess')
                if seed not in ('af', 'cdw'):
                    raise ValueError('Neighbor retry requires an AFM or CDW original seed')
                if available is None:
                    available = candidates(checkpoint['cases'].values())
                donor = select_donor({'case_id': cid, 'request': current.request}, available,
                                     'afm' if seed == 'af' else 'cdw')
                if donor is None:
                    history.append({**entry, 'status': 'skipped', 'reason': 'no_qualified_same_branch_donor'})
                    continue
                saved['density_source'] = {'source_case_id': donor['case_id'], 'source_run_id': donor['run_id'],
                                           'path': donor['density_artifact']['path'],
                                           'sha256': donor['density_artifact']['sha256']}
            resolved = resolve(case, plan.grid_refinement, saved)
            if resolved.request == current.request:
                history.append({**entry, 'status': 'skipped', 'reason': 'unchanged_request'})
                continue
            overrides[cid] = saved
            history.append({**entry, 'status': 'scheduled', 'resolved_override': copy.deepcopy(saved)})
            changed = True
            break
    return changed


def record_outcomes(report: StudyReport, state: dict[str, Any]) -> None:
    """Record successful final attempts too, before the convergence barrier opens."""
    tasks = {r['case_id']: r.get('task_report') or {} for r in report.cases}
    for cid, history in state.get('convergence_retry_history', {}).items():
        if history and history[-1]['status'] == 'scheduled':
            entry = history[-1]; task = tasks.get(cid, {})
            if task.get('run_id') and task['run_id'] != entry['previous_run_id']:
                entry.update(status='completed', run_id=task['run_id'], execution_status=task.get('execution_status'))
