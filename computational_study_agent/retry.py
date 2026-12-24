"""Explicit, saved-Study retry contracts and deterministic scope compilation."""

from __future__ import annotations

from pyscf_agent.contracts import RuntimeSpec
from pyscf_agent.serialization import same_json

import copy
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from .case_runs import run_binding
from .normalization import canonical_task_input, merge_task_inputs, project_task_input
from .schema import StudyPlan
from .study_state import read_json, load_checkpoint

RETRY_ACTION_SCHEMA = 'pyscf-agent.retry-action.v1'
# A retry can change the numerical method/settings, never the Hamiltonian,
# geometry, scan design, identity, or shared resource policy.
REQUEST_FIELDS = {
    'runtime', 'solver', 'method', 'xc', 'active_space', 'post_cas',
    'active_space_solver', 'active_space_solver_options',
}


@dataclass(frozen=True)
class RetryAction:
    study_id: str
    case_ids: List[str]
    case_overrides: Dict[str, Dict[str, Any]]
    reason: str = ''
    include_dependents: bool = False
    schema: str = RETRY_ACTION_SCHEMA

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError('RetryAction must be an object')
        # Previews saved before 0.3.1 also recorded a digest of the Study.
        payload = {key: value for key, value in payload.items() if key != 'base_study_fingerprint'}
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                'RetryAction does not accept fields: ' + ', '.join(sorted(unknown))
            )
        try:
            action = cls(**copy.deepcopy(payload))
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid or incomplete RetryAction: ' + str(exc)) from exc
        if action.schema != RETRY_ACTION_SCHEMA:
            raise ValueError('Unsupported RetryAction schema')
        if not isinstance(action.study_id, str) or not action.study_id:
            raise ValueError('RetryAction requires study_id')
        ids = action.case_ids
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                'RetryAction requires nonempty, unique case_ids; an empty retry never means run all'
            )
        if not isinstance(action.reason, str) or not isinstance(
            action.include_dependents, bool
        ):
            raise ValueError('Invalid retry reason or include_dependents')
        if not isinstance(action.case_overrides, dict) or set(
            action.case_overrides
        ) - set(ids):
            raise ValueError('case_overrides may only modify declared case_ids')
        for patches in action.case_overrides.values():
            if not isinstance(patches, dict):
                raise ValueError(
                    'Each case override must be a mapping of request paths to values'
                )
            # A functional can be edited through only one spelling at a time.
            method = patches.get('method')
            if 'xc' in patches and ('method.xc' in patches or isinstance(method, dict) and 'xc' in method):
                raise ValueError('Overlapping retry override paths: xc and method.xc')
            for path in patches:
                if (
                    not isinstance(path, str)
                    or path.split('.')[0] not in REQUEST_FIELDS
                    or any(not part or part.startswith('_') for part in path.split('.'))
                ):
                    raise ValueError('Retry cannot change field: ' + str(path))
                if any(
                    other != path and other.startswith(path + '.') for other in patches
                ):
                    raise ValueError('Overlapping retry override paths: ' + path)
        return action

    def to_dict(self):
        return asdict(self)


def live_dependencies(case):
    """Only deferred references follow a new parent Run; fixed artifact paths do not."""
    request = case.inputs
    initial = request.get('initial_state') or {}
    artifact = initial.get('source_artifact') or {}
    sources = set()
    if initial.get('mode') == 'projected_1rdm' and not artifact.get('path'):
        source = initial.get('source_case_id') or artifact.get('deferred_case_id')
        if source:
            sources.add(source)
    solver = request.get('solver')
    options = solver.get('options') or {} if isinstance(solver, dict) else {}
    density_source = options.get('reference_density_source')
    if isinstance(density_source, dict) and not density_source.get('path') and density_source.get('source_case_id'):
        sources.add(density_source['source_case_id'])
    for key in ('restart_manifest', 'orbital_restart_manifest'):
        reference = options.get(key)
        if isinstance(reference, dict) and reference.get('source_case_id'):
            sources.add(reference['source_case_id'])
    return sources


def retry_edits(before, after):
    """Compare effective fields so changing the spelling alone is not a retry."""
    before, after = canonical_task_input(before), canonical_task_input(after)
    removed = before.keys() - after.keys()
    if removed:
        raise ValueError('Retry cannot remove fields: ' + ', '.join(sorted(removed)))
    edits = {}
    for key, value in after.items():
        previous = before.get(key)
        # Store the full selection so replay also drops obsolete orbitals.
        if key == 'runtime' and isinstance(value, dict):
            previous = previous or {}
            for name, item in value.items():
                if name not in previous or previous[name] != item:
                    edits[key + '.' + name] = item
        elif key not in before or previous != value:
            edits[key] = value
    return edits


def _apply_overrides(case, overrides, changes):
    if not overrides:
        return
    inputs = case.inputs
    # Dotted active-space edits belong to one definition, irrespective of
    # their order. Treat them exactly like a nested override in a new case.
    active_space = {}
    for path, value in overrides.items():
        parts = ('method.xc' if path == 'xc' else path).split('.')
        root = parts[0]
        patch = {}
        # Partial edits to replacement contracts need their existing siblings.
        if len(parts) > 1 and root == 'active_space':
            patch[root] = active_space
        elif len(parts) > 1 and root in ('solver', 'post_cas', 'active_space_solver_options'):
            patch[root] = copy.deepcopy(inputs.get(root))
        node = patch
        current = inputs
        for part in parts[:-1]:
            if node.get(part) is None:
                node[part] = {}
            if not isinstance(node[part], dict):
                raise ValueError('Cannot apply retry override: ' + path)
            node = node[part]
            current = current.get(part) if isinstance(current, dict) else None
        field = parts[-1]
        default = getattr(RuntimeSpec(), field, None) if root == 'runtime' and len(parts) == 2 else None
        before = current.get(field, default) if isinstance(current, dict) else default
        node[field] = value
        if root == 'active_space' and len(parts) > 1:
            continue
        inputs = merge_task_inputs(inputs, patch)
        case.request = project_task_input(inputs, case.request, patch)
        after = inputs[root] if len(parts) == 1 else value
        if changes is not None and (before != after or type(before) is not type(after)):
            changes.append({
                'case_id': case.case_id, 'path': path, 'before': copy.deepcopy(before),
                'after': copy.deepcopy(after),
            })
    if active_space:
        _apply_overrides(case, {'active_space': active_space}, changes)


def dependent_scope(cases, selected):
    """Include every deferred consumer whose inputs can change when a donor reruns."""
    scope = set(selected)
    while True:
        expanded = scope | {case.case_id for case in cases if live_dependencies(case) & scope}
        if expanded == scope:
            return scope
        scope = expanded


def compile_retry(plan, action):
    """Derive a subset from the authoritative plan, never from a caller's plan."""
    selected = set(action.case_ids)
    known = {case.case_id for case in plan.cases}
    if selected - known:
        raise ValueError(
            'Unknown retry case ids: ' + ', '.join(sorted(selected - known))
        )
    descendants = dependent_scope(plan.cases, selected)
    scope = descendants if action.include_dependents else selected
    subset = copy.deepcopy(plan)
    subset.cases = [c for c in subset.cases if c.case_id in scope]
    changes = []
    for case in subset.cases:
        before = case.request
        _apply_overrides(case, action.case_overrides.get(case.case_id, {}), changes)
        if plan.grid_refinement:
            from .grid.execution import validate_retry
            validate_retry(before, case.request)
        solver = case.inputs.get('solver') or {}
        name = solver.get('name')
        options = solver.get('options') or {}
        if options.get('reference_density_source') is not None:
            from pyscf_agent.providers.libdmet.density_restart import normalize_density_source
            if name != 'dmet':
                raise ValueError('reference_density_source requires a DMET case')
            source = normalize_density_source(options['reference_density_source'])
            if not source.get('path') and (source['source_case_id'] not in known or source['source_case_id'] == case.case_id):
                raise ValueError('DMET density source must name a different case in this Study')
        for key in (
            'max_iterations',
            'energy_tolerance',
            'density_tolerance',
            'impurity_scf_diis',
        ):
            if key not in options:
                continue
            value = options[key]
            if name != 'dmet':
                raise ValueError('solver.options.' + key + ' requires a DMET case')
            if key == 'impurity_scf_diis':
                valid = isinstance(value, bool)
            elif key == 'max_iterations':
                valid = (
                    isinstance(value, int) and not isinstance(value, bool) and value > 0
                )
            else:
                valid = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value > 0
                )
            if not valid:
                raise ValueError('Invalid retry parameter solver.options.' + key)
    # Retrying a point must never resume grid expansion.
    subset.grid_refinement = {}
    subset.cost_estimate = {}
    subset.resource_policy = dict(subset.resource_policy, approved=False)
    subset.resource_policy.pop('approval_scope', None)
    return (
        subset,
        changes,
        [c.case_id for c in plan.cases if c.case_id in descendants - selected],
    )


def current_retry_plan(plan, state, directory, *, submitted=False):
    """Keep donors live for retry, or recover their exact submitted paths for analysis."""
    from .executor import bound_case_request
    from .grid.execution import execution_case, grid_overrides

    current = copy.deepcopy(plan)
    overrides = grid_overrides(plan, directory)
    definitions = {}
    for index, case in enumerate(current.cases):
        case = execution_case(case, plan.grid_refinement, overrides)
        current.cases[index] = case
        definitions[case.case_id] = copy.copy(case)
        checkpoint = state.get('cases', {}).get(case.case_id) or {}
        execution = checkpoint.get('execution') or {}
        attempt = run_binding(checkpoint)
        if submitted and execution:
            current.cases[index] = bound_case_request(case, checkpoint, attempt) or case
        elif attempt and same_json(attempt['definition'], case.request):
            _apply_overrides(case, attempt['overrides'], None)
    return current, definitions


def _check_density_donor(case, resolved, state):
    """Check the actual donor Run without requiring local access to its arrays."""
    initial = case.request.get('initial_state') or {}
    if initial.get('mode') != 'projected_1rdm' or (initial.get('source_artifact') or {}).get('path'):
        return
    bound = resolved.request['initial_state']
    artifact = bound.get('source_artifact') or {}
    if not artifact.get('path'):
        return  # A selected parent will produce this artifact during execution.
    source_id = bound['source_case_id']
    donor = state['cases'][source_id]
    report = donor['task_report']
    if report.get('run_id'):
        artifact['source_run_id'] = report['run_id']
    if donor.get('request'):
        from pyscf_agent.backend.one_particle_state import validate_density_source_task
        from pyscf_agent.application.calculation_service import CalculationApplicationService
        from pyscf_agent.contracts import task_spec_from_dict
        from .task_input import molecular_execution_request

        def reference_task(request):
            # Reference defaults (including RHF vs UHF) are set by validation.
            # Do not read the donor array here. It may live on the execution host.
            result = CalculationApplicationService().validate_task_spec(molecular_execution_request(request))
            if not result['valid']:
                raise ValueError(', '.join(error['message'] for error in result['errors']))
            return task_spec_from_dict(result['task_spec'])

        try:
            validate_density_source_task(reference_task(resolved.request), reference_task(donor['request']))
        except ValueError as exc:
            raise ValueError(f'{case.case_id} cannot use density from {source_id}: {exc}') from exc


def compile_saved_retry(plan, action, state, directory):
    """Derive both the preview and worker input from the same saved revision."""
    from .case_dependencies import resolve_case_initial_state

    current, definitions = current_retry_plan(plan, state, directory)
    subset, changes, dependents = compile_retry(current, action)
    scope = {case.case_id for case in subset.cases}
    attempts = {}
    for index, case in enumerate(subset.cases):
        base = definitions[case.case_id]
        attempts[case.case_id] = {
            'definition': copy.deepcopy(base.request),
            'overrides': retry_edits(base.request, case.request),
        }
        # Bind external donors before validating the subset. A selected
        # parent must still supply its *new* Run when its child executes.
        if live_dependencies(case) - scope:
            resolved, error = resolve_case_initial_state(case, state, deferred_case_ids=scope)
            if error:
                raise ValueError(error)
            _check_density_donor(case, resolved, state)
            subset.cases[index] = resolved
    return subset, changes, dependents, attempts


def preview_contexts(plan, state):
    from .executor import _case_execution_context

    ids = {c.case_id for c in plan.cases}
    return [
        {
            'case_id': c.case_id,
            'dependency_error': context['dependency_error'],
            'will_submit': context['should_execute']
            and not context['dependency_error'],
        }
        for c in plan.cases
        for context in [
            _case_execution_context(
                c,
                state,
                resume=True,
                selected_case_ids=ids,
                selected_statuses=set(),
                max_case_attempts=2,
            )
        ]
    ]


def validate_execution_guard(directory, plan, guard, case_ids):
    """Called under the executor lock before any plan/checkpoint mutation."""
    action = RetryAction.from_dict(guard['action'])
    expected, _, _, attempts = compile_saved_retry(
        StudyPlan.from_dict(read_json(directory / 'study-plan.json')), action,
        load_checkpoint(directory / 'study-state.json', action.study_id), directory,
    )
    actual = [c.case_id for c in plan.cases]
    if (
        actual != guard['execution_case_ids']
        or actual != [c.case_id for c in expected.cases]
        or set(case_ids or []) != set(actual)
    ):
        raise ValueError(
            'Retry execution exceeds or differs from the previewed case scope'
        )
    for left, right in zip(plan.cases, expected.cases):
        actual_case, expected_case = left.to_dict(), right.to_dict()
        # Validation refreshes this derived cache after applying overrides.
        # Guard the authored request and scope; execution validates/rebuilds the
        # canonical task itself rather than trusting the preview's cache.
        actual_case.pop('prepared_task', None)
        expected_case.pop('prepared_task', None)
        if actual_case != expected_case:
            raise ValueError('Study changed since retry preview of ' + left.case_id + '; preview again')
    return attempts
