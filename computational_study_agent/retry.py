"""Explicit, saved-Study retry contracts and deterministic scope compilation."""

from __future__ import annotations

from pyscf_agent.cas_solver import CAS_METHODS, changes_solver, request_method_name
from pyscf_agent.contracts import RuntimeSpec
from pyscf_agent.registry.defaults.task_input import CAS_SOLVER_SHORTHAND
from pyscf_agent.registry.platform import default_registry
from pyscf_agent.serialization import same_json

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Sequence

from .case_dependencies import live_dependencies
from .case_runs import run_binding
from .normalization import canonical_task_input, merge_task_inputs, project_task_input
from .schema import StudyCase, StudyPlan
from .study_state import load_checkpoint, result_revision
from .study_store import StudyStore
from .task_input import effective_solver_options

Document = dict[str, Any]
RETRY_ACTION_SCHEMA = 'pyscf-agent.retry-action.v1'
# A retry can change the numerical method/settings, never the Hamiltonian,
# geometry, scan design, identity, or shared resource policy.
REQUEST_FIELDS = {
    'runtime', 'solver', 'method', 'xc', 'active_space', 'post_cas',
    *CAS_SOLVER_SHORTHAND,
}


@dataclass(frozen=True)
class RetryAction:
    study_id: str
    case_ids: List[str]
    case_overrides: Dict[str, Dict[str, Any]]
    reason: str = ''
    include_dependents: bool = False
    schema: str = RETRY_ACTION_SCHEMA
    base_study_fingerprint: str | None = None

    @classmethod
    def from_dict(cls, payload: Document) -> RetryAction:
        if not isinstance(payload, dict):
            raise ValueError('RetryAction must be an object')
        if 'base_study_fingerprint' in payload and not isinstance(payload['base_study_fingerprint'], str):
            raise ValueError('Invalid base_study_fingerprint. Refresh the Study.')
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

    def to_dict(self) -> Document:
        return {key: value for key, value in asdict(self).items() if value is not None}


def retry_edits(before: Document, after: Document, *, for_run: bool = False) -> Document:
    """Compare effective fields so changing the spelling alone is not a retry."""
    before, after = canonical_task_input(before), canonical_task_input(after)
    edits: Document = {}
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
    # A new method can make the inherited solver inapplicable. Replaying the
    # edits drops it as well, but no edit can remove an unrelated field.
    removed = merge_task_inputs(before, _retry_patch(edits, before)).keys() - after.keys()
    if for_run and 'solver' in removed:
        # A round trip through another method can return to the implicit solver.
        # Record the absence only in the saved Run, never as a public edit.
        removed.remove('solver')
        edits['solver'] = None
    if removed:
        raise ValueError('Retry cannot remove fields: ' + ', '.join(sorted(removed)))
    return edits


def _retry_patch(overrides: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Expand all edits before alias resolution. No field can shadow a sibling by order."""
    patch = _expand_overrides(overrides, {})
    # A dotted edit changes just that leaf. CAS layers and a new solver inherit
    # options in merge_task_inputs, after checking aliases for conflicts.
    if (any(path.startswith('solver.') for path in overrides)
            and request_method_name(inputs) not in CAS_METHODS):
        domain = inputs.get('task_type', 'molecular')
        if not changes_solver(inputs, canonical_task_input(patch, task_type=domain), domain):
            patch = _expand_overrides(overrides, {'solver': copy.deepcopy(inputs.get('solver') or {})})
    return patch


def _expand_overrides(overrides: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for path, value in overrides.items():
        *parents, field = path.split('.')
        node = patch
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError('Cannot apply retry override: ' + path)
        node[field] = copy.deepcopy(value)
    return patch


def _preview_inputs(inputs: Document, edits: Document | None = None) -> Document:
    """Diff the same workflow settings used for pricing and execution."""
    if not inputs.get('solver') or not (inputs.get('workflow') or {}).get('module_config'):
        return inputs
    options = effective_solver_options(inputs)
    if edits:
        # Only explicit edits must win. A workflow may override inherited defaults.
        patch = _expand_overrides(edits, {})
        patch['method'] = inputs.get('method', {})
        requested = canonical_task_input(patch, task_type=inputs.get('task_type'))
        explicit = (requested.get('solver') or {}).get('options') or {}
        unbound = effective_solver_options({**inputs, 'workflow': {}}) if explicit else {}
        for key in explicit:
            if not same_json(unbound.get(key), options.get(key)):
                raise ValueError(f'Workflow overrides solver.options.{key}. Update the workflow before retrying.')
    return {**inputs, 'solver': {**inputs['solver'], 'options': options}}


def _apply_overrides(case: StudyCase, overrides: Document, changes: list[Document] | None) -> None:
    if not overrides:
        return
    inputs = case.inputs
    patch = _retry_patch(overrides, inputs)
    if changes is None and 'solver' in overrides:
        # Stored retry_edits contain the complete, unbound solver selection.
        # Merging it with the original solver would revive deleted options.
        inputs.pop('solver', None)
        if patch['solver'] is None:
            del patch['solver']
    updated = merge_task_inputs(inputs, patch, check_conflicts=True)
    case.request = project_task_input(updated, case.request, patch)
    if changes is None:
        return
    inputs = _preview_inputs(inputs)
    updated = _preview_inputs(updated, overrides)
    for root in dict.fromkeys((*updated, *inputs)):
        after = updated.get(root)
        before = inputs.get(root)
        if same_json(before, after):
            continue
        if root in ('runtime', 'method') and root not in overrides and isinstance(after, dict):
            for field, value in after.items():
                default = getattr(RuntimeSpec(), field, None) if root == 'runtime' else None
                old = (before or {}).get(field, default)
                if not same_json(old, value):
                    path = 'xc' if field == 'xc' and 'xc' in overrides else root + '.' + field
                    changes.append(dict(case_id=case.case_id, path=path, before=old, after=value))
        else:
            changes.append(dict(case_id=case.case_id, path=root, before=before, after=after))


def dependent_scope(cases: Sequence[StudyCase], selected: Collection[str]) -> set[str]:
    """Include every deferred consumer whose inputs can change when a donor reruns."""
    scope = set(selected)
    while True:
        expanded = scope | {case.case_id for case in cases if live_dependencies(case) & scope}
        if expanded == scope:
            return scope
        scope = expanded


def compile_retry(plan: StudyPlan, action: RetryAction) -> tuple[StudyPlan, list[Document], list[str]]:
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
    changes: list[Document] = []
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
        # Retry JSON edits must use the registered scalar type. Provider
        # validation owns option names, numerical ranges and compatibility.
        if plan.system_type == 'model_hamiltonian' and options:
            entry = default_registry().capability(name, namespace='model_hamiltonian.solver')
            fields = entry.metadata.get('solver_options', {}) if entry else {}
            old = canonical_task_input(before).get('solver', {}).get('options', {})
            for key, value in options.items():
                if key in old and same_json(old[key], value):
                    continue
                kind = fields.get(key, {}).get('type') if isinstance(fields, dict) else None
                types = {'integer': (int,), 'number': (int, float), 'boolean': (bool,)}
                if kind in types and type(value) not in types[kind]:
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


def current_retry_plan(
    plan: StudyPlan, state: Document, directory: Path, *, submitted: bool = False,
) -> tuple[StudyPlan, dict[str, StudyCase]]:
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


def _check_density_donor(case: StudyCase, resolved: StudyCase, state: Document) -> None:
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

        def reference_task(request: Document) -> Any:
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


def compile_saved_retry(
    plan: StudyPlan, action: RetryAction, state: Document, directory: Path,
) -> tuple[StudyPlan, list[Document], list[str], dict[str, Document]]:
    """Derive both the preview and worker input from the same saved revision."""
    from .case_dependencies import resolve_case_initial_state

    current, definitions = current_retry_plan(plan, state, directory)
    subset, changes, dependents = compile_retry(current, action)
    scope = {case.case_id for case in subset.cases}
    attempts: dict[str, Document] = {}
    for index, case in enumerate(subset.cases):
        base = definitions[case.case_id]
        attempts[case.case_id] = {
            'definition': copy.deepcopy(base.request),
            'overrides': retry_edits(base.request, case.request, for_run=True),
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


def preview_contexts(plan: StudyPlan, state: Document) -> list[Document]:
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


def retry_revision(state: dict[str, Any], case_ids: list[str]) -> str:
    """Only the results shown for this retry scope authorize the next run."""
    return result_revision({key: state['cases'].get(key, {}) for key in case_ids})


def validate_execution_guard(
    directory: Path, plan: StudyPlan, guard: Document, case_ids: Collection[str] | None,
) -> dict[str, Document]:
    """Called under the executor lock before any plan/checkpoint mutation."""
    action = RetryAction.from_dict(guard['action'])
    state = load_checkpoint(directory / 'study-state.json', action.study_id)
    if guard.get('result_revision') != retry_revision(state, guard['execution_case_ids']):
        raise ValueError('Study changed since retry preview. Refresh the selected results and preview again.')
    expected, _, _, attempts = compile_saved_retry(
        StudyPlan.from_dict(StudyStore(directory).load_plan(action.study_id)), action, state, directory,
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
