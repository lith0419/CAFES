from __future__ import annotations

import copy
import itertools
import json
import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, List

from pyscf_agent.contracts import DEFAULT_ANALYSIS, MethodSpec, SolverSpec, TaskSpec
from pyscf_agent.identifiers import make_run_id
from pyscf_agent.backend.system_input import resolve_geometry, validate_atom_format
from pyscf_agent.input_validation import integer, validate_dataclass_input
from pyscf_agent.backend.model_hamiltonian.solver import load_model_spec_from_file, normalize_model_spec
from pyscf_agent.backend.model_hamiltonian.lattice_resize import SIZE_AXES, resize_periodic_lattice
from pyscf_agent.backend.model_hamiltonian.operations import set_model_parameter
from pyscf_agent.registry import default_registry as default_platform_capability_registry
from pyscf_agent.registry.defaults.task_input import CAS_SOLVER_FIELDS
from pyscf_agent.registry.platform import task_input_fields
from pyscf_agent.registry.solvers import solver_policy, switch_solver
from pyscf_agent.workflow_modules import compile_study_workflow
from pyscf_agent.workflow_gates import compile_study_gates

from .capabilities import (
    StudyCapabilityView,
    default_study_capabilities,
    study_capability_snapshot,
)
from .costing import ensure_plan_cost_estimate, normalize_resource_policy
from .gates.runtime import validate_study_gate_runtime
from .module_runtime import validate_study_module_runtime
from .normalization import (
    CAS_METHODS,
    active_space_solver_contract_from_request,
    merge_task_inputs,
    canonical_task_input,
    model_solver_input,
    project_task_input,
    normalize_molecular_geometry_fields,
    normalize_study_mode,
    normalize_system_type,
    solver_contract,
    supported_study_modes,
)
from .schema import StudyCase, StudyPlan, StudySpec, observables_shape_issue
from .transformations import (
    apply_model_operations, resolve_templates,
    validate_model_parameter_updates,
)


def _as_study_spec(spec: Any) -> StudySpec:
    study_spec = spec if isinstance(spec, StudySpec) else StudySpec.from_input(spec)
    # Check raw inputs before static or adaptive planning adds diagnostic outputs.
    issue = observables_shape_issue(study_spec.observables)
    if issue:
        raise ValueError(issue[1])
    return study_spec


def _implicit_model_diagnostics(solver, options, inputs):
    policy = solver_policy(solver, 'model_hamiltonian')
    if not (policy and policy.uses_block2):
        return True
    from pyscf_agent.providers.block2.config import model_uses_su2
    from .task_input import effective_solver_options

    # Only add implicit diagnostics when the target can supply spin-resolved densities.
    return not model_uses_su2(effective_solver_options({
        'task_type': 'model_hamiltonian', 'solver': {'name': solver, 'options': options},
        'workflow': inputs.get('workflow') or {},
    }))


def _model_study_observables(observables, cases, registry):
    """Display direct solver metrics and only the diagnostics that were requested."""
    solvers = {case.model_spec['solver'] for case in cases}
    direct = {key for solver in solvers for key in registry.model_solver_results(solver)}
    values = [name if name in direct else registry.model_observable_output(name) or name
              for name in observables]
    diagnostics = 'strong_correlation_diagnostics'
    for case in cases:
        analysis = case.request.get('analysis')
        outputs = analysis.get('outputs') if isinstance(analysis, dict) else case.request.get('outputs')
        if isinstance(outputs, (str, list, tuple)) and diagnostics in outputs:
            values.append(diagnostics)
            break
    return list(dict.fromkeys(values))


def _include_molecular_outputs(inputs: Dict[str, Any], required: List[str]) -> None:
    """Preserve explicit case outputs and implicit defaults when they already suffice."""
    analysis = inputs.get('analysis', {})
    if not required or not isinstance(analysis, dict):
        return
    current = analysis.get('outputs')
    if isinstance(current, str):
        current = [current]
    if current is not None and not isinstance(current, (tuple, list)):
        return  # Leave invalid input for the task validator.
    outputs = list(current or DEFAULT_ANALYSIS)
    for output in required:
        if output not in outputs:
            outputs.append(output)
    if len(outputs) > len(current or DEFAULT_ANALYSIS):
        inputs['analysis'] = {**analysis, 'outputs': outputs}


def _molecular_solver(inputs: Dict[str, Any]) -> str:
    """Name the solver behind a case: its method, or the active-space solver of a CAS method."""
    method = inputs['method']['name']
    if method not in CAS_METHODS:
        return method
    try:
        name, _ = active_space_solver_contract_from_request(inputs)
    except ValueError:
        return ''  # Per-case validation reports the invalid contract with its input path.
    return name or 'fci'


def _required_outputs(
    domain: str, solvers: List[str], observables: List[str],
    registry: StudyCapabilityView, *, partial: bool = False,
) -> List[List[str]]:
    """Route task outputs after method selection, keeping display-only fields in the Study.

    A complete scan must surface requests unsupported by every case. A recovery
    subset can omit a quantity supplied by another case in the original scan.
    """
    catalog = registry.platform_registry
    required: List[List[str]] = [[] for _ in solvers]
    for name in observables:
        output = (registry.model_observable_output(name) if domain == 'model_hamiltonian' else None) or name
        item = catalog.observable(output, namespace=f'{domain}.observable')
        if not item or not item.planner_allowed or not item.requestable_output:
            continue
        supported = [item.supports_solver(solver) for solver in solvers]
        # A solver can report a metric directly, without the diagnostic output.
        reported = domain == 'model_hamiltonian' and any(
            name in registry.model_solver_results(solver) for solver in solvers
        )
        require_validation = not partial and not any(supported) and not reported
        for outputs, include in zip(required, supported):
            if include or require_validation:
                outputs.append(item.id)
    return required


def assign_molecular_outputs(
    requests: List[Dict[str, Any]], observables: List[str],
    registry: StudyCapabilityView | None = None, *, partial: bool = False,
) -> None:
    required = _required_outputs(
        'molecular', [_molecular_solver(request) for request in requests], observables,
        registry or default_study_capabilities(), partial=partial,
    )
    for request, outputs in zip(requests, required):
        _include_molecular_outputs(request, outputs)


def _include_model_outputs(task: Dict[str, Any], required: List[str]) -> None:
    """Add the Study requirements to the case's effective task outputs."""
    if not required:
        return
    analysis = task.setdefault('analysis', {})
    if not isinstance(analysis, dict):
        return  # Preserve malformed inputs for per-case TaskSpec validation.
    extra = analysis.get('outputs', [])
    if isinstance(extra, str):
        extra = [extra]
    if not isinstance(extra, (list, tuple)) or not all(isinstance(item, str) for item in extra):
        return
    analysis['outputs'] = list(dict.fromkeys([*required, *extra]))


def _cartesian_product(sweep: Dict[str, List[Any]]) -> Iterable[Dict[str, Any]]:
    if not sweep:
        yield {}
        return
    keys = list(sweep)
    value_lists = []
    for key in keys:
        values = sweep[key]
        if not isinstance(values, list) or not values:
            raise ValueError('Sweep parameter {0} must provide a non-empty list'.format(key))
        value_lists.append(values)
    for values in itertools.product(*value_lists):
        yield dict(zip(keys, values))


def _case_label(variables: Dict[str, Any]) -> str:
    if not variables:
        return 'base'
    return ', '.join('{0}={1}'.format(key, value) for key, value in variables.items())


def _case_design_variables(case_design: Dict[str, Any]) -> Dict[str, List[Any]]:
    variables = case_design.get('variables', {})
    if not isinstance(variables, dict):
        raise ValueError('case_design.variables must be an object')
    return copy.deepcopy(variables)


def _case_design_template(case_design: Dict[str, Any]) -> Dict[str, Any]:
    template = case_design.get('template', {})
    if template is None:
        template = {}
    if not isinstance(template, dict):
        raise ValueError('case_design.template must be an object')
    return template


def _case_design_overrides(case_design: Dict[str, Any]) -> List[Dict[str, Any]]:
    overrides = case_design.get('overrides', [])
    if overrides is None:
        return []
    if not isinstance(overrides, list):
        raise ValueError('case_design.overrides must be a list')
    normalized = []
    for item in overrides:
        if not isinstance(item, dict):
            raise ValueError('Each case_design override must be an object')
        selector = item.get('selector')
        if not isinstance(selector, dict) or not selector:
            raise ValueError('Each case_design override requires a non-empty selector object')
        normalized.append(copy.deepcopy(item))
    return normalized


def _same_case_value(actual: Any, candidate: Any) -> bool:
    if isinstance(actual, bool) or isinstance(candidate, bool):
        return actual is candidate
    if all(isinstance(value, (int, float)) for value in (actual, candidate)):
        return math.isclose(float(actual), float(candidate), rel_tol=1e-10, abs_tol=1e-12)
    return actual == candidate


def _selector_values(expected: Any) -> List[Any]:
    return expected if isinstance(expected, list) else [expected]


def _case_design_selector_matches(selector: Dict[str, Any], variables: Dict[str, Any]) -> bool:
    return all(
        name in variables and any(_same_case_value(variables[name], value) for value in _selector_values(expected))
        for name, expected in selector.items()
    )


def _check_override_selectors(case_design: Dict[str, Any], cases: List[StudyCase]) -> None:
    """An override that selects nothing would leave its cases on the base settings."""
    for index, override in enumerate(_case_design_overrides(case_design)):
        selector = override['selector']
        path = 'case_design.overrides[{0}].selector'.format(index)
        for name, expected in selector.items():
            for value in _selector_values(expected):
                if not any(name in case.variables and _same_case_value(case.variables[name], value) for case in cases):
                    raise ValueError('{0}: no planned case has {1}={2}'.format(path, name, value))
        if not any(_case_design_selector_matches(selector, case.variables) for case in cases):
            raise ValueError('{0}: no planned case matches {1}'.format(path, selector))


def _check_grid_bindings(case_design: Dict[str, Any], used_variables: set[str], hint: str) -> None:
    """A grid coordinate that changes no input would label identical calculations differently."""
    if not case_design or _case_design_mode(case_design) != 'grid':
        return
    unbound = set(_case_design_variables(case_design)) - used_variables
    if unbound:
        raise ValueError('Unbound grid variables: {0}. {1}'.format(', '.join(sorted(unbound)), hint))


def _matching_case_design_overrides(case_design: Dict[str, Any], variables: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        override
        for override in _case_design_overrides(case_design)
        if _case_design_selector_matches(override['selector'], variables)
    ]


def _case_design_mode(case_design: Dict[str, Any]) -> str:
    mode = str(case_design.get('mode') or 'grid').strip().lower()
    if mode not in ('grid', 'cases'):
        raise ValueError('Unsupported case_design mode: {0}'.format(mode))
    return mode


def _explicit_case_items(case_design: Dict[str, Any]) -> List[Dict[str, Any]]:
    cases = case_design.get('cases', [])
    if not isinstance(cases, list) or not cases:
        raise ValueError('case_design.cases must be a non-empty list when mode="cases"')
    normalized_cases = []
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError('Each case_design.cases item must be an object')
        normalized_cases.append(copy.deepcopy(item))
    return normalized_cases


def _case_design_case_items(case_design: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    mode = _case_design_mode(case_design)
    if mode == 'grid':
        for variables in _cartesian_product(_case_design_variables(case_design)):
            yield {'variables': variables}
        return
    for item in _explicit_case_items(case_design):
        variables = item.get('variables') if isinstance(item.get('variables'), dict) else {}
        yield {
            'variables': copy.deepcopy(variables),
            'label': item.get('label'),
            'operations': copy.deepcopy(item.get('operations') or []),
            'request_updates': copy.deepcopy(item.get('request_updates') or {}),
        }


def _case_design_operations(
    case_design: Dict[str, Any],
    case_item: Dict[str, Any],
    *,
    used_variables: set[str] | None = None,
) -> List[Dict[str, Any]]:
    variables = case_item.get('variables') or {}
    template = _case_design_template(case_design)
    operations = template.get('operations', [])
    if not isinstance(operations, list):
        raise ValueError('case_design.template.operations must be a list')
    case_operations = case_item.get('operations', [])
    if not isinstance(case_operations, list):
        raise ValueError('case_design.cases[].operations must be a list')
    override_operations: List[Dict[str, Any]] = []
    for override in _matching_case_design_overrides(case_design, variables):
        extra_operations = override.get('operations', [])
        if extra_operations is None:
            extra_operations = []
        if not isinstance(extra_operations, list):
            raise ValueError('case_design.overrides[].operations must be a list')
        override_operations.extend(extra_operations)
        if extra_operations and used_variables is not None:
            used_variables.update(override['selector'])
    return resolve_templates(
        operations + case_operations + override_operations, variables, used_variables=used_variables,
    )


def _merge_model_inputs(*layers: Dict[str, Any], dropped: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Only the operation engine may change the planned Hamiltonian."""
    for layer in layers:
        for key in ('model_hamiltonian', 'model_hamiltonian_input_file'):
            if key in layer:
                raise ValueError(
                    f'{key} cannot replace the planned Hamiltonian. '
                    'Use base_model_spec or base_model_input_file and case operations.'
                )
    return merge_task_inputs(*layers, check_conflicts=True, task_type='model_hamiltonian', dropped=dropped)


def _case_design_inputs(
    case_design: Dict[str, Any],
    case_item: Dict[str, Any],
    *,
    base_task: Dict[str, Any] | None = None,
    used_variables: set[str] | None = None,
    dropped: Dict[str, Any] | None = None,
):
    variables = case_item.get('variables') or {}
    dropped = {} if dropped is None else dropped
    template = _case_design_template(case_design)
    updates = template.get('request_updates', {})
    if updates is None:
        updates = {}
    if not isinstance(updates, dict):
        raise ValueError('case_design.template.request_updates must be an object')
    case_updates = case_item.get('request_updates', {})
    if case_updates is None:
        case_updates = {}
    if not isinstance(case_updates, dict):
        raise ValueError('case_design.cases[].request_updates must be an object')
    layers = [updates, case_updates]
    for override in _matching_case_design_overrides(case_design, variables):
        override_updates = override.get('request_updates', {})
        if override_updates is None:
            override_updates = {}
        if not isinstance(override_updates, dict):
            raise ValueError('case_design.overrides[].request_updates must be an object')
        layers.append(override_updates)
        if override_updates and used_variables is not None:
            used_variables.update(override['selector'])
    if base_task is not None:
        layers.insert(0, base_task)
    # A variable can supply an entire section (e.g. a solver with options).
    # Resolve those shapes first. For ordinary fields track only references
    # that survive the overrides, so a shadowed coordinate stays unbound.
    sections = {field.name for field in fields(TaskSpec)} | {'localization_method'}
    layers = [dict(layer) for layer in layers]
    for layer in layers:
        for key in sections.intersection(layer):
            if isinstance(layer[key], str) and '$' in layer[key]:
                references = set()
                value = resolve_templates(layer[key], variables, used_variables=references)
                if key in ('method', 'solver') and isinstance(value, str):
                    # The name can still be shadowed. Resolve it after merging,
                    # exactly like a nested name in the same section.
                    continue
                layer[key] = value
                if used_variables is not None:
                    used_variables.update(references)
    def merge(values, dropped):
        if base_task is None:
            return _merge_model_inputs(*values, dropped=dropped)
        return merge_task_inputs(*values, check_conflicts=True, dropped=dropped)

    # The first merge finds the references which survive. Method and solver
    # names must be known before the second one can fit inherited options.
    resolved = resolve_templates(merge(layers, None), variables, used_variables=used_variables)
    named = [_resolve_selections(layer, variables) for layer in layers]
    if named != layers:
        resolved = resolve_templates(merge(named, dropped), variables)
    else:
        merge(layers, dropped)
    return canonical_task_input(resolved, task_type='model_hamiltonian' if base_task is None else 'molecular'), layers


def _resolve_selections(layer: Dict[str, Any], variables: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve the template names that choose a method or solver."""
    layer = copy.deepcopy(layer)
    for section, key in (('method', 'name'), *((owner, field) for owner, field, _ in CAS_SOLVER_FIELDS)):
        entry = layer.get(section) if section else layer
        owner, field = (entry, key) if isinstance(entry, dict) else (layer, section)
        if isinstance(owner.get(field), str) and '$' in owner[field]:
            owner[field] = resolve_templates(owner[field], variables)
    return layer


def _case_design_label(case_item: Dict[str, Any]) -> str:
    label = case_item.get('label')
    if isinstance(label, str) and label.strip():
        return label.strip()
    return _case_label(case_item.get('variables') or {})


def _validate_molecular_case(request: Dict[str, Any], registry: StudyCapabilityView) -> None:
    # Validate before the diagnostic probe can replace the method object.
    method_fields = validate_dataclass_input(request.get('method', {}), MethodSpec, 'task_spec.method')
    method = registry.canonical_molecular_method(method_fields.get('name') or 'hf')
    if not method:
        raise ValueError(registry.unsupported_method_message(method_fields.get('name')))
    request['method'] = {**method_fields, 'name': method}
    atom, unit = resolve_geometry(request)
    atom_error = validate_atom_format(atom)
    if atom_error:
        entry = (atom_error.get('details') or {}).get('entry')
        raise ValueError(atom_error['message'] + (' Entry: {0}'.format(entry) if entry else ''))
    system = request['system']
    if 'unit' in system:
        system['unit'] = unit
    system['atom'] = atom
    if method == 'dft' and not method_fields.get('xc'):
        raise ValueError('DFT study cases require an xc functional')


def _record_input_names(resolutions, case_id, inputs, layers, variables):
    """Group only effective name changes, never a shadowed base name or a default."""
    if resolutions is None:
        return
    for path in ('method.name', 'solver.name', 'active_space.target_method', 'active_space.target_solver'):
        section, _, field = path.partition('.')
        entry = inputs.get(section)
        resolved = entry.get(field) if isinstance(entry, dict) else None
        if not isinstance(resolved, str):
            continue
        fields = ((section, field, ''),)
        if path == 'solver.name' and inputs.get('method', {}).get('name') in CAS_METHODS:
            fields = CAS_SOLVER_FIELDS
        for layer in reversed(layers):
            for owner, key, _ in fields:
                entry = layer.get(owner) if owner else layer
                source = entry.get(key) if isinstance(entry, dict) else entry if key == 'name' else None
                if not isinstance(source, str):
                    continue
                if '$' in source:
                    source = resolve_templates(source, variables)
                if isinstance(source, str) and source != resolved:
                    spelling = f'{owner}.{key}' if owner else key
                    resolutions.setdefault((spelling, source, resolved), []).append(case_id)
                break
            else:
                continue
            break


def _record_dropped_options(resolutions, case_id, dropped):
    """Show the inherited settings that the case's solver cannot use."""
    if resolutions is None:
        return
    for name, value in sorted(dropped.items()):
        supplied = value if isinstance(value, str) else json.dumps(value)
        resolutions.setdefault((f'solver.options.{name}', supplied, None), []).append(case_id)


def _molecular_cases(spec: StudySpec, registry: StudyCapabilityView, resolutions=None) -> List[StudyCase]:
    base_task = copy.deepcopy(spec.base_task)
    if spec.workflow:
        base_task['workflow'] = copy.deepcopy(spec.workflow)
    normalize_molecular_geometry_fields(base_task)
    base_task['task_type'] = 'molecular'
    input_fields = set(task_input_fields())
    prepared = []
    grid_bindings: set[str] = set()
    case_items = _case_design_case_items(spec.case_design) if spec.case_design else ({'variables': variables} for variables in _cartesian_product(spec.sweep))
    for case_item in case_items:
        variables = case_item.get('variables') or {}
        used_variables: set[str] = set()
        dropped: Dict[str, Any] = {}
        if spec.case_design:
            inputs, layers = _case_design_inputs(
                spec.case_design, case_item, base_task=base_task, used_variables=grid_bindings, dropped=dropped,
            )
        else:
            resolved = resolve_templates(base_task, variables, used_variables=used_variables)
            updates = {}
            for name, value in variables.items():
                if name in input_fields:
                    updates[name] = value
                elif name not in used_variables:
                    raise ValueError(
                        'Molecular sweep variable {0!r} is neither a registered task input '
                        'nor referenced by a base_task template. Bind scan coordinates in '
                        'atom (for example "N 0 0 0; N 0 0 $bond_length").'.format(name)
                    )
            layers = [resolved, updates]
            inputs = merge_task_inputs(*layers, check_conflicts=True, dropped=dropped)
        normalize_molecular_geometry_fields(inputs.get('system'))
        _validate_molecular_case(inputs, registry)
        prepared.append((case_item, variables, inputs, layers, dropped))
    if normalize_study_mode(spec.study_mode) == 'static':
        assign_molecular_outputs([item[2] for item in prepared], spec.observables or [], registry)
    cases = []
    for index, (case_item, variables, inputs, layers, dropped) in enumerate(prepared, start=1):
        case_id = 'case-{0:04d}'.format(index)
        _record_input_names(resolutions, case_id, inputs, layers, variables)
        _record_dropped_options(resolutions, case_id, dropped)
        cases.append(StudyCase.from_inputs(
            case_id=case_id,
            label=_case_design_label(case_item),
            inputs=inputs,
            request=project_task_input(inputs, *layers),
            variables=copy.deepcopy(variables),
            operations=[],
        ))
    _check_grid_bindings(
        spec.case_design, grid_bindings,
        'Reference each coordinate in the base task, request template or a matching override.',
    )
    return cases


def load_study_model(spec: StudySpec) -> Dict[str, Any]:
    """Read the selected model before any single-task solver defaults are applied."""
    if spec.base_model_input_file:
        return load_model_spec_from_file(spec.base_model_input_file)
    if spec.base_model_spec and isinstance(spec.base_model_spec, dict):
        return spec.base_model_spec
    raise ValueError('Model Hamiltonian studies require base_model_spec or base_model_input_file')


def _load_base_model_spec(spec: StudySpec) -> Dict[str, Any]:
    """Normalize a selected template for frozen grids and reciprocal-space scans."""
    return normalize_model_spec(load_study_model(spec))


def _validate_model_sweep(sweep: Dict[str, List[Any]], registry: StudyCapabilityView) -> None:
    for parameter in sweep:
        if parameter == 'solver':
            continue
        if not registry.supports_model_parameter(parameter):
            raise ValueError('Unsupported model Hamiltonian sweep parameter: {0}'.format(parameter))


def _effective_grid_request(case: StudyCase) -> Dict[str, Any]:
    # A later site or bond edit can supersede a global assignment. The solver
    # reads the final coefficients, while globals retains the earlier value.
    inputs = case.inputs
    model = inputs.get('model_hamiltonian')
    if not isinstance(model, dict) or not isinstance(model.get('spec'), dict):
        return inputs
    spec = {k: v for k, v in model['spec'].items() if k != 'globals'}
    return {**inputs, 'model_hamiltonian': {**model, 'spec': spec}}


def _check_grid_effects(case_design: Dict[str, Any], cases: List[StudyCase]) -> None:
    """Whole-section templates and selectors can be bound but fully overwritten."""
    from .grid.refinement import key

    for axis, values in _case_design_variables(case_design).items():
        if len(values) < 2:
            continue
        # Hold all other axes fixed. A single effective variation suffices,
        # so local overrides and coincident points remain valid.
        anchors: Dict[str, StudyCase] = {}
        operations_vary = False
        for case in cases:
            fixed = {k: v for k, v in case.variables.items() if k != axis}
            anchor = anchors.setdefault(key(fixed), case)
            if anchor is case:
                continue
            if _effective_grid_request(anchor) != _effective_grid_request(case):
                break
            if anchor.operations != case.operations:
                operations_vary = True
        else:
            if operations_vary:
                raise ValueError(
                    'Grid variable {0} changes operations but never changes the final request. '
                    'Check for overwritten parameters or use explicit cases for repeated inputs.'.format(axis)
                )
            raise ValueError(
                f'Unbound grid variables: {axis}. This axis never changes the final request. '
                'Check for overwritten settings or use explicit cases for repeated inputs.'
            )


def _model_solver_contract(value: Any, path: str = 'solver') -> SolverSpec:
    # solver_contract extracts only name and options. Validate the envelope
    # before that conversion can hide a misspelled field or malformed options.
    if isinstance(value, dict):
        validate_dataclass_input(value, SolverSpec, path)
        if 'name' in value and not isinstance(value['name'], str):
            raise ValueError(f'{path}.name must be a string')
    elif value is not None and not isinstance(value, str):
        raise ValueError(f'{path} must be a name or an object')
    return SolverSpec(*solver_contract(value))


class MissingModelSolver(ValueError):
    """A Study requires an explicit choice, including one supplied by a solver sweep."""


def study_model_solvers(
    spec: StudySpec, model: Dict[str, Any], *, policy_solver: str = '',
) -> tuple[SolverSpec, SolverSpec]:
    """Resolve the model and task choices once, before expanding the cases."""
    if not isinstance(spec.base_task, dict):
        raise ValueError('base_task must be an object')
    path = 'base_model_input_file' if spec.base_model_input_file else 'base_model_spec'
    embedded = _model_solver_contract(model.get('solver'), path + '.solver')
    selected = _model_solver_contract(model_solver_input(spec.base_task, policy_solver or embedded.name))
    sweep = spec.sweep if not spec.case_design and isinstance(spec.sweep, dict) else {}
    if not selected.name and not sweep.get('solver'):
        raise MissingModelSolver(
            'Model Hamiltonian studies require an explicit solver. Recommended: fci for small exact '
            'benchmarks, block2_dmrg or dmet for supported larger correlated models, ccsd/ccsd_t for '
            'approximate correlated comparisons, or mp2 when explicitly requested.'
        )
    return embedded, selected


@dataclass(frozen=True)
class _ModelCase:
    """Resolved Hamiltonian and authoring context, before cross-case output selection."""

    item: Dict[str, Any]
    model: Dict[str, Any]
    options: Dict[str, Any]
    source_solver: Any
    updates: Dict[str, Any]
    layers: List[Dict[str, Any]]
    operations: List[Dict[str, Any]]
    dropped: Dict[str, Any]


def _model_cases(
    spec: StudySpec,
    registry: StudyCapabilityView,
    *,
    resolutions=None,
    reciprocal_template: Dict[str, Any] | None = None,
) -> List[StudyCase]:
    if not spec.case_design:
        _validate_model_sweep(spec.sweep, registry)
    source = reciprocal_template if reciprocal_template is not None else load_study_model(spec)
    embedded, selected = study_model_solvers(spec, source)
    base_model_spec = normalize_model_spec(source) if reciprocal_template is None else source
    default_solver = registry.canonical_model_solver(selected.name) or selected.name
    prepared = []
    is_grid = bool(spec.case_design) and _case_design_mode(spec.case_design) == 'grid'
    grid_bindings = set(SIZE_AXES)
    if spec.case_design:
        case_items = _case_design_case_items(spec.case_design)
    else:
        case_items = ({'variables': variables} for variables in _cartesian_product(spec.sweep))
    for index, case_item in enumerate(case_items, start=1):
        variables = case_item.get('variables') or {}
        model_spec = copy.deepcopy(base_model_spec)
        sizes = {axis: variables[axis] for axis in SIZE_AXES if axis in variables}
        if sizes and reciprocal_template is None:
            model_spec = resize_periodic_lattice(model_spec, sizes)
        operations: List[Dict[str, Any]] = []
        updates, layers = {}, []
        dropped: Dict[str, Any] = {}
        if spec.case_design:
            operations = _case_design_operations(spec.case_design, case_item, used_variables=grid_bindings)
            updates, layers = _case_design_inputs(
                spec.case_design, case_item, used_variables=grid_bindings, dropped=dropped,
            )
            if operations or not sizes:
                model_spec = apply_model_operations(
                    model_spec, operations, path='cases[{0}].operations'.format(index - 1),
                )
        else:
            # The spin sector is defined for the electron count of this case.
            for parameter, value in sorted(
                variables.items(), key=lambda item: item[0] == 'spin_multiplicity',
            ):
                if parameter == 'solver' or parameter in SIZE_AXES:
                    continue
                set_model_parameter(model_spec, parameter, value)
        operation_solver = next((
            op.get('solver') or op.get('value') for op in reversed(operations)
            if str(op.get('op') or op.get('operation')).strip() == 'change_solver'
        ), None)
        source_solver = variables.get('solver') or operation_solver or selected.name
        choice = _model_solver_contract(model_solver_input(updates, source_solver))
        solver = registry.canonical_model_solver(choice.name)
        if not solver:
            if choice.name:
                raise ValueError(registry.unsupported_solver_message(choice.name))
            raise ValueError('Model Hamiltonian study case requires an explicit solver')
        # Both the model file and the task can supply settings for this case.
        solver_options = {}
        for layer in (embedded, selected):
            if layer.options:
                adopted, unused = switch_solver(
                    {'name': layer.name, 'options': layer.options}, solver, domain='model_hamiltonian',
                )
                solver_options.update(adopted.get('options', {}))
                dropped.update(unused)
        solver_options.update(choice.options)
        for key in solver_options:
            dropped.pop(key, None)
        if is_grid and 'solver' in variables:
            axis = _model_solver_contract(variables['solver'])
            if (registry.canonical_model_solver(axis.name) != solver
                    or any(solver_options.get(k) != v for k, v in axis.options.items())):
                raise ValueError(
                    'Grid solver {0!r} conflicts with the resolved solver in case {1}. '
                    'Remove the conflicting solver override.'.format(variables['solver'], index)
                )
            grid_bindings.add('solver')
        # The model carries the solver name. Options belong to the task's solver payload.
        model_spec['solver'] = solver
        if sizes and solver == 'dmet' and solver_options.get('impurity_shape'):
            shape = solver_options['impurity_shape']
            if isinstance(shape, str):
                shape = shape.lower().replace('x', ',').replace(' ', ',').split(',')
                shape = [value for value in shape if value]
            shape = [integer(value, 'impurity_shape') for value in shape]
            lengths = model_spec['primitive_cell']['repetitions']
            if len(shape) != 2 or any(n <= 0 or length % n for length, n in zip(lengths, shape)):
                raise ValueError('Lx/Ly must be divisible by the fixed DMET impurity_shape; partial fragments are not allowed in size scans')
        prepared.append(_ModelCase(
            item=case_item, model=model_spec, options=solver_options, source_solver=source_solver,
            updates=updates, layers=layers, operations=operations, dropped=dropped,
        ))

    # Resolve the whole scan before deciding if an observable is impossible.
    solvers = [case.model['solver'] for case in prepared]
    required = _required_outputs('model_hamiltonian', solvers, list(spec.observables or ['energy']), registry)
    cases = []
    diagnostics = registry.platform_registry.observable(
        'strong_correlation_diagnostics', namespace='model_hamiltonian.observable',
    )
    for index, (case, outputs) in enumerate(zip(prepared, required), 1):
        solver = case.model['solver']
        variables = case.item.get('variables') or {}
        base = _merge_model_inputs(spec.base_task)
        # Once the case changes its solver, a matching base method is an
        # overridden shorthand. Keep independent fields such as restricted.
        if solver != default_solver and isinstance(base.get('method'), dict):
            if base['method'].get('name') == default_solver:
                base['method'].pop('name')
        if spec.workflow:
            base['workflow'] = spec.workflow
        inputs = _merge_model_inputs(base, case.updates)
        # A case can replace base extras and implicit diagnostics, but cannot
        # remove a comparison explicitly requested across the Study.
        analysis = case.updates.get('analysis')
        if isinstance(analysis, dict) and 'outputs' in analysis:
            if spec.observables:
                _include_model_outputs(inputs, outputs)
        else:
            if (diagnostics and diagnostics.supports_solver(solver)
                    and _implicit_model_diagnostics(solver, case.options, inputs)):
                outputs.append(diagnostics.id)
            _include_model_outputs(inputs, outputs or ['energy'])
        if 'task_type' in inputs and normalize_system_type(inputs['task_type']) != 'model_hamiltonian':
            raise ValueError('task_type must be model_hamiltonian for a model Study')
        inputs['task_type'] = 'model_hamiltonian'
        inputs['model_hamiltonian'] = {'spec': case.model}
        inputs['solver'] = {'name': solver}
        if case.options:
            inputs['solver']['options'] = case.options
        case_id = 'case-{0:04d}'.format(index)
        _record_input_names(resolutions, case_id, inputs, [{'solver': case.source_solver}, *case.layers], variables)
        _record_dropped_options(resolutions, case_id, case.dropped)
        cases.append(StudyCase.from_inputs(
            case_id=case_id,
            label=_case_design_label(case.item),
            inputs=inputs,
            request=project_task_input(inputs, spec.base_task, {'analysis': inputs.get('analysis')}, *case.layers, {'solver': solver}),
            variables=copy.deepcopy(variables),
            operations=copy.deepcopy(case.operations),
            model_spec=case.model,
        ))
    _check_grid_bindings(
        spec.case_design, grid_bindings,
        'Use each one in an operation, for example {"op": "set_global_parameter", "parameter": "V", "value": "$V"}, '
        'in a request template or in a matching override.',
    )
    return cases


def _lattice_size_cases(study_spec: StudySpec, registry: StudyCapabilityView, policy: Dict[str, Any], resolutions):
    from . import lattice_size_convergence as size_check

    model_template = _load_base_model_spec(study_spec)
    policy = size_check.with_model_points(policy, model_template)
    repetitions = (model_template.get('primitive_cell') or {}).get('repetitions')
    # Solve on reciprocal meshes while storing the finite stencil once at a
    # small auditable size in each TaskSpec. Large real-space graphs are not
    # part of this KUHF computational contract.
    if isinstance(repetitions, list) and len(repetitions) == 2 and max(repetitions) > 4:
        template_size = {axis: min(size, 4) for axis, size in zip(SIZE_AXES, repetitions)}
        model_template = resize_periodic_lattice(model_template, template_size)
    case_spec = copy.copy(study_spec)
    options = _model_solver_contract(study_spec.base_task.get('solver')).options
    case_spec.base_task = {**study_spec.base_task, 'solver': size_check.SOLVER_ID}
    case_spec.case_design = size_check.case_design(policy, options)
    return _model_cases(case_spec, registry, resolutions=resolutions, reciprocal_template=model_template), policy


def build_study_plan(spec: Any, registry: StudyCapabilityView = None) -> StudyPlan:
    study_spec = _as_study_spec(spec)
    capability_registry = registry or default_study_capabilities()
    if study_spec.system_type == 'model_hamiltonian':
        validate_model_parameter_updates(study_spec.case_design)
    from computational_study_agent.grid.refinement import normalize_policy, prepare_source, validate_source
    from . import lattice_size_convergence as size_check
    grid_policy = normalize_policy(study_spec.grid_refinement)
    validate_source(study_spec, grid_policy)
    size_policy = size_check.normalize_policy(study_spec.lattice_size_convergence)
    size_check.validate_source(study_spec, size_policy)
    system_type = normalize_system_type(study_spec.system_type)
    workflow_mode = normalize_study_mode(study_spec.study_mode)
    if workflow_mode not in supported_study_modes(system_type):
        raise ValueError(
            'Model Hamiltonian studies support static scans only; choose an explicit solver for the planned cases.'
        )
    resolutions = {}
    if size_policy:
        cases, size_policy = _lattice_size_cases(study_spec, capability_registry, size_policy, resolutions)
    elif system_type == 'molecular':
        cases = _molecular_cases(study_spec, capability_registry, resolutions)
    elif system_type == 'model_hamiltonian':
        cases = _model_cases(study_spec, capability_registry, resolutions=resolutions)
    else:
        raise ValueError('Unsupported study system_type: {0}'.format(study_spec.system_type))
    if not cases:
        raise ValueError('Study plan contains no cases')
    if study_spec.case_design and not size_policy:
        _check_override_selectors(study_spec.case_design, cases)
        if _case_design_mode(study_spec.case_design) == 'grid':
            _check_grid_effects(study_spec.case_design, cases)
    resource_policy = normalize_resource_policy(study_spec.resource_policy)
    platform_registry = default_platform_capability_registry()
    workflow_configuration = compile_study_workflow(
        study_spec.to_dict(),
        platform_registry.modules_for_template('study.template.' + workflow_mode),
        study_mode=workflow_mode,
    )
    validate_study_module_runtime(workflow_configuration.to_dict())
    gate_configuration = compile_study_gates(
        study_spec.to_dict(),
        platform_registry.gates_for(scope='study'),
    )
    validate_study_gate_runtime(gate_configuration.to_dict())
    workflow_payload = workflow_configuration.to_dict()
    workflow_payload['gate_configuration'] = gate_configuration.to_dict()
    workflow_provenance = copy.deepcopy(workflow_configuration.provenance)
    if size_policy:
        workflow_provenance['lattice_size_convergence'] = copy.deepcopy(size_policy)
    observables = list(study_spec.observables or ['energy'])
    if system_type == 'model_hamiltonian':
        observables = _model_study_observables(observables, cases, capability_registry)
    plan = StudyPlan(
        study_id=make_run_id(),
        name=study_spec.name,
        objective=study_spec.objective,
        system_type=system_type,
        cases=cases,
        input_resolutions=[
            {'field': path, 'supplied': supplied, 'resolved': resolved, 'case_ids': case_ids}
            for (path, supplied, resolved), case_ids in resolutions.items()
        ],
        observables=observables,
        comparison=copy.deepcopy(study_spec.comparison),
        capability_snapshot=study_capability_snapshot(capability_registry),
        resource_policy=resource_policy,
        grid_refinement=grid_policy,
        grid_refinement_source=prepare_source(study_spec, grid_policy) if grid_policy else {},
        workflow_configuration=workflow_payload,
        workflow_provenance=workflow_provenance,
        lattice_size_convergence=size_policy,
        gate_configuration=gate_configuration.to_dict(),
        gate_provenance=copy.deepcopy(gate_configuration.provenance),
    )
    ensure_plan_cost_estimate(plan)
    return plan
