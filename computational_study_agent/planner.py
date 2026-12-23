from __future__ import annotations

import copy
import itertools
import math
from typing import Any, Dict, Iterable, List

from pyscf_agent.identifiers import make_run_id
from pyscf_agent.backend.system_input import resolve_geometry, validate_atom_format
from pyscf_agent.input_validation import integer
from pyscf_agent.backend.model_hamiltonian.solver import load_model_spec_from_file, normalize_model_spec
from pyscf_agent.backend.model_hamiltonian.lattice_resize import SIZE_AXES, resize_periodic_lattice
from pyscf_agent.backend.model_hamiltonian.operations import set_model_parameter
from pyscf_agent.registry import default_registry as default_platform_capability_registry
from pyscf_agent.registry.platform import task_input_fields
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
    normalize_molecular_geometry_fields,
    normalize_study_mode,
    normalize_system_type,
    solver_contract,
    solver_payload,
    supported_study_modes,
)
from .schema import StudyCase, StudyPlan, StudySpec, observables_shape_issue
from .transformations import (
    apply_model_operations, resolve_templates,
    validate_model_parameter_updates,
)


def _as_study_spec(spec: Any) -> StudySpec:
    study_spec = spec if isinstance(spec, StudySpec) else StudySpec.from_dict(spec)
    # Check raw inputs before static or adaptive planning adds diagnostic outputs.
    issue = observables_shape_issue(study_spec.observables)
    if issue:
        raise ValueError(issue[1])
    return study_spec


def _model_study_observables(observables: Any, registry: StudyCapabilityView) -> List[str]:
    """Resolve derived metrics and include the common model diagnostic bundle."""
    values = [registry.model_observable_output(value) or value for value in (observables or ['energy'])]
    if 'strong_correlation_diagnostics' not in values:
        values.append('strong_correlation_diagnostics')
    return list(dict.fromkeys(values))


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


def _case_design_request_updates(
    case_design: Dict[str, Any],
    case_item: Dict[str, Any],
    *,
    base_task: Dict[str, Any] | None = None,
    used_variables: set[str] | None = None,
) -> Dict[str, Any]:
    variables = case_item.get('variables') or {}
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
    merged = {**updates, **case_updates}
    for override in _matching_case_design_overrides(case_design, variables):
        override_updates = override.get('request_updates', {})
        if override_updates is None:
            override_updates = {}
        if not isinstance(override_updates, dict):
            raise ValueError('case_design.overrides[].request_updates must be an object')
        merged.update(override_updates)
        if override_updates and used_variables is not None:
            used_variables.update(override['selector'])
    if base_task is not None:
        normalize_molecular_geometry_fields(merged)
        merged = {**base_task, **merged}
    return resolve_templates(merged, variables, used_variables=used_variables)


def _case_design_label(case_item: Dict[str, Any]) -> str:
    label = case_item.get('label')
    if isinstance(label, str) and label.strip():
        return label.strip()
    return _case_label(case_item.get('variables') or {})


def _validate_molecular_case(request: Dict[str, Any], registry: StudyCapabilityView) -> None:
    method = registry.canonical_molecular_method(request.get('method') or 'hf')
    if not method:
        raise ValueError('Unsupported molecular method in study case: {0}'.format(request.get('method') or 'hf'))
    request['method'] = method
    atom, unit = resolve_geometry(request)
    atom_error = validate_atom_format(atom)
    if atom_error:
        entry = (atom_error.get('details') or {}).get('entry')
        raise ValueError(atom_error['message'] + (' Entry: {0}'.format(entry) if entry else ''))
    # Keep the public request shape while recording the same geometry and
    # units that the task builder will hand to PySCF.
    for fields in (request, request.get('system', {})):
        if 'unit' in fields:
            fields['unit'] = unit
        if 'atom' in fields:
            fields['atom'] = atom
    if method == 'dft' and not request.get('xc'):
        raise ValueError('DFT study cases require an xc functional')


def _molecular_cases(spec: StudySpec, registry: StudyCapabilityView) -> List[StudyCase]:
    base_task = copy.deepcopy(spec.base_task)
    if spec.workflow:
        base_task['workflow'] = copy.deepcopy(spec.workflow)
    normalize_molecular_geometry_fields(base_task)
    base_task['task_type'] = 'molecular'
    input_fields = set(task_input_fields())
    cases = []
    grid_bindings: set[str] = set()
    case_items = _case_design_case_items(spec.case_design) if spec.case_design else ({'variables': variables} for variables in _cartesian_product(spec.sweep))
    for index, case_item in enumerate(case_items, start=1):
        variables = case_item.get('variables') or {}
        used_variables: set[str] = set()
        if spec.case_design:
            request = _case_design_request_updates(
                spec.case_design, case_item, base_task=base_task, used_variables=grid_bindings,
            )
        else:
            request = resolve_templates(base_task, variables, used_variables=used_variables)
            for name, value in variables.items():
                if name in input_fields:
                    request[name] = copy.deepcopy(value)
                elif name not in used_variables:
                    raise ValueError(
                        'Molecular sweep variable {0!r} is neither a registered task input '
                        'nor referenced by a base_task template. Bind scan coordinates in '
                        'atom (for example "N 0 0 0; N 0 0 $bond_length").'.format(name)
                    )
        normalize_molecular_geometry_fields(request)
        _validate_molecular_case(request, registry)
        case_id = 'case-{0:04d}'.format(index)
        cases.append(StudyCase(
            case_id=case_id,
            label=_case_design_label(case_item),
            request=request,
            variables=copy.deepcopy(variables),
            operations=[],
        ))
    _check_grid_bindings(
        spec.case_design, grid_bindings,
        'Reference each coordinate in the base task, request template or a matching override.',
    )
    return cases


def _load_base_model_spec(spec: StudySpec) -> Dict[str, Any]:
    if spec.base_model_input_file:
        return normalize_model_spec(load_model_spec_from_file(spec.base_model_input_file))
    if spec.base_model_spec:
        return normalize_model_spec(copy.deepcopy(spec.base_model_spec))
    raise ValueError('Model Hamiltonian studies require base_model_spec or base_model_input_file')


def _validate_model_sweep(sweep: Dict[str, List[Any]], registry: StudyCapabilityView) -> None:
    for parameter in sweep:
        if parameter == 'solver':
            continue
        if not registry.supports_model_parameter(parameter):
            raise ValueError('Unsupported model Hamiltonian sweep parameter: {0}'.format(parameter))


def _effective_model_request(case: StudyCase) -> Dict[str, Any]:
    # A later site or bond edit can supersede a global assignment. The solver
    # reads the final coefficients, while globals retains the earlier value.
    model = case.request.get('model_hamiltonian')
    if not isinstance(model, dict) or not isinstance(model.get('spec'), dict):
        return case.request
    spec = {k: v for k, v in model['spec'].items() if k != 'globals'}
    return {**case.request, 'model_hamiltonian': {**model, 'spec': spec}}


def _check_model_grid_effects(case_design: Dict[str, Any], cases: List[StudyCase]) -> None:
    """Detect varying operations erased across an entire axis by subsequent edits."""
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
            if _effective_model_request(anchor) != _effective_model_request(case):
                break
            if anchor.operations != case.operations:
                operations_vary = True
        else:
            if operations_vary:
                raise ValueError(
                    'Grid variable {0} changes operations but never changes the final request. '
                    'Check for overwritten parameters or use explicit cases for repeated inputs.'.format(axis)
                )


def _model_cases(
    spec: StudySpec,
    registry: StudyCapabilityView,
    *,
    reciprocal_template: Dict[str, Any] | None = None,
) -> List[StudyCase]:
    base_model_spec = reciprocal_template if reciprocal_template is not None else _load_base_model_spec(spec)
    base_model_solver, base_model_solver_options = solver_contract(base_model_spec.get('solver'))
    base_model_solver = base_model_solver.lower()
    default_solver_value = spec.base_task.get('solver') or base_model_solver
    if not default_solver_value and not (isinstance(spec.sweep, dict) and spec.sweep.get('solver')):
        raise ValueError('Model Hamiltonian studies require an explicit solver')
    default_solver_name, default_solver_options = solver_contract(default_solver_value)
    default_solver = default_solver_name.lower()
    if not default_solver_options and default_solver == base_model_solver:
        default_solver_options = base_model_solver_options
    cases = []
    is_grid = bool(spec.case_design) and _case_design_mode(spec.case_design) == 'grid'
    grid_bindings = set(SIZE_AXES)
    if spec.case_design:
        case_items = _case_design_case_items(spec.case_design)
    else:
        _validate_model_sweep(spec.sweep, registry)
        case_items = ({'variables': variables} for variables in _cartesian_product(spec.sweep))
    for index, case_item in enumerate(case_items, start=1):
        variables = case_item.get('variables') or {}
        model_spec = copy.deepcopy(base_model_spec)
        sizes = {axis: variables[axis] for axis in SIZE_AXES if axis in variables}
        if sizes and reciprocal_template is None:
            model_spec = resize_periodic_lattice(model_spec, sizes)
        operations: List[Dict[str, Any]] = []
        request_updates: Dict[str, Any] = {}
        if spec.case_design:
            operations = _case_design_operations(spec.case_design, case_item, used_variables=grid_bindings)
            request_updates = _case_design_request_updates(
                spec.case_design, case_item, used_variables=grid_bindings,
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
        model_solver_name, model_solver_options = solver_contract(model_spec.get('solver'))
        model_solver = model_solver_name.lower()
        solver_changed = any(str(op.get('op') or op.get('operation')).strip() == 'change_solver'
                             for op in operations)
        operation_solver = model_solver if solver_changed else None
        solver_value = request_updates.get('solver') or variables.get('solver') or operation_solver or default_solver
        solver_name, solver_options = solver_contract(solver_value)
        solver = registry.canonical_model_solver(solver_name)
        if not solver:
            if solver_name:
                raise ValueError('Unsupported model Hamiltonian solver in study case: {0}'.format(solver_name))
            raise ValueError('Model Hamiltonian study case requires an explicit solver')
        if not solver_options:
            if solver == default_solver:
                solver_options = copy.deepcopy(default_solver_options)
            elif solver == base_model_solver:
                solver_options = copy.deepcopy(base_model_solver_options)
            elif solver == model_solver:
                solver_options = copy.deepcopy(model_solver_options)
        if is_grid and 'solver' in variables:
            axis_solver, axis_options = solver_contract(variables['solver'])
            if (registry.canonical_model_solver(axis_solver) != solver
                    or any(solver_options.get(k) != v for k, v in axis_options.items())):
                raise ValueError(
                    'Grid solver {0!r} conflicts with the resolved solver in case {1}. '
                    'Remove the conflicting solver override.'.format(variables['solver'], index)
                )
            grid_bindings.add('solver')
        # The model carries the solver name. Options belong to the task's solver payload.
        model_spec['solver'] = solver
        if sizes:
            if 'model_hamiltonian' in request_updates:
                raise ValueError('Lx/Ly scans cannot replace the resized model through request_updates')
            if solver == 'dmet' and solver_options.get('impurity_shape'):
                shape = solver_options['impurity_shape']
                if isinstance(shape, str):
                    shape = shape.lower().replace('x', ',').replace(' ', ',').split(',')
                    shape = [value for value in shape if value]
                shape = [integer(value, 'impurity_shape') for value in shape]
                lengths = model_spec['primitive_cell']['repetitions']
                if len(shape) != 2 or any(n <= 0 or length % n for length, n in zip(lengths, shape)):
                    raise ValueError('Lx/Ly must be divisible by the fixed DMET impurity_shape; partial fragments are not allowed in size scans')
        request = {
            'task_type': 'model_hamiltonian',
            'model_hamiltonian': {'spec': model_spec},
            'solver': solver_payload(solver, solver_options),
            'analysis': {'outputs': (
                [registry.model_observable_output(value) or value for value in spec.observables or ['energy']]
                if solver == 'kuhf' else _model_study_observables(spec.observables, registry)
            )},
        }
        if 'embedding' in spec.base_task:
            request['embedding'] = copy.deepcopy(spec.base_task['embedding'])
        if isinstance(spec.base_task.get('runtime'), dict):
            request['runtime'] = copy.deepcopy(spec.base_task['runtime'])
        if spec.workflow:
            request['workflow'] = copy.deepcopy(spec.workflow)
        for field in ('embedding', 'runtime'):
            update = request_updates.get(field)
            if isinstance(request.get(field), dict) and isinstance(update, dict):
                request_updates[field] = {**request[field], **update}
        request.update({
            key: value
            for key, value in request_updates.items()
            if key != 'solver'
        })
        request['task_type'] = 'model_hamiltonian'
        case_id = 'case-{0:04d}'.format(index)
        cases.append(StudyCase(
            case_id=case_id,
            label=_case_design_label(case_item),
            request=request,
            variables=copy.deepcopy(variables),
            operations=copy.deepcopy(operations),
            model_spec=model_spec,
        ))
    _check_grid_bindings(
        spec.case_design, grid_bindings,
        'Use each one in an operation, for example {"op": "set_global_parameter", "parameter": "V", "value": "$V"}, '
        'in a request template or in a matching override.',
    )
    if is_grid:
        _check_model_grid_effects(spec.case_design, cases)
    return cases


def _lattice_size_cases(study_spec: StudySpec, registry: StudyCapabilityView, policy: Dict[str, Any]):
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
    _, options = solver_contract(study_spec.base_task.get('solver'))
    case_spec.base_task = {**study_spec.base_task, 'solver': size_check.SOLVER_ID}
    case_spec.case_design = size_check.case_design(policy, options)
    return _model_cases(case_spec, registry, reciprocal_template=model_template), policy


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
    if size_policy:
        cases, size_policy = _lattice_size_cases(study_spec, capability_registry, size_policy)
    elif system_type == 'molecular':
        cases = _molecular_cases(study_spec, capability_registry)
    elif system_type == 'model_hamiltonian':
        cases = _model_cases(study_spec, capability_registry)
    else:
        raise ValueError('Unsupported study system_type: {0}'.format(study_spec.system_type))
    if not cases:
        raise ValueError('Study plan contains no cases')
    if study_spec.case_design and not size_policy:
        _check_override_selectors(study_spec.case_design, cases)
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
        if size_policy:
            observables = [capability_registry.model_observable_output(value) or value for value in observables]
        else:
            observables = _model_study_observables(observables, capability_registry)
    plan = StudyPlan(
        study_id=make_run_id(),
        name=study_spec.name,
        objective=study_spec.objective,
        system_type=system_type,
        cases=cases,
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
