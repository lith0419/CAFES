"""Plan and assess periodic mean-field lattice-size checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, TypeGuard

from pyscf_agent.registry import default_registry

from .normalization import normalize_study_mode, solver_contract
from .study_state import read_json


POLICY_ID = 'lattice_size_convergence'
SOLVER_ID = 'kuhf'
SIGNED_ORDER_FIELDS = {
    'absolute_charge_imbalance': 'charge_imbalance',
    'absolute_staggered_magnetization': 'staggered_magnetization',
}
UNRESOLVED_REASONS = {'missing_result', 'result_identity_mismatch', 'scf_not_converged', 'missing_observables'}
RESULT_IDENTITY_FIELDS = {'lattice_shape', 'reference_initial_guess', 'final_state'}


def _registry_policy() -> dict[str, Any]:
    capability = default_registry().capability(POLICY_ID, namespace='study.policy')
    metadata = capability.metadata if capability is not None else None
    if not isinstance(metadata, dict):
        raise RuntimeError('The lattice-size convergence policy is missing from the Registry')
    return metadata


def _size(value: Any, field: str, *, maximum: int = 64) -> int:
    if type(value) is not int or not 2 <= value <= maximum:
        raise ValueError(f'lattice_size_convergence.{field} must be an integer from 2 to {maximum}')
    return value


def _finite(value: Any) -> TypeGuard[int | float]:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _metric_value(result: dict[str, Any], name: str) -> float | None:
    signed_name = SIGNED_ORDER_FIELDS.get(name)
    value = result.get(name, result.get(signed_name) if signed_name else None)
    if not _finite(value):
        return None
    return abs(value) if name in SIGNED_ORDER_FIELDS else value


def _parameter_point(point: Any) -> dict[str, float]:
    if not isinstance(point, dict) or set(point) != {'U', 'V'} or not all(_finite(value) for value in point.values()):
        raise ValueError('Each lattice_size_convergence.parameter_points entry requires finite numeric U and V')
    return {'U': point['U'], 'V': point['V']}


def normalize_policy(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError('lattice_size_convergence must be an object')
    if not raw:
        return {}
    fields = {'enabled', 'parameter_points', 'seeds', 'sizes', 'reference_size', 'scans', 'tolerances', 'candidate_sizes'}
    if set(raw) - fields:
        raise ValueError('Unknown lattice_size_convergence fields: ' + ', '.join(sorted(set(raw) - fields)))
    enabled = raw.get('enabled', True)
    if not isinstance(enabled, bool):
        raise ValueError('lattice_size_convergence.enabled must be a boolean')
    if not enabled:
        return {}

    defaults = _registry_policy()['defaults']
    reference = _size(raw.get('reference_size', defaults['reference_size']), 'reference_size')
    sizes = raw.get('sizes', [size for size in defaults['sizes'] if size <= reference])
    if not isinstance(sizes, list) or not sizes:
        raise ValueError('lattice_size_convergence.sizes must be a non-empty list')
    sizes = sorted({_size(size, 'sizes', maximum=reference) for size in sizes} | {reference})
    seeds = raw.get('seeds', defaults['seeds'])
    if not isinstance(seeds, list) or not seeds or any(seed not in defaults['seeds'] for seed in seeds):
        raise ValueError('lattice_size_convergence.seeds must list af and/or cdw')
    seeds = list(dict.fromkeys(seeds))
    points = raw.get('parameter_points', [])
    if not isinstance(points, list) or ('parameter_points' in raw and not points):
        raise ValueError('lattice_size_convergence.parameter_points must be a non-empty list when provided')
    pairs = dict.fromkeys((point['U'], point['V']) for point in map(_parameter_point, points))

    default_scans = [
        {'axis': scan['axis'], 'fixed_size': min(reference, scan['fixed_size'])}
        for scan in defaults['scans']
    ]
    scans = raw.get('scans', default_scans)
    if not isinstance(scans, list) or not scans:
        raise ValueError('lattice_size_convergence.scans must be a non-empty list')
    directions: dict[tuple[str, int], None] = {}
    for scan in scans:
        if not isinstance(scan, dict) or set(scan) != {'axis', 'fixed_size'} or scan['axis'] not in ('Lx', 'Ly'):
            raise ValueError('Each lattice_size_convergence.scans entry requires an Lx/Ly axis and fixed_size')
        directions[(scan['axis'], _size(scan['fixed_size'], 'scans.fixed_size', maximum=reference))] = None

    tolerances = raw.get('tolerances', {})
    if not isinstance(tolerances, dict) or set(tolerances) - set(defaults['tolerances']):
        raise ValueError('lattice_size_convergence.tolerances contains an unsupported observable')
    if any(not _finite(value) or value <= 0 for value in tolerances.values()):
        raise ValueError('lattice_size_convergence.tolerances must be finite positive numbers')
    overrides = {metric: limit for metric, limit in tolerances.items() if limit != defaults['tolerances'][metric]}

    candidates = raw.get('candidate_sizes', [])
    if not isinstance(candidates, list):
        raise ValueError('lattice_size_convergence.candidate_sizes must be a list of [Lx, Ly] pairs')
    dimensions = []
    for candidate in candidates:
        if not isinstance(candidate, list) or len(candidate) != 2:
            raise ValueError('lattice_size_convergence.candidate_sizes must contain [Lx, Ly] pairs')
        dimensions.append(tuple(_size(size, 'candidate_sizes', maximum=reference) for size in candidate))

    return {
        'enabled': True,
        'parameter_points': [{'U': u, 'V': v} for u, v in pairs],
        'seeds': seeds,
        'sizes': sizes,
        'reference_size': reference,
        'scans': [{'axis': axis, 'fixed_size': size} for axis, size in directions],
        'tolerances': {**defaults['tolerances'], **tolerances},
        'tolerance_overrides': overrides,
        'candidate_sizes': [list(pair) for pair in dict.fromkeys(dimensions)],
    }


def validate_source(spec: Any, policy: dict[str, Any]) -> None:
    if not policy:
        return
    if spec.system_type != 'model_hamiltonian' or normalize_study_mode(spec.study_mode) != 'static':
        raise ValueError('lattice_size_convergence requires a static model Hamiltonian Study')
    if not isinstance(spec.base_task, dict):
        raise ValueError('lattice_size_convergence.base_task must be an object')
    if spec.case_design or spec.sweep or spec.grid_refinement.get('enabled', bool(spec.grid_refinement)):
        raise ValueError('lattice_size_convergence generates its own cases and cannot be combined with case_design, sweep or grid_refinement')
    solver, options = solver_contract(spec.base_task.get('solver'))
    if solver and solver.lower() != SOLVER_ID:
        raise ValueError('lattice_size_convergence requires solver kuhf')
    if 'kmesh' in options or 'reference_density_guess' in options:
        raise ValueError('Use lattice_size_convergence.sizes and seeds to set k-meshes and initial densities')
    if spec.base_task.get('embedding'):
        raise ValueError('lattice_size_convergence is an unembedded mean-field Study')


def _uniform_model_point(model: dict[str, Any]) -> dict[str, float]:
    sites, bonds = model.get('sites'), model.get('bonds')
    if not isinstance(sites, list) or not sites or not isinstance(bonds, list) or any(
        not isinstance(row, dict) for row in (*sites, *bonds)
    ):
        raise ValueError('Lattice-size convergence requires model sites and bonds')
    onsite = {site.get('U', 0) for site in sites}
    intersite = {bond.get('effective_V', bond.get('V', 0)) for bond in bonds} or {0}
    if len(onsite) != 1 or len(intersite) != 1:
        raise ValueError('Lattice-size convergence requires uniform U and V in each case model')
    return _parameter_point({'U': next(iter(onsite)), 'V': next(iter(intersite))})


def with_model_points(policy: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    if policy['parameter_points']:
        return policy
    return {**policy, 'parameter_points': [_uniform_model_point(model)]}


def _series_size(scan: dict[str, Any], width: int) -> tuple[int, int]:
    fixed = scan['fixed_size']
    return (width, fixed) if scan['axis'] == 'Lx' else (fixed, width)


def scan_sizes(policy: dict[str, Any]) -> list[tuple[int, int]]:
    reference = policy['reference_size']
    return list(dict.fromkeys([
        *(_series_size(scan, width) for scan in policy['scans'] for width in policy['sizes']),
        *((lx, ly) for lx, ly in policy['candidate_sizes']),
        (reference, reference),
    ]))


def case_design(policy: dict[str, Any], solver_options: dict[str, Any]) -> dict[str, Any]:
    cases = []
    for point in policy['parameter_points']:
        for seed in policy['seeds']:
            for lx, ly in scan_sizes(policy):
                cases.append({
                    'variables': {**point, 'seed': seed, 'Lx': lx, 'Ly': ly},
                    'operations': [
                        {'op': 'set_global_parameter', 'parameter': parameter, 'value': value}
                        for parameter, value in point.items()
                    ],
                    'request_updates': {'solver': {
                        'name': SOLVER_ID,
                        'options': {**solver_options, 'reference_density_guess': seed, 'kmesh': [lx, ly]},
                    }},
                })
    return {'mode': 'cases', 'cases': cases}


def validate_plan_contract(plan: Any) -> None:
    policy = plan.lattice_size_convergence
    if not policy:
        return
    if not isinstance(policy, dict):
        raise ValueError('The lattice-size convergence plan policy must be an object')
    normalized = normalize_policy({key: value for key, value in policy.items() if key != 'tolerance_overrides'})
    if policy != normalized or not normalized.get('parameter_points') or plan.system_type != 'model_hamiltonian':
        raise ValueError('The lattice-size convergence plan requires a resolved model policy')
    dimensions = (
        (point['U'], point['V'], seed, lx, ly)
        for point in policy['parameter_points'] for seed in policy['seeds'] for lx, ly in scan_sizes(policy)
    )
    expected = set(dimensions)
    observed = set()
    for case in plan.cases:
        u, v, seed, lx, ly = _case_key(case.variables)
        if (u, v, seed, lx, ly) in observed:
            raise ValueError('Duplicate lattice-size convergence model, seed and k-mesh')
        observed.add((u, v, seed, lx, ly))
        inputs = case.inputs
        solver, options = solver_contract(inputs.get('solver'))
        if solver.lower() != SOLVER_ID or options.get('reference_density_guess') != seed or options.get('kmesh') != [lx, ly]:
            raise ValueError('A lattice-size convergence case must use KUHF with the reported seed and k-mesh')
        model_input = inputs.get('model_hamiltonian')
        model = model_input.get('spec') if isinstance(model_input, dict) and not model_input.get('input_file') else None
        if not isinstance(model, dict) or _uniform_model_point(model) != {'U': u, 'V': v}:
            raise ValueError('A lattice-size convergence case must use an inline model with the reported U and V')
    if observed != expected:
        raise ValueError('The plan does not cover the configured lattice-size series and candidates')


def _case_key(variables: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    return variables.get('U'), variables.get('V'), variables.get('seed'), variables.get('Lx'), variables.get('Ly')


def _result(case: dict[str, Any]) -> dict[str, Any]:
    report = case.get('task_report')
    data = report.get('structured_results') if isinstance(report, dict) else None
    return data if isinstance(data, dict) else {}


def _with_full_evidence(case: dict[str, Any], root: Path | None, metrics: dict[str, float]) -> dict[str, Any]:
    """Hydrate older compact task reports from their saved Study-local result."""
    report = case.get('task_report') or {}
    compact = _result(case)
    scientific_fields = RESULT_IDENTITY_FIELDS | {'converged'} | set(metrics)
    if root is None or scientific_fields.issubset(compact) or report.get('execution_status') != 'succeeded':
        return case
    path_value = next((
        item.get('path') for item in reversed(report.get('artifacts') or [])
        if isinstance(item, dict) and item.get('kind') == 'structured_results'
    ), None)
    if not isinstance(path_value, str) or not path_value:
        return case
    try:
        path = (root / path_value).resolve()
        path.relative_to(root)
        full = read_json(path)
    except (OSError, RuntimeError, ValueError):
        return case
    if full.get('schema') != 'pyscf-agent.structured-results.v1' or full.get('solver') != SOLVER_ID:
        return case
    fields = scientific_fields | set(SIGNED_ORDER_FIELDS.values())
    return {
        **case,
        'task_report': {**report, 'structured_results': {field: full[field] for field in fields if field in full}},
    }


def _result_matches_case(case: dict[str, Any], result: dict[str, Any]) -> bool:
    variables = case.get('variables') or {}
    return (
        result.get('lattice_shape') == [variables.get('Lx'), variables.get('Ly')]
        and result.get('reference_initial_guess') == variables.get('seed')
    )


def _compare(
    case: dict[str, Any], reference: dict[str, Any], size: tuple[int, int], tolerances: dict[str, float],
) -> dict[str, Any]:
    observed, baseline = _result(case), _result(reference)
    observed_order, reference_order = observed.get('final_state'), baseline.get('final_state')
    values = {metric: (_metric_value(observed, metric), _metric_value(baseline, metric)) for metric in tolerances}
    deltas = {metric: abs(value - ref) if value is not None and ref is not None else None
              for metric, (value, ref) in values.items()}
    if not observed or not baseline:
        reason = 'missing_result'
    elif any(
        (item.get('task_report') or {}).get('execution_status') != 'succeeded' or result.get('converged') is not True
        for item, result in ((case, observed), (reference, baseline))
    ):
        reason = 'scf_not_converged'
    elif not _result_matches_case(case, observed) or not _result_matches_case(reference, baseline):
        reason = 'result_identity_mismatch'
    elif not observed_order or not reference_order or any(delta is None for delta in deltas.values()):
        reason = 'missing_observables'
    elif observed_order != reference_order:
        reason = 'final_order_mismatch'
    elif any(delta is not None and delta >= tolerances[metric] for metric, delta in deltas.items()):
        reason = 'tolerance_exceeded'
    else:
        reason = 'passed'
    return {
        'case_id': case.get('case_id'), 'reference_case_id': reference.get('case_id'),
        'Lx': size[0], 'Ly': size[1], 'passed': reason == 'passed', 'reason': reason,
        'deltas': deltas, 'values': {metric: pair[0] for metric, pair in values.items()},
        'reference_values': {metric: pair[1] for metric, pair in values.items()},
        'final_state': observed_order, 'reference_final_state': reference_order,
    }


def _select(candidates: Iterable[tuple[int, int]], comparisons: Iterable[dict[str, Any]]) -> list[int] | None:
    measurements = list(comparisons)
    for lx, ly in sorted(candidates, key=lambda size: (math.prod(size), size)):
        rows = [row for row in measurements if (row['Lx'], row['Ly']) == (lx, ly)]
        if rows and all(row['passed'] for row in rows):
            return [lx, ly]
    return None


def summarize(policy: dict[str, Any], cases: list[dict[str, Any]], *, work_dir: Path | None = None) -> dict[str, Any]:
    if not policy:
        return {}
    dimensions = scan_sizes(policy)
    candidates = [(lx, ly) for lx, ly in policy['candidate_sizes']] or [size for size in dimensions if size[0] == size[1]]
    reference = (policy['reference_size'],) * 2
    tolerances = policy['tolerances']
    root = work_dir.resolve() if work_dir is not None else None
    lookup = {
        _case_key(case.get('variables') or {}): _with_full_evidence(case, root, tolerances)
        for case in cases
    }
    groups = []
    all_comparisons = []
    for point in policy['parameter_points']:
        for seed in policy['seeds']:
            group_key = (point['U'], point['V'], seed)
            available = {size: lookup.get(group_key + size, {}) for size in dimensions}
            comparisons = [_compare(available[size], available[reference], size, tolerances) for size in dimensions]
            all_comparisons.extend(comparisons)
            series = []
            for scan in policy['scans']:
                baseline = _series_size(scan, policy['reference_size'])
                series.append({
                    **scan, 'reference_size': list(baseline),
                    'comparisons': [
                        _compare(available[size], available[baseline], size, tolerances)
                        for size in (_series_size(scan, width) for width in policy['sizes'])
                    ],
                })
            groups.append({
                **point, 'seed': seed, 'comparisons': comparisons, 'scan_series': series,
                'selected_size': _select(candidates, comparisons),
            })
    selected = _select(candidates, all_comparisons)
    status = (
        'incomplete' if any(row['reason'] in UNRESOLVED_REASONS for row in all_comparisons)
        else 'succeeded' if selected else 'no_qualified_size'
    )
    return {
        'schema': 'pyscf-agent.lattice-size-convergence.v1',
        'status': status, 'reference_size': list(reference), 'selected_size': selected,
        'candidate_sizes': [list(size) for size in candidates], 'policy': policy, 'groups': groups,
        'provenance': {
            'policy_id': f'study.policy.{POLICY_ID}', 'solver_id': f'model_hamiltonian.solver.{SOLVER_ID}',
            'criterion': 'Both SCFs must converge to the same final order and each error must be strictly below its tolerance.',
            'selection': 'Minimum area among evaluated candidates passing every requested parameter point and seed, ties broken by Lx then Ly.',
            'comparison_reference': 'The square mesh is used for selection. Each scan series uses its own largest mesh for figure data.',
            'tolerance_overrides': policy['tolerance_overrides'],
        },
    }
