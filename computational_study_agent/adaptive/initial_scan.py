from __future__ import annotations

from pyscf_agent.serialization import json_default

import copy
import json
from typing import Any, Dict, List, Optional

from pyscf_agent.registry.platform import default_registry, unsupported_active_space_solver_message
from pyscf_agent.registry.solvers import solver_policy
from pyscf_agent.contracts import normalize_orbital_processing
from pyscf_agent.input_validation import integer, reject_unknown_fields
from .active_space_contracts import (
    STRONG_POST_CAS_CORRECTIONS, normalize_active_space_solver_name, routed_request, validate_adaptive_solver,
)
from pyscf_agent.providers.block2.config import normalized_block2_provider_options
from pyscf_agent.backend.active_space_probe import (
    DEFAULT_MOLECULAR_PROBE_OUTPUTS,
    active_space_probe_strategy,
    build_molecular_active_space_probe_request,
)

from pyscf_agent.backend.system_input import resolve_system_input

from ..capabilities import default_study_capabilities
from ..costing import policy_for_new_stage
from ..planner import _as_study_spec, _molecular_cases, build_study_plan
from ..normalization import canonical_task_input, normalize_system_type
from ..gates.presentation import build_initial_plan_workflow
from ..schema import StudyCase, StudySpec, study_options
from .policies import adaptive_routing_policy


DEFAULT_MODEL_INITIAL_SCAN_OBSERVABLES = ('energy', 'strong_correlation_diagnostics')
DEFAULT_MOLECULAR_INITIAL_SCAN_OBSERVABLES = DEFAULT_MOLECULAR_PROBE_OUTPUTS
_ROUTING_POLICY = adaptive_routing_policy()
_RESOURCE_LIMITS = _ROUTING_POLICY['resource_limits']
DEFAULT_METHOD_POLICY = copy.deepcopy(_ROUTING_POLICY['model_method_policy'])
DEFAULT_MOLECULAR_METHOD_POLICY = copy.deepcopy(_ROUTING_POLICY['molecular_method_policy'])
DEFAULT_MAX_FCI_SITES = int(_RESOURCE_LIMITS['max_fci_sites'])
DEFAULT_MAX_MOLECULAR_FCI_ORBITALS = int(_RESOURCE_LIMITS['max_molecular_fci_orbitals'])
DEFAULT_MAX_MOLECULAR_FCI_ELECTRONS = int(_RESOURCE_LIMITS['max_molecular_fci_electrons'])
DEFAULT_MAX_CAS_ORBITALS = int(_RESOURCE_LIMITS['max_cas_orbitals'])
RECOVERY_SOLVER_ORDER = tuple(_ROUTING_POLICY['recovery_solver_order'])
MOLECULAR_SINGLE_REFERENCE_METHODS = tuple(_ROUTING_POLICY['molecular_single_reference_methods'])

_INITIAL_SCAN_CAPABILITIES = default_registry().capabilities(
    namespace='study.adaptive_initial_scan',
    backend_allowed=True,
)
INITIAL_SCAN_STRATEGY_METHODS = {
    item.id: str(item.metadata.get('execution_method') or '').strip().lower()
    for item in _INITIAL_SCAN_CAPABILITIES
    if str(item.metadata.get('execution_method') or '').strip()
}
DEFAULT_INITIAL_SCAN_STRATEGY = next(
    (item.id for item in _INITIAL_SCAN_CAPABILITIES if item.metadata.get('default')),
    next(iter(INITIAL_SCAN_STRATEGY_METHODS), 'auto'),
)


def _dedupe(items: List[Any]) -> List[Any]:
    result = []
    seen = set()
    for item in items:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=json_default, allow_nan=False)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _as_study_spec_payload(spec: Any) -> Dict[str, Any]:
    return _as_study_spec(spec).to_dict()


def _normalize_strategy_name(value: Any) -> str:
    raw = str(value or '').strip().lower()
    canonical = default_registry().canonical_capability_id(
        raw, namespace='study.adaptive_initial_scan'
    )
    if canonical:
        return canonical
    normalized = raw.replace('-', '_').replace(' ', '_')
    return (
        default_registry().canonical_capability_id(
            normalized, namespace='study.adaptive_initial_scan'
        )
        or normalized
    )


def _normalize_active_space_orbital_processing(value: Any) -> Dict[str, Any]:
    if value is None or value == {}:
        return {}
    return normalize_orbital_processing(value, default_scope='active_space')


def _normalize_options(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if options is not None and not isinstance(options, dict):
        raise ValueError('adaptive options must be an object')
    payload = copy.deepcopy(options or {})
    limits = {
        'max_fci_sites': DEFAULT_MAX_FCI_SITES,
        'max_molecular_fci_orbitals': DEFAULT_MAX_MOLECULAR_FCI_ORBITALS,
        'max_molecular_fci_electrons': DEFAULT_MAX_MOLECULAR_FCI_ELECTRONS,
        'max_cas_orbitals': DEFAULT_MAX_CAS_ORBITALS,
    }
    reject_unknown_fields(payload, set(limits) | {
        'method_policy', 'molecular_method_policy', 'model_solver_options',
        'initial_scan_strategy', 'active_space_solver', 'block2_dmrg_options',
        'active_space_orbital_processing',
    }, 'adaptive options')
    for field, defaults in (
        ('method_policy', DEFAULT_METHOD_POLICY),
        ('molecular_method_policy', DEFAULT_MOLECULAR_METHOD_POLICY),
    ):
        raw = payload.get(field, {})
        if not isinstance(raw, dict):
            raise ValueError('{0} must be an object'.format(field))
        reject_unknown_fields(raw, defaults, field)
        policy = copy.deepcopy(defaults)
        for key, value in raw.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError('{0}.{1} must name a method'.format(field, key))
            if key == 'strong_post_cas':
                policy[key] = value.strip().lower()
                continue
            namespace = 'molecular.method' if field == 'molecular_method_policy' else 'model_hamiltonian.solver'
            canonical = default_registry().canonical_capability_id(value, namespace=namespace)
            if not canonical:
                supported = default_registry().capabilities(namespace=namespace, backend_allowed=True)
                raise ValueError(f'Unsupported {field}.{key}: {value}. Supported names: ' +
                                 ', '.join(item.id for item in supported))
            policy[key] = canonical
        if field == 'molecular_method_policy' and policy.get('strong_post_cas') not in STRONG_POST_CAS_CORRECTIONS:
            raise ValueError('molecular_method_policy.strong_post_cas must be one of: {0}'.format(
                ', '.join(STRONG_POST_CAS_CORRECTIONS)))
        payload[field] = policy
    model_options = payload.get('model_solver_options', {})
    if not isinstance(model_options, dict) or any(not isinstance(v, dict) for v in model_options.values()):
        raise ValueError('model_solver_options must map solver names to option objects')
    payload['model_solver_options'] = model_options
    raw_initial_scan_strategy = payload.get('initial_scan_strategy')
    initial_scan_strategy = _normalize_strategy_name(raw_initial_scan_strategy)
    if not initial_scan_strategy:
        initial_scan_strategy = DEFAULT_INITIAL_SCAN_STRATEGY
    elif initial_scan_strategy not in INITIAL_SCAN_STRATEGY_METHODS:
        raise ValueError(
            'Unsupported initial_scan_strategy: {0}. Choose one of: {1}.'.format(
                raw_initial_scan_strategy,
                ', '.join(sorted(INITIAL_SCAN_STRATEGY_METHODS)),
            )
        )
    payload['initial_scan_strategy'] = initial_scan_strategy
    for field, default in limits.items():
        value = integer(payload.get(field, default), field)
        if value <= 0:
            raise ValueError('{0} must be positive'.format(field))
        payload[field] = value
    name = str(payload.get('active_space_solver') or 'auto').strip()
    active_space_solver = 'auto' if name.lower() == 'auto' else normalize_active_space_solver_name(name)
    if not active_space_solver:
        raise ValueError(unsupported_active_space_solver_message(name))
    payload['active_space_solver'] = active_space_solver
    dmrg_options = payload.get('block2_dmrg_options')
    payload['block2_dmrg_options'] = (
        normalized_block2_provider_options(dmrg_options, include_defaults=False) if dmrg_options is not None else {}
    )
    payload['active_space_orbital_processing'] = _normalize_active_space_orbital_processing(
        payload.get('active_space_orbital_processing')
    )
    return payload


def normalize_adaptive_options(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return _normalize_options(options)


def _set_model_solver(study_spec: Dict[str, Any], solver: str) -> None:
    base_task = study_spec.setdefault('base_task', {})
    if isinstance(base_task, dict):
        base_task['solver'] = solver
    base_model_spec = study_spec.get('base_model_spec')
    if isinstance(base_model_spec, dict):
        base_model_spec['solver'] = solver
    case_design = study_spec.get('case_design')
    if isinstance(case_design, dict) and case_design:
        template = case_design.setdefault('template', {})
        if isinstance(template, dict):
            request_updates = template.setdefault('request_updates', {})
            if isinstance(request_updates, dict):
                request_updates['solver'] = solver
        cases = case_design.get('cases')
        if isinstance(cases, list):
            for item in cases:
                if not isinstance(item, dict):
                    continue
                request_updates = item.setdefault('request_updates', {})
                if isinstance(request_updates, dict):
                    request_updates['solver'] = solver
        overrides = case_design.get('overrides')
        if isinstance(overrides, list):
            for item in overrides:
                if not isinstance(item, dict):
                    continue
                request_updates = item.setdefault('request_updates', {})
                if isinstance(request_updates, dict):
                    request_updates['solver'] = solver


def _molecular_initial_scan_request_updates(
    method: str,
    *,
    strategy: str = DEFAULT_INITIAL_SCAN_STRATEGY,
    target_solver: Optional[str] = None,
    target_solver_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    probe = build_molecular_active_space_probe_request(
        {'task_type': 'molecular'},
        strategy=strategy,
        probe_method=method,
        target_solver=target_solver,
        target_solver_options=target_solver_options,
    )['request']
    probe.pop('task_type', None)
    return canonical_task_input(probe)


def _merge_dict_update(target: Dict[str, Any], update: Dict[str, Any]) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


_PROBE_MANAGED_FIELDS = ('method', 'solver', 'xc', 'restricted', 'active_space', 'post_cas', 'analysis')


def validate_adaptive_source(payload: Dict[str, Any], cases: List[StudyCase]) -> None:
    """Check the original requests before the diagnostic probe replaces their methods."""
    conflicts = set(_PROBE_MANAGED_FIELDS).intersection(payload.get('sweep') or {})
    fields = _PROBE_MANAGED_FIELDS + ('active_space_solver', 'active_space_solver_options')
    baseline = cases[0].inputs if cases else {}
    for case in cases:
        effective = case.inputs
        validate_adaptive_solver(effective)
        # Explicit cases may carry axis labels without a template. Those labels
        # would otherwise survive even when the associated setting is replaced.
        conflicts.update(set(case.variables).intersection(fields + ('total_spin', 'spin_penalty_shift')))
        if ('spin' in case.variables and integer(case.variables['spin'], 'variables.spin')
                != resolve_system_input(effective).spin):
            raise ValueError('The spin coordinate must match the molecular request at each point.')
        for key in fields:
            if effective.get(key) != baseline.get(key):
                conflicts.add(key)
    if conflicts:
        raise ValueError(
            'Adaptive routing controls {0}. Use a static study to compare these settings.'.format(
                ', '.join(sorted(conflicts))
            )
        )


def _set_molecular_initial_scan_method(
    study_spec: Dict[str, Any],
    method: str,
    *,
    strategy: str = DEFAULT_INITIAL_SCAN_STRATEGY,
    target_solver: Optional[str] = None,
    target_solver_options: Optional[Dict[str, Any]] = None,
) -> None:
    updates = _molecular_initial_scan_request_updates(
        method,
        strategy=strategy,
        target_solver=target_solver,
        target_solver_options=target_solver_options,
    )

    def apply_probe(layer):
        if isinstance(layer, dict):
            inputs = canonical_task_input(layer)
            # A new probe owns its orbital selection and review state.
            inputs.pop('active_space', None)
            _merge_dict_update(inputs, updates)
            inputs.pop('solver', None)
            rendered = routed_request(inputs, layer)
            layer.clear()
            layer.update(rendered)

    apply_probe(study_spec.setdefault('base_task', {}))
    sweep = study_spec.get('sweep')
    if isinstance(sweep, dict):
        for key in _PROBE_MANAGED_FIELDS:
            sweep.pop(key, None)
    case_design = study_spec.get('case_design')
    if isinstance(case_design, dict) and case_design:
        template = case_design.setdefault('template', {})
        if isinstance(template, dict):
            apply_probe(template.setdefault('request_updates', {}))
        for key in ('cases', 'overrides'):
            entries = case_design.get(key)
            if isinstance(entries, list):
                for item in entries:
                    if isinstance(item, dict):
                        apply_probe(item.setdefault('request_updates', {}))


def _ensure_initial_scan_observables(study_spec: Dict[str, Any], system_type: str) -> None:
    observables = list(study_spec.get('observables') or [])
    if system_type == 'model_hamiltonian':
        defaults = DEFAULT_MODEL_INITIAL_SCAN_OBSERVABLES
    else:
        # The diagnostic probe has no obligation to compute the final method's outputs.
        study_spec['observables'] = list(DEFAULT_MOLECULAR_INITIAL_SCAN_OBSERVABLES)
        return
    study_spec['observables'] = _dedupe(observables + list(defaults))


def build_initial_scan_study_spec(
    spec: Any,
    options: Optional[Dict[str, Any]] = None,
    *,
    solver: Optional[str] = None,
) -> Dict[str, Any]:
    payload = _as_study_spec_payload(spec)
    adaptive_options = _normalize_options(study_options(spec, options))
    policy = payload.get('resource_policy') or {}
    scope = policy.get('approval_scope') if isinstance(policy, dict) else None
    if scope is not None and (not isinstance(scope, dict) or scope.get('stage') != 'initial'):
        payload['resource_policy'] = policy_for_new_stage(policy)
    system_type = normalize_system_type(payload.get('system_type'))
    if system_type not in ('model_hamiltonian', 'molecular'):
        raise ValueError('Adaptive scan currently supports molecular or model_hamiltonian studies only')
    payload['system_type'] = system_type

    stage_solver = str(
        solver
        or initial_scan_method_for_options(
            adaptive_options,
            system_type=system_type,
        )
    ).strip().lower()
    if not stage_solver:
        raise ValueError('Initial scan strategy does not define a solver.')
    payload['name'] = '{0}-initial-scan'.format(payload.get('name') or 'adaptive-study')
    payload['objective'] = 'Initial diagnostic scan ({0}) for {1}'.format(
        stage_solver.upper(),
        payload.get('objective') or 'adaptive study',
    )
    if system_type == 'model_hamiltonian':
        _set_model_solver(payload, stage_solver)
    else:
        validate_adaptive_source(
            payload, _molecular_cases(StudySpec.from_dict(payload), default_study_capabilities()),
        )
        target = solver_policy(adaptive_options.get('active_space_solver'))
        _set_molecular_initial_scan_method(
            payload,
            stage_solver,
            strategy=adaptive_options['initial_scan_strategy'],
            target_solver=target.name if target else None,
            target_solver_options=adaptive_options.get(target.adaptive_options_field) if target else None,
        )
    _ensure_initial_scan_observables(payload, system_type)
    comparison = payload.setdefault('comparison', {})
    if isinstance(comparison, dict):
        notes = comparison.get('notes')
        if system_type == 'model_hamiltonian':
            initial_scan_note = 'Internal adaptive model scan runs {0} diagnostics on every planned case.'.format(stage_solver.upper())
        else:
            initial_scan_note = 'Adaptive molecular scan runs {0} initial diagnostics on every planned case, then chooses refined methods from MolecularCorrelationRisk and ActiveSpaceAudit candidates.'.format(stage_solver.upper())
        if isinstance(notes, list):
            if initial_scan_note not in notes:
                notes.append(initial_scan_note)
        elif isinstance(notes, str) and notes.strip():
            comparison['notes'] = [notes, initial_scan_note]
        else:
            comparison['notes'] = [initial_scan_note]
    return payload


def initial_scan_method_for_options(
    options: Optional[Dict[str, Any]] = None,
    *,
    system_type: Optional[str] = None,
) -> str:
    adaptive_options = _normalize_options(options)
    strategy = adaptive_options['initial_scan_strategy']
    if system_type is not None and normalize_system_type(system_type) == 'model_hamiltonian':
        # Preserve the internal model helper's MP2 probe; the shared HF-first
        # strategy is molecular-only. Public model studies remain static scans.
        if strategy == 'auto':
            return DEFAULT_METHOD_POLICY['weak']
        return INITIAL_SCAN_STRATEGY_METHODS[strategy]
    return str(active_space_probe_strategy(strategy)['probe_method'])


def build_adaptive_initial_scan_plan(spec: Any, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    adaptive_options = _normalize_options(study_options(spec, options))
    spec_payload = _as_study_spec_payload(spec)
    system_type = normalize_system_type(spec_payload.get('system_type'))
    initial_scan_method = initial_scan_method_for_options(
        adaptive_options,
        system_type=system_type,
    )
    initial_scan_spec = build_initial_scan_study_spec(
        spec_payload,
        adaptive_options,
        solver=initial_scan_method,
    )
    plan = build_study_plan(initial_scan_spec)
    plan.study_id = 'initial-scan'
    initial_scan_plan = plan.to_dict()
    return {
        'initial_scan_spec': initial_scan_spec,
        'initial_scan_plan': initial_scan_plan,
        'initial_scan_strategy': adaptive_options['initial_scan_strategy'],
        'initial_scan_method': initial_scan_method,
        'initial_scan_cost_estimate': copy.deepcopy(initial_scan_plan.get('cost_estimate')),
        'adaptive_options': adaptive_options,
        'workflow': build_initial_plan_workflow(
            initial_scan_plan,
            initial_scan_plan.get('cost_estimate'),
        ),
    }
