"""Resolve CAS provider intent within a single authored input layer."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from .input_validation import reject_unknown_fields
from .registry.defaults.task_input import CAS_SOLVER_FIELDS
from .registry.solvers import SolverDomain, accepted_solver_options, solver_policy, switch_solver
from .serialization import same_json

CAS_METHODS = ('casci', 'casscf')


def request_method_name(request: dict[str, Any]) -> str:
    method = request.get('method')
    return str((method.get('name') if isinstance(method, dict) else method) or '').strip().lower()


def _read_solver(request: dict[str, Any], *, include_executor: bool) -> tuple[str | None, dict[str, Any]]:
    name = None
    options: dict[str, Any] = {}
    for section, field, config in CAS_SOLVER_FIELDS:
        if section == 'solver' and not include_executor:
            continue
        source = request.get(section, {}) if section else request
        if not isinstance(source, dict):
            if section != 'solver':
                continue
            source = {field: source}
        raw = source.get(field)
        if raw is not None and raw != '':
            if not isinstance(raw, str):
                raise ValueError(f'{section + "." if section else ""}{field} must be a string')
            policy = solver_policy(raw)
            candidate = policy.name if policy else raw.strip()
            if name and candidate != name:
                raise ValueError(f'Conflicting active-space solvers: {name} and {candidate}.')
            name = candidate
        settings = source.get(config, {})
        if not isinstance(settings, dict):
            raise ValueError(f'{section + "." if section else ""}{config} must be an object.')
        for key, value in settings.items():
            if key in options and not same_json(options[key], value):
                raise ValueError(f'Conflicting active-space solver option: {key}.')
            options[key] = deepcopy(value)
    return name, options


def active_space_solver_contract_from_request(
    request: dict[str, Any], *, adaptive: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """A diagnostic stage may carry a target independent of its own solver."""
    name, options = _read_solver(request, include_executor=adaptive or request_method_name(request) in CAS_METHODS)
    return name or ('fci' if options else None), options


def validate_fci_options(method: str, options: dict[str, Any]) -> None:
    """Full-space FCI and an FCI active-space solver have different option sets."""
    allowed = accepted_solver_options('fci', method=method) or ()
    reject_unknown_fields(options, allowed, f'{method} FCI solver.options')


def full_fci_states(executor: dict[str, Any]) -> dict[str, Any]:
    """Validate full-space FCI independently of a possible later CAS target."""
    name, states = _read_solver({'solver': executor}, include_executor=True)
    if name and name != 'fci':
        raise ValueError('Full-space FCI requires the FCI solver. Specify a separate CAS solver '
                         'with active_space.target_solver.')
    validate_fci_options('fci', states)
    return states


def _named_solver(layer: dict[str, Any], domain: str) -> str | None:
    """A model method other than its HF reference is shorthand for the solver."""
    solver = layer.get('solver')
    name = solver.get('name') if isinstance(solver, dict) else None
    if not name and domain == 'model_hamiltonian':
        name = request_method_name(layer)
        name = None if name == 'hf' else name
    return name if isinstance(name, str) and name else None


def changes_solver(prior: dict[str, Any], patch: dict[str, Any], domain: str) -> bool:
    before, after = _named_solver(prior, domain), _named_solver(patch, domain)
    if not before and domain == 'molecular' and request_method_name(prior) in CAS_METHODS:
        before = 'fci'
    if not before or not after or before == after:
        return False
    if domain not in ('molecular', 'model_hamiltonian'):
        return True
    known = cast(SolverDomain, domain)
    old, new = solver_policy(before, known), solver_policy(after, known)
    return (old.name if old else before) != (new.name if new else after)


def adopt_solver(prior: dict[str, Any], patch: dict[str, Any], domain: str, dropped: dict[str, Any] | None) -> None:
    """Fit the inherited solver to the next layer before that layer is merged."""
    if domain not in ('molecular', 'model_hamiltonian') or not isinstance(prior.get('solver', {}), dict):
        return
    inherited = prior.get('solver', {})
    old_method, method = request_method_name(prior), request_method_name(patch) or request_method_name(prior)
    before = _named_solver(prior, domain)
    unused: dict[str, Any] = {}
    if domain == 'model_hamiltonian':
        name = _named_solver(patch, domain)
        if not name or not changes_solver(prior, patch, domain):
            return
        prior['solver'], unused = switch_solver({**inherited, 'name': before}, name, domain='model_hamiltonian')
        fields = prior.get('method')
        if isinstance(fields, dict) and fields.get('name') not in (None, 'hf'):
            fields['name'] = name
    elif inherited and (method != old_method or changes_solver(prior, patch, domain)):
        if method in CAS_METHODS or method == 'fci':
            # Options without a solver name belong to the default FCI solver.
            before = before or 'fci'
            name = 'fci' if method == 'fci' else _named_solver(patch, domain) or before
            prior['solver'], unused = switch_solver(
                {**inherited, 'name': before}, name, method=method,
                prior_method=old_method if old_method in CAS_METHODS else 'casscf',
            )
        else:
            # The other molecular methods have no active-space solver.
            unused = prior.pop('solver').get('options') or {}
    if dropped is not None:
        dropped.update(unused)


def normalize_cas_solver(layer: dict[str, Any]) -> None:
    """Collapse aliases before merging. An options-only patch must inherit its provider."""
    separate = request_method_name(layer) == 'fci'
    name, options = _read_solver(layer, include_executor=not separate)
    if separate:
        options = {**full_fci_states(layer.get('solver') or {}), **options}
    for section, field, config in CAS_SOLVER_FIELDS:
        if section == 'solver':
            continue
        source = layer.get(section) if section else layer
        if isinstance(source, dict) and (field in source or config in source):
            source.pop(field, None)
            source.pop(config, None)
            if section and not source:
                layer.pop(section)
    if name:
        layer.setdefault('solver', {})['name'] = name
    if options:
        layer.setdefault('solver', {})['options'] = options
