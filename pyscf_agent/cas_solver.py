"""Resolve CAS provider intent within a single authored input layer."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from .input_validation import reject_unknown_fields
from .registry.defaults.task_input import CAS_SOLVER_FIELDS
from .registry.platform import default_registry
from .registry.solvers import solver_policy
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
    registry = default_registry()
    capability = registry.capability(method, namespace='molecular.method')
    allowed = set(capability.metadata['state_targets']['options'])
    if method in CAS_METHODS:
        solver = registry.capability('fci', namespace='molecular.active_space_solver')
        allowed.update(solver.metadata['solver_options'])
    reject_unknown_fields(options, allowed, f'{method} FCI solver.options')


def normalize_cas_solver(layer: dict[str, Any]) -> None:
    """Collapse aliases before merging. An options-only patch must inherit its provider."""
    name, options = _read_solver(layer, include_executor=True)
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
