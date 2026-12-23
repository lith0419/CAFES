from __future__ import annotations

import copy
import math
from decimal import Decimal
from typing import Any, Dict

from pyscf_agent.input_validation import finite_float, reject_unknown_fields
from pyscf_agent.registry.platform import default_registry, study_input_aliases
from pyscf_agent.registry.solvers import solver_policy
from pyscf_agent.task_input import canonical_task_input, merge_task_inputs, project_task_input


def normalize_system_type(value: Any) -> str:
    normalized = str(value or 'molecular').strip().lower().replace('-', '_')
    return default_registry().canonical_capability_id(normalized, namespace='task_type') or normalized


def normalize_study_mode(value: Any) -> str:
    normalized = str(value or 'static').strip().lower().replace('-', '_')
    return default_registry().canonical_capability_id(normalized, namespace='study.mode') or normalized


def supported_study_modes(system_type: Any) -> tuple[str, ...]:
    if normalize_system_type(system_type) == 'model_hamiltonian':
        return ('static',)
    return ('static', 'adaptive')


def solver_contract(value: Any) -> tuple[str, dict[str, Any]]:
    """Return the solver name and options without applying registry aliases."""
    if isinstance(value, dict):
        name = str(value.get('name') or '').strip()
        options = value.get('options')
        return name, copy.deepcopy(options) if isinstance(options, dict) else {}
    return str(value or '').strip(), {}


CAS_METHODS = ('casci', 'casscf')


def request_method_name(request: dict[str, Any]) -> str:
    method = request.get('method')
    return str((method.get('name') if isinstance(method, dict) else method) or '').strip().lower()


def active_space_solver_contract_from_request(
    request: dict[str, Any], *, adaptive: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Resolve the CAS provider before defaults, keeping an options-only section independent.

    The diagnostic method can differ from the intended CAS method. During
    adaptive preflight check that intent before the probe replaces the solver.
    """
    solver = request.get('solver') if adaptive or request_method_name(request) in CAS_METHODS else None
    if not isinstance(solver, dict):
        solver = {'name': solver}
    active = request.get('active_space')
    active = active if isinstance(active, dict) else {}
    name = None
    options: dict[str, Any] = {}
    for source, raw, settings in (
        ('solver.options', solver.get('name'), solver.get('options', {})),
        ('active_space_solver_options', request.get('active_space_solver'), request.get('active_space_solver_options', {})),
        ('active_space.target_solver_options', active.get('target_solver'), active.get('target_solver_options', {})),
    ):
        if raw is not None and raw != '':
            policy = solver_policy(raw)
            candidate = policy.name if policy else str(raw).strip()
            if name and candidate != name:
                raise ValueError(f'Conflicting active-space solvers: {name} and {candidate}.')
            name = candidate
        if not isinstance(settings, dict):
            raise ValueError(f'{source} must be an object.')
        for key, value in settings.items():
            if key in options and options[key] != value:
                raise ValueError(f'Conflicting active-space solver option: {key}.')
            options[key] = copy.deepcopy(value)
    return name or ('fci' if options else None), options


def model_solver_input(task: dict, fallback: Any = None) -> Any:
    """A solver options object inherits the method shorthand or the preceding solver."""
    value = task.get('solver')
    if solver_contract(value)[0]:
        return value
    method = solver_contract(task.get('method'))[0]
    if method and method != 'hf':
        fallback = method
    if isinstance(value, dict):
        return {**value, 'name': solver_contract(fallback)[0]}
    return fallback


def solver_payload(name: Any, options: Any = None) -> Any:
    normalized_name = str(name or '').strip()
    normalized_options = copy.deepcopy(options) if isinstance(options, dict) else {}
    if normalized_options:
        return {'name': normalized_name, 'options': normalized_options}
    return normalized_name


__all__ = [
    'canonical_task_input',
    'project_task_input',
    'merge_task_inputs',
    'normalize_study_mode',
    'normalize_system_type',
    'solver_contract',
    'model_solver_input',
    'solver_payload',
    'supported_study_modes',
]


def _has_molecular_geometry(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return bool(value)
    return value is not None


def _coordinate_number_text(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return format(number, '.12g')


def _molecular_atom_text(value: Any) -> str | None:
    """Convert common structured atom rows to the flat molecular request format."""
    if isinstance(value, str):
        return value
    if not isinstance(value, (list, tuple)) or not value:
        return None
    rows = []
    for entry in value:
        symbol = None
        coordinates = None
        if isinstance(entry, str):
            fields = entry.split()
            if len(fields) == 4:
                symbol, coordinates = fields[0], fields[1:]
        elif isinstance(entry, dict):
            symbol = entry.get('element', entry.get('symbol'))
            coordinates = entry.get('coordinates', entry.get('coordinate', entry.get('position')))
            if coordinates is None and all(key in entry for key in ('x', 'y', 'z')):
                coordinates = [entry['x'], entry['y'], entry['z']]
        elif isinstance(entry, (list, tuple)):
            if len(entry) == 2 and isinstance(entry[1], (list, tuple)):
                symbol, coordinates = entry[0], entry[1]
            elif len(entry) == 4:
                symbol, coordinates = entry[0], entry[1:]
        if not isinstance(symbol, str) or not symbol.strip() or not isinstance(coordinates, (list, tuple)):
            return None
        if len(coordinates) != 3:
            return None
        coordinate_text = [_coordinate_number_text(item) for item in coordinates]
        if any(item is None for item in coordinate_text):
            return None
        rows.append('{0} {1}'.format(symbol.strip(), ' '.join(coordinate_text)))
    return '; '.join(rows) if rows else None


def normalize_molecular_geometry_fields(request: Dict[str, Any]) -> Dict[str, Any]:
    """Canonicalize legacy molecular coordinate aliases to the request ``atom`` field.

    REGRESSION-GUARD(planner-molecular-atom-contract): LLM drafts have
    repeatedly used ``geometry``/``coordinates`` aliases or nested PySCF-style
    atom rows while the execution contract accepts only flat ``atom`` text.
    Keep this compatibility boundary.
    """
    if not isinstance(request, dict):
        return request
    if not _has_molecular_geometry(request.get('atom')):
        for alias in study_input_aliases('system.atom'):
            if _has_molecular_geometry(request.get(alias)):
                request['atom'] = request[alias]
                break
    for alias in study_input_aliases('system.atom'):
        request.pop(alias, None)
    atom_text = _molecular_atom_text(request.get('atom'))
    if atom_text is not None:
        request['atom'] = atom_text
    return request


def normalize_case_variables(variables):
    """Expand explicit numeric ranges without guessing parameter identity."""
    if not isinstance(variables, dict):
        return variables
    normalized = copy.deepcopy(variables)
    for name, values in variables.items():
        if not isinstance(values, dict):
            continue
        reject_unknown_fields(values, ('start', 'stop', 'step'), 'case_design.variables.' + name)
        if set(values) != {'start', 'stop', 'step'}:
            raise ValueError('Numeric ranges require start, stop and step')
        for item in values.values():
            finite_float(item, 'case_design.variables.' + name)
        start, stop, step = (Decimal(str(values[key])) for key in ('start', 'stop', 'step'))
        if not step or (stop - start) / step < 0:
            raise ValueError('Numeric range step must point from start toward stop')
        count = int((stop - start) // step) + 1
        if count > 1000:
            raise ValueError('A numeric range may contain at most 1000 explicit values')
        normalized[name] = [float(start + i * step) for i in range(count)]
    return normalized
