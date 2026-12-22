"""Orbital continuation between neighbouring CASSCF points of a one-dimensional scan.

A CASSCF energy surface can have several local minima for the same (ncas,
nelecas). They may differ in which nearly inactive orbital is active, so their
CASSCF energies can be close while a perturbative correction separates them.
Starting every scan point from its own mean-field orbitals lets neighbouring
points land on different minima, which makes the curve jump between solutions.
Each routed CASSCF point therefore starts from the converged orbitals of the
preceding point in plan order, projected onto its geometry. The first point of
each contiguous segment keeps the orbitals chosen for it in the active-space
review.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from pyscf_agent.input_validation import boolean, integer, integer_list

from .active_space_contracts import active_space_solver_contract_from_request, request_method_name

CAS_ORBITAL_RESTART_KIND = 'casscf_orbital_manifest'
CAS_CONTINUATION_SELECTION = 'scan_neighbour_continuation'


class _ScanCase(Protocol):
    case_id: str
    variables: Dict[str, Any]
    request: Dict[str, Any]


def _numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def scan_coordinate(cases: Sequence[_ScanCase]) -> Optional[str]:
    """Return the single numeric variable that changes monotonically in plan order."""
    if len(cases) < 2:
        return None
    keys: set[str] = set()
    for case in cases:
        keys.update((getattr(case, 'variables', None) or {}).keys())
    varying = []
    for key in sorted(keys):
        candidates = [_numeric((case.variables or {}).get(key)) for case in cases]
        numeric_values = [value for value in candidates if value is not None]
        if len(numeric_values) != len(cases):
            if len({str((case.variables or {}).get(key)) for case in cases}) > 1:
                return None  # a non-numeric variable also changes: not a 1D scan
            continue
        if len(set(numeric_values)) > 1:
            varying.append((key, numeric_values))
    if len(varying) != 1:
        return None
    key, values = varying[0]
    steps = [right - left for left, right in zip(values, values[1:])]
    if not (all(step > 0 for step in steps) or all(step < 0 for step in steps)):
        return None
    return key


def _cas_contract(request: Dict[str, Any], provider: Optional[str], options: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
    """Fields that must match for an orbital-only projection between two points."""
    if request_method_name(request) != 'casscf' or provider not in (None, 'fci'):
        return None
    solver = request.get('solver')
    if isinstance(solver, dict) and not isinstance(solver.get('options', {}), dict):
        return None
    name = solver.get('name') if isinstance(solver, dict) else solver
    if name and str(name).strip().lower() != 'fci':
        return None  # never rewrite an unknown provider as FCI
    if options.get('orbital_restart_manifest') or options.get('restart_manifest'):
        return None  # an explicit restart choice is preserved
    active_space = request.get('active_space')
    active_space = active_space if isinstance(active_space, dict) else {}
    if not active_space.get('enabled') or active_space.get('ncas') is None or active_space.get('nelecas') is None:
        return None
    method = request['method'] if isinstance(request.get('method'), dict) else {}
    system = request['system'] if isinstance(request.get('system'), dict) else {}
    restricted = request.get('restricted', method.get('restricted'))
    try:
        if restricted is not None and not boolean(restricted):
            return None
        spin = integer(request.get('spin', system.get('spin', 0)))
        charge = integer(request.get('charge', system.get('charge', 0)))
        ncas = integer(active_space['ncas'])
        orbitals = request.get('orbital_processing')
        orbitals = orbitals if isinstance(orbitals, dict) else {}
        frozen = tuple(sorted(integer_list(orbitals.get('frozen_orbital_indices') or [])))
    except ValueError:
        return None  # leave invalid input for task validation
    # An explicit target may differ from the lowest spin in the same M_s sector.
    target = options.get('total_spin')
    if target is None:
        target = abs(spin) / 2
    basis = request.get('basis', system.get('basis'))
    nelecas = active_space.get('nelecas')
    nelecas = tuple(nelecas) if isinstance(nelecas, (list, tuple)) else nelecas
    return ncas, nelecas, charge, spin, target, str(basis or '').strip().lower(), frozen


class _PlanCase:
    """Attribute view of a plan-dict case; edits go to the same request dict."""

    def __init__(self, item: Dict[str, Any]):
        self.case_id = str(item.get('case_id'))
        variables = item.get('variables')
        self.variables: Dict[str, Any] = variables if isinstance(variables, dict) else {}
        if not isinstance(item.get('request'), dict):
            item['request'] = {}
        self.request = item['request']


def _drop_previous_links(cases: Sequence[_ScanCase]) -> None:
    """Remove links this module added, so re-chaining follows the current plan."""
    for case in cases:
        request = case.request if isinstance(case.request, dict) else {}
        solver = request.get('solver')
        solver = solver if isinstance(solver, dict) else {}
        options = solver.get('options')
        options = options if isinstance(options, dict) else {}
        provenance = options.get('orbital_restart_provenance')
        if isinstance(provenance, dict) and provenance.get('selection') == CAS_CONTINUATION_SELECTION:
            # An edited plan may have replaced our deferred link with a manual restart.
            if options.get('orbital_restart_manifest') == {
                'source_case_id': provenance.get('source_case_id'),
                'artifact_kind': CAS_ORBITAL_RESTART_KIND,
            }:
                options.pop('orbital_restart_manifest')
            options.pop('orbital_restart_provenance', None)


def chain_casscf_orbital_continuation_in_plan(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Apply chain_casscf_orbital_continuation to a serialized molecular plan."""
    if str(plan.get('system_type') or 'molecular').strip().lower() != 'molecular':
        return []
    items = [item for item in plan.get('cases') or [] if isinstance(item, dict)]
    return chain_casscf_orbital_continuation([_PlanCase(item) for item in items])


def chain_casscf_orbital_continuation(cases: Sequence[_ScanCase]) -> List[Dict[str, Any]]:
    """Link consecutive same-contract CASSCF cases; return one record per link.

    Plan order is the execution order, so a link always points to an earlier
    case. Cases whose neighbours use another method or active space start a new
    segment. Links added earlier by this function are rebuilt, so the chain
    stays consistent after active-space or method changes.
    """
    _drop_previous_links(cases)
    coordinate = scan_coordinate(cases)
    if coordinate is None:
        return []
    links = []
    previous = None
    for case in cases:
        request = case.request if isinstance(case.request, dict) else {}
        provider, options = active_space_solver_contract_from_request(request)
        contract = _cas_contract(request, provider, options)
        if contract is not None and previous is not None and previous[1] == contract:
            source = previous[0]
            solver = dict(request['solver']) if isinstance(request.get('solver'), dict) else {}
            solver.setdefault('name', 'fci')
            solver['options'] = options
            request['solver'] = solver
            options['orbital_restart_manifest'] = {
                'source_case_id': source.case_id,
                'artifact_kind': CAS_ORBITAL_RESTART_KIND,
            }
            record = {
                'selection': CAS_CONTINUATION_SELECTION,
                'coordinate': coordinate,
                'source_case_id': source.case_id,
                'source_coordinate_value': _numeric(source.variables.get(coordinate)),
                'target_case_id': case.case_id,
                'target_coordinate_value': _numeric(case.variables.get(coordinate)),
            }
            options['orbital_restart_provenance'] = {
                key: value for key, value in record.items() if key != 'target_case_id'
            }
            links.append(record)
        previous = (case, contract) if contract is not None else None
    return links


__all__ = [
    'CAS_CONTINUATION_SELECTION',
    'CAS_ORBITAL_RESTART_KIND',
    'chain_casscf_orbital_continuation',
    'chain_casscf_orbital_continuation_in_plan',
    'scan_coordinate',
]
