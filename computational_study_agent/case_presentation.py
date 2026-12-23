"""Read saved task identity for Study comparisons and read-only clients."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CaseIdentity:
    task_type: str
    method: str | None
    final_method: str | None
    solver: str | None
    basis: str | None
    active_space: dict[str, Any]

    @property
    def label(self) -> str | None:
        if self.final_method:
            return self.final_method
        # A model task's method may only describe the auxiliary HF reference.
        if self.task_type == 'model_hamiltonian':
            return self.solver or self.method
        return self.method or self.solver


def _name(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get('name')
    return (value.strip() or None) if isinstance(value, str) else None


def saved_results(task_report: Mapping[str, Any]) -> dict[str, Any]:
    """Older reports sometimes retain only the compact result projection."""
    return {**(task_report.get('compact_results') or {}), **(task_report.get('structured_results') or {})}


def case_identity(
    request: Mapping[str, Any],
    spec: Mapping[str, Any],
    results: Mapping[str, Any],
    model_spec: Mapping[str, Any],
) -> CaseIdentity:
    """Prefer executed evidence, falling back to planned and legacy fields."""
    sources = (results, spec, request)
    task_type = next((s['task_type'] for s in sources if s.get('task_type')),
                     'model_hamiltonian' if model_spec else 'molecular')
    method = _name(results.get('method')) or _name(spec.get('method')) or _name(request.get('method'))
    final_method = _name(results.get('final_method')) if results.get('final_energy') is not None else None
    solver = _name(results.get('solver')) or _name(spec.get('solver')) or _name(request.get('solver'))
    if task_type == 'model_hamiltonian':
        solver = solver or _name(model_spec.get('solver')) or method
    elif task_type == 'molecular' and method:
        if method.lower() in ('casci', 'casscf'):
            solver = solver or _name(request.get('active_space_solver'))
        elif method.lower() != 'fci' and solver and solver.lower() == 'fci':
            # Older TaskSpec dumps included the default active-space solver
            # even for methods which never invoked it.
            solver = None
    section = 'periodic' if task_type == 'periodic' else 'system'
    basis = None
    for source in sources:
        nested = source.get(section)
        basis = (nested.get('basis') if isinstance(nested, dict) else None) or source.get('basis')
        if basis:
            break
    active: dict[str, Any] = next((s['active_space'] for s in sources if isinstance(s.get('active_space'), dict)), {})
    return CaseIdentity(task_type, method, final_method, solver, basis, {
        key: results.get('cas_' + key, active.get(key)) for key in ('nelecas', 'ncas')
    })
