from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from pyscf_agent.backend.correlation.cas_execution import normalize_total_spin_options
from pyscf_agent.input_validation import finite_float_list, integer
from pyscf_agent.providers.block2.config import normalized_block2_provider_options
from pyscf_agent.registry.platform import unsupported_active_space_solver_message
from pyscf_agent.registry.solvers import solver_policy

from ..normalization import project_task_input


CAS_METHODS = ('casci', 'casscf')


def routed_request(inputs: Dict[str, Any], original: Dict[str, Any], *, recovery: bool = False) -> Dict[str, Any]:
    """Serialize a routed molecule using the existing adaptive plan's public field layout."""
    sections = ('active_space', 'analysis', 'post_cas', 'solver')
    if recovery:
        sections += ('runtime',)
    layout = {key: inputs[key] for key in sections if key in inputs}
    method = inputs['method']
    layout['method'] = method['name']
    for field in ('xc', 'restricted'):
        if field in method:
            layout[field] = method[field]
    return project_task_input(inputs, original, layout)


def request_method_name(request: Dict[str, Any]) -> str:
    method = request.get('method')
    return str((method.get('name') if isinstance(method, dict) else method) or '').strip().lower()


def normalize_active_space_solver_name(value: Any) -> Optional[str]:
    policy = solver_policy(value)
    return policy.name if policy else None


def _solver_options(value: Any, field: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f'{field} must be an object.')
    return copy.deepcopy(value)


def validate_adaptive_solver(request: Dict[str, Any]) -> None:
    """Validate declared CAS solver intent without requiring an already selected active space."""
    solver = request.get('solver')
    active = request.get('active_space')
    active = active if isinstance(active, dict) else {}
    for name, options in (
        (solver.get('name'), solver.get('options')) if isinstance(solver, dict) else (solver, None),
        (request.get('active_space_solver'), request.get('active_space_solver_options')),
        (active.get('target_solver'), active.get('target_solver_options')),
    ):
        if name is None and options is None:
            continue
        if options is not None and not isinstance(options, dict):
            raise ValueError('Adaptive molecular solver options must be an object.')
        policy = solver_policy('fci' if name is None else name)
        if not policy:
            raise ValueError(unsupported_active_space_solver_message(name))
        if policy.uses_block2:
            normalized_block2_provider_options(options, include_defaults=False)
        elif options:
            spin = request.get('system', {}).get('spin', 0)
            normalize_total_spin_options(options, integer(spin, 'spin'))
            nroots = integer(options.get('nroots', 1), 'solver.options.nroots')
            if nroots < 1:
                raise ValueError('solver.options.nroots must be a positive integer.')
            if options.get('state_average_weights') is not None:
                weights = finite_float_list(options['state_average_weights'], 'solver.options.state_average_weights')
                if nroots < 2 or len(weights) != nroots or min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-8:
                    raise ValueError('state_average_weights require multiple roots and one nonnegative '
                                     'weight per root, summing to one.')


def active_space_solver_contract_from_request(
    request: Dict[str, Any],
) -> tuple[Optional[str], Dict[str, Any]]:
    """Read an explicit CAS solver without replacing scientific intent."""

    if not isinstance(request, dict):
        return None, {}
    method = request_method_name(request)
    configured_options = _solver_options(
        request.get('active_space_solver_options', {}), 'active_space_solver_options',
    )
    solver = request.get('solver')
    solver_options: Dict[str, Any] = {}
    if isinstance(solver, dict):
        solver_name = normalize_active_space_solver_name(solver.get('name'))
        solver_options = _solver_options(solver.get('options', {}), 'solver.options')
        if not solver.get('name') and solver_options:
            solver_name = 'fci'
    else:
        solver_name = normalize_active_space_solver_name(solver)
    if method in CAS_METHODS and solver_name:
        return solver_name, solver_options

    configured = normalize_active_space_solver_name(request.get('active_space_solver'))
    if configured:
        return configured, configured_options

    active_space = request.get('active_space')
    active_space = active_space if isinstance(active_space, dict) else {}
    target_solver = normalize_active_space_solver_name(active_space.get('target_solver'))
    if target_solver:
        return (
            target_solver,
            _solver_options(active_space.get('target_solver_options', {}), 'active_space.target_solver_options'),
        )
    return None, {}


def structured_results_from_case_report(case_report: Dict[str, Any]) -> Dict[str, Any]:
    task_report = case_report.get('task_report') if isinstance(case_report, dict) else {}
    structured = task_report.get('structured_results') if isinstance(task_report, dict) else {}
    return structured if isinstance(structured, dict) else {}


def active_space_contract_from_case_report(
    case_report: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Extract the review contract produced by the shared ActiveSpaceAudit."""

    active_space = structured_results_from_case_report(case_report).get('active_space')
    if not isinstance(active_space, dict):
        return None
    if active_space.get('ncas') is None or active_space.get('nelecas') is None:
        return None
    orbital_indices = active_space.get('orbital_indices')
    if not orbital_indices:
        return None
    contract = {
        'enabled': True,
        'selection_method': 'manual',
        'ncas': active_space.get('ncas'),
        'nelecas': copy.deepcopy(active_space.get('nelecas')),
        'orbital_indices': copy.deepcopy(orbital_indices),
        'initial_mo_coeff': copy.deepcopy(active_space.get('initial_mo_coeff')),
        'approved': False,
    }
    if isinstance(active_space.get('audit_summary'), dict):
        contract['audit_summary'] = copy.deepcopy(active_space['audit_summary'])
    if isinstance(active_space.get('audit'), dict):
        audit = active_space['audit']
        selected_method = str(
            audit.get('selected_candidate_method')
            or (active_space.get('audit_summary') or {}).get('selected_candidate_method')
            or ''
        ).strip().lower()
        candidate_rows = audit.get('candidate_active_spaces')
        if selected_method and isinstance(candidate_rows, list):
            candidate_options = []
            for item in candidate_rows:
                if not isinstance(item, dict):
                    continue
                method_name = str(item.get('method') or '').strip().lower()
                if method_name in ('frontier_fallback', 'unresolved'):
                    continue
                if item.get('status') not in ('available', 'mapping_ambiguous'):
                    continue
                option_indices = item.get('orbital_indices')
                if not isinstance(option_indices, list) or not option_indices:
                    continue
                candidate_options.append({
                    key: copy.deepcopy(item.get(key))
                    for key in (
                        'method',
                        'role',
                        'status',
                        'ncas',
                        'estimated_nelecas',
                        'orbital_indices',
                        'initial_mo_coeff',
                        'target_summary',
                        'resolved_targets',
                        'projection_compaction',
                        'orbital_index_basis',
                    )
                    if item.get(key) is not None
                })
            if candidate_options:
                contract['candidate_options'] = candidate_options
            selected_candidate = next(
                (
                    item for item in candidate_rows
                    if isinstance(item, dict)
                    and str(item.get('method') or '').strip().lower() == selected_method
                ),
                None,
            )
            if isinstance(selected_candidate, dict):
                provenance_keys = (
                    'method',
                    'role',
                    'status',
                    'ncas',
                    'estimated_nelecas',
                    'target_summary',
                    'resolved_targets',
                    'projection_compaction',
                    'orbital_index_basis',
                )
                contract['candidate_provenance'] = {
                    key: copy.deepcopy(selected_candidate.get(key))
                    for key in provenance_keys
                    if selected_candidate.get(key) is not None
                }
        method_recommendation = audit.get('method_recommendation')
        if isinstance(method_recommendation, dict):
            contract['method_recommendation'] = copy.deepcopy(method_recommendation)
        consistency = audit.get('ncas_nelecas_consistency')
        if isinstance(consistency, dict):
            contract['audit'] = {
                'ncas_nelecas_consistency': copy.deepcopy(consistency),
            }
        orbital_rows = audit.get('orbitals')
        if isinstance(orbital_rows, list):
            expansion_orbitals = []
            for row in orbital_rows:
                if not isinstance(row, dict) or row.get('index') is None:
                    continue
                expansion_orbitals.append({
                    'index': row.get('index'),
                    'occupation': row.get('occupation'),
                    'occupation_alpha': row.get('occupation_alpha'),
                    'occupation_beta': row.get('occupation_beta'),
                })
            if expansion_orbitals:
                unrestricted_index_proxy = any(
                    row.get('occupation_alpha') is not None
                    or row.get('occupation_beta') is not None
                    for row in expansion_orbitals
                )
                contract['expansion_evidence'] = {
                    'orbital_count': len(expansion_orbitals),
                    'orbitals': expansion_orbitals,
                    'source': 'ActiveSpaceAudit canonical reference occupations',
                    'orbital_mapping': (
                        'unrestricted_index_proxy'
                        if unrestricted_index_proxy
                        else 'spatial_orbitals'
                    ),
                }
    return contract


STRONG_POST_CAS_CORRECTIONS = ('sc_nevpt2', 'none')


def apply_strong_post_cas_correction(request: Dict[str, Any], correction: Optional[str]) -> Dict[str, Any]:
    """Set the dynamic-correlation correction carried by a routed CAS request.

    CASSCF alone lacks the dynamic correlation that the coupled-cluster routes
    include, so a routed scan that switches CC -> CASSCF acquires a method offset
    of order 0.1-0.2 Eh in realistic basis sets.  ``correction='sc_nevpt2'``
    asks for SC-NEVPT2 on top of the CAS reference; ``'none'`` keeps bare CAS;
    ``None`` leaves an explicit request setting untouched.  The block2 DMRG
    active-space provider has no SC-NEVPT2 path, so that route always runs
    without the correction instead of failing validation.
    """

    post_cas = request.get('post_cas')
    if not isinstance(post_cas, dict):
        post_cas = {}
        request['post_cas'] = post_cas
    sc_nevpt2 = post_cas.get('sc_nevpt2')
    if not isinstance(sc_nevpt2, dict):
        sc_nevpt2 = {}
        post_cas['sc_nevpt2'] = sc_nevpt2
    solver, _ = active_space_solver_contract_from_request(request)
    policy = solver_policy(solver or 'fci')
    if policy and not policy.supports_sc_nevpt2:
        sc_nevpt2['enabled'] = False
    elif correction is None:
        sc_nevpt2.setdefault('enabled', False)
    else:
        name = str(correction).strip().lower()
        if name not in STRONG_POST_CAS_CORRECTIONS:
            raise ValueError('strong_post_cas must be one of: {0}'.format(', '.join(STRONG_POST_CAS_CORRECTIONS)))
        sc_nevpt2['enabled'] = name == 'sc_nevpt2'
    return request


__all__ = [
    'CAS_METHODS',
    'STRONG_POST_CAS_CORRECTIONS',
    'active_space_contract_from_case_report',
    'apply_strong_post_cas_correction',
    'active_space_solver_contract_from_request',
    'normalize_active_space_solver_name',
    'request_method_name',
    'routed_request',
    'structured_results_from_case_report',
]
