from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, Optional

from pyscf_agent.backend.correlation.cas_execution import normalize_total_spin_options
from pyscf_agent.cas_solver import validate_fci_options
from pyscf_agent.contracts import SolverSpec
from pyscf_agent.input_validation import finite_float_list, integer, validate_dataclass_input
from pyscf_agent.providers.block2.config import normalized_block2_provider_options
from pyscf_agent.registry.platform import minimum_output_roots, unsupported_active_space_solver_message
from pyscf_agent.registry.solvers import solver_policy

from ..normalization import (
    CAS_METHODS, active_space_solver_contract_from_request, project_task_input, request_method_name,
)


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


def normalize_active_space_solver_name(value: Any) -> Optional[str]:
    policy = solver_policy(value)
    return policy.name if policy else None


def _requested_roots(
    request: Dict[str, Any], options: Dict[str, Any], outputs: Optional[Iterable[str]],
) -> int:
    """Use the same default as execution, including outputs assigned by the Study."""
    requested = (request.get('analysis') or {}).get('outputs') or ()
    if isinstance(requested, str):
        requested = [requested]
    minimum = minimum_output_roots('molecular', [*requested, *(outputs or ())])
    count = integer(options.get('nroots', minimum), 'solver.options.nroots')
    if count < 1:
        raise ValueError('solver.options.nroots must be a positive integer.')
    return count


def validate_adaptive_solver(
    request: Dict[str, Any], outputs: Optional[Iterable[str]] = None,
) -> tuple[Optional[str], Dict[str, Any]]:
    """Validate the combined options against the intended provider before probing."""
    method = request_method_name(request)
    solver = validate_dataclass_input(request.get('solver', {}), SolverSpec, 'task_spec.solver')
    # Validate full-space FCI independently of the CAS target retained by the probe.
    if method == 'fci':
        if solver.get('name') and normalize_active_space_solver_name(solver['name']) != 'fci':
            raise ValueError('Full-space FCI requires the FCI solver. Specify a separate CAS solver '
                             'with active_space.target_solver.')
        settings = solver.get('options', {})
        validate_fci_options(method, settings)
        _requested_roots(request, settings, outputs)
    name, options = active_space_solver_contract_from_request(request, adaptive=method != 'fci')
    if name is None:
        return name, options
    policy = solver_policy(name)
    if not policy:
        raise ValueError(unsupported_active_space_solver_message(name))
    nroots = _requested_roots(request, options, outputs)
    if options.get('state_average_weights') is not None and nroots > 1:
        # Probe metadata and subsequent review contain diagnostic outputs only.
        # Keep the count that validated the weights across that transition.
        options['nroots'] = nroots
    if policy.uses_block2:
        normalized_block2_provider_options(options, include_defaults=False)
    elif options:
        if policy.name == 'fci':
            validate_fci_options(method if method in CAS_METHODS else 'casscf', options)
        spin = request.get('system', {}).get('spin', 0)
        normalize_total_spin_options(options, integer(spin, 'spin'))
        if options.get('state_average_weights') is not None:
            weights = finite_float_list(options['state_average_weights'], 'solver.options.state_average_weights')
            if nroots < 2 or len(weights) != nroots or min(weights) < 0 or abs(sum(weights) - 1.0) > 1e-8:
                raise ValueError('state_average_weights require multiple roots and one nonnegative '
                                 'weight per root, summing to one.')
    return name, options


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


def apply_strong_post_cas_correction(
    request: Dict[str, Any], correction: Optional[str], outputs: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Set the dynamic-correlation correction carried by a routed CAS request.

    CASSCF alone lacks the dynamic correlation that the coupled-cluster routes
    include, so a routed scan that switches CC -> CASSCF acquires a method offset
    of order 0.1-0.2 Eh in realistic basis sets.  ``correction='sc_nevpt2'``
    asks for SC-NEVPT2 on top of the CAS reference; ``'none'`` keeps bare CAS;
    ``None`` leaves an explicit request setting untouched.  The block2 DMRG
    active-space provider has no SC-NEVPT2 path, so that route always runs
    without the correction instead of failing validation.

    State-averaged CASSCF cannot carry the correction either. ``outputs`` lists
    the results that the routed case will report, which can require several
    roots. Only a correction that the policy would add is left out. One that the
    request itself enabled stays, so that validation reports the conflict.
    """

    post_cas = request.get('post_cas')
    if not isinstance(post_cas, dict):
        post_cas = {}
        request['post_cas'] = post_cas
    sc_nevpt2 = post_cas.get('sc_nevpt2')
    if not isinstance(sc_nevpt2, dict):
        sc_nevpt2 = {}
        post_cas['sc_nevpt2'] = sc_nevpt2
    solver, options = active_space_solver_contract_from_request(request)
    policy = solver_policy(solver or 'fci')
    if policy and not policy.supports_sc_nevpt2:
        sc_nevpt2['enabled'] = False
    elif correction is None:
        sc_nevpt2.setdefault('enabled', False)
    else:
        name = str(correction).strip().lower()
        if name not in STRONG_POST_CAS_CORRECTIONS:
            raise ValueError('strong_post_cas must be one of: {0}'.format(', '.join(STRONG_POST_CAS_CORRECTIONS)))
        state_averaged = request_method_name(request) == 'casscf' and _requested_roots(request, options, outputs) > 1
        sc_nevpt2['enabled'] = name == 'sc_nevpt2' and (not state_averaged or sc_nevpt2.get('enabled') is True)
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
