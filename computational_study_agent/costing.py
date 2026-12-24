from __future__ import annotations

from pyscf_agent.serialization import same_json

import copy
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pyscf_agent.registry import default_registry as default_platform_capability_registry
from pyscf_agent.registry.platform import minimum_output_roots
from pyscf_agent.registry.solvers import solver_policy
from pyscf_agent.backend.model_hamiltonian.fci_observables import full_diagonalization_resource_estimate
from pyscf_agent.backend.parsing import spec_builder, task_spec_from_partial
from pyscf_agent.backend.system_input import resolve_system_input, validate_atom_format
from pyscf_agent.contracts import SystemSpec, task_spec_to_dict
from pyscf_agent.input_validation import boolean

from .normalization import CAS_METHODS, canonical_task_input, normalize_system_type
from .task_input import cached_task_spec, molecular_execution_request


DEFAULT_RESOURCE_POLICY = {
    # These are review gates, not hard numerical accuracy limits.  They make
    # an expensive exact/CAS request explicit before the executor allocates it.
    'determinant_review_threshold': 1_000_000,
    'total_work_review_threshold': 10_000_000,
    'memory_review_mb': 512,
    # Work units are method-dependent scaling proxies. They remain useful in
    # reports, but are not scheduler limits and therefore do not gate by
    # default. A caller may explicitly opt into that policy.
    'review_work_estimates': False,
    'memory_limit_mb': None,
    'memory_limit_source': None,
    'resource_profile': None,
    'approved': False,
}


class CostApprovalRequired(RuntimeError):
    """Raised before an expensive plan is submitted to the task executor."""

    def __init__(self, estimate: Dict[str, Any]):
        self.estimate = copy.deepcopy(estimate)
        prefix = (
            'Plan exceeds the selected execution resource limit'
            if estimate.get('resource_limit_exceeded')
            else 'Plan requires explicit resource approval'
        )
        super().__init__(
            '{0}: {1}'.format(
                prefix,
                estimate.get('review_reason') or 'estimated computational cost exceeds the configured review threshold'
            )
        )


def bind_execution_resources(
    policy: Dict[str, Any], executor: Any, resource_profile: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Resolve the review limits and dispatch profile against the same executor."""
    bound = copy.deepcopy(policy)
    selected = resource_profile or policy.get('resource_profile')
    if selected:
        selected = str(selected).strip() or 'auto'
        bound['resource_profile'] = selected
    try:
        # Omitting the executor selects local execution.
        remote = getattr(executor, 'remote_capabilities', None)
        metadata = ({'supports_queue': False} if executor is None else
                    remote() if callable(remote) else executor.describe())
    except Exception:
        # Preserve a known allocation if a remote probe is temporarily unavailable.
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    local = metadata.get('supports_queue') is False
    # The cap that the user asked for stays in force under every executor.
    requested = _positive_mb(policy.get(
        'requested_memory_limit_mb' if policy.get('memory_limit_source') == 'slurm_profile' else 'memory_limit_mb'
    ))
    if (policy.get('memory_limit_source') == 'slurm_profile'
            and (local or selected != policy.get('resource_profile'))):
        # Keep explicit user limits. Only scheduler-derived limits expire here.
        for key in ('memory_limit_mb', 'memory_limit_source', 'requested_memory_limit_mb'):
            bound.pop(key, None)
        if requested:
            bound['memory_limit_mb'] = requested
        bound.pop('approval_scope', None)
        bound['approved'] = False
    if local:
        return bound, None

    limits = metadata.get('default_resource_limits')
    if selected and selected.lower() != 'auto':
        options = metadata.get('resource_profile_options')
        for item in options if isinstance(options, list) else ():
            if isinstance(item, dict) and str(item.get('id') or '').strip() == selected:
                limits = item
                break
    memory = _positive_mb(limits.get('memory_mb')) if isinstance(limits, dict) else None
    if memory:
        bound['resource_profile'] = selected or 'auto'
        if requested and requested <= memory:
            bound['memory_limit_mb'] = requested
            bound.pop('memory_limit_source', None)
            bound.pop('requested_memory_limit_mb', None)
        else:
            bound.update(memory_limit_mb=memory, memory_limit_source='slurm_profile')
            if requested:
                bound['requested_memory_limit_mb'] = requested
    return bound, selected


def _positive_mb(value: Any) -> Optional[int]:
    try:
        return max(0, int(value)) or None
    except (TypeError, ValueError):
        return None


def normalize_resource_policy(payload: Any = None) -> Dict[str, Any]:
    source = payload if isinstance(payload, dict) else {}
    policy = copy.deepcopy(DEFAULT_RESOURCE_POLICY)
    for key in (
        'determinant_review_threshold',
        'total_work_review_threshold',
        'memory_review_mb',
    ):
        try:
            value = int(source.get(key, policy[key]))
        except (TypeError, ValueError):
            value = policy[key]
        policy[key] = max(1, value)
    for key in ('review_work_estimates', 'approved'):
        policy[key] = boolean(source.get(key, False), 'resource_policy.' + key)
    policy['memory_limit_mb'] = _positive_mb(source.get('memory_limit_mb'))
    if _positive_mb(source.get('requested_memory_limit_mb')):
        policy['requested_memory_limit_mb'] = _positive_mb(source['requested_memory_limit_mb'])
    policy['memory_limit_source'] = str(source.get('memory_limit_source') or '').strip() or None
    policy['resource_profile'] = str(source.get('resource_profile') or '').strip() or None
    if 'approval_scope' in source:
        scope = source['approval_scope']
        policy['approval_scope'] = copy.deepcopy(scope) if isinstance(scope, dict) else {}
    return policy


def _comb(norb: Optional[int], nelec: Optional[int]) -> Optional[int]:
    if norb is None or nelec is None or norb < 0 or nelec < 0 or nelec > norb:
        return None
    try:
        return math.comb(int(norb), int(nelec))
    except (TypeError, ValueError):
        return None


def _electron_partition(total_electrons: Any, spin: Any = 0) -> Tuple[Optional[int], Optional[int]]:
    if isinstance(total_electrons, (list, tuple)) and len(total_electrons) >= 2:
        try:
            return int(total_electrons[0]), int(total_electrons[1])
        except (TypeError, ValueError):
            return None, None
    try:
        total = int(total_electrons)
        spin_value = int(spin or 0)
    except (TypeError, ValueError):
        return None, None
    if total < 0 or abs(spin_value) > total or (total + spin_value) % 2:
        return None, None
    return (total + spin_value) // 2, (total - spin_value) // 2


def _atom_electron_count(system: SystemSpec) -> Optional[int]:
    """Use PySCF when possible; return unknown rather than guessing chemistry."""
    try:
        from pyscf import gto  # pylint: disable=import-outside-toplevel

        mol = gto.M(
            atom=system.atom,
            basis='sto-3g',
            unit=system.unit,
            charge=system.charge,
            spin=system.spin,
            verbose=0,
        )
        return int(mol.nelectron)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, KeyError):
        return None


def molecular_dimensions(request: Dict[str, Any] | SystemSpec) -> Dict[str, Any]:
    """Use the same validated geometry for cost gates and adaptive recovery."""
    result: Dict[str, Any] = {
        'norb': None,
        'nalpha': None,
        'nbeta': None,
        'source': 'unavailable',
    }
    try:
        system = request if isinstance(request, SystemSpec) else resolve_system_input(request)
    except ValueError:
        # Estimates run before the task validator can report all case-specific
        # errors. Do not build a molecule or invent dimensions for invalid input.
        return result
    result['spin'] = system.spin
    # PySCF evaluates coordinate text, so only a checked geometry may reach it.
    if not system.atom or not system.basis or validate_atom_format(system.atom):
        return result
    try:
        from pyscf import gto  # pylint: disable=import-outside-toplevel

        mol = gto.M(
            atom=system.atom, basis=system.basis, unit=system.unit,
            charge=system.charge, spin=system.spin, verbose=0,
        )
        result.update({
            'norb': int(mol.nao_nr()),
            'nalpha': int(mol.nelec[0]),
            'nbeta': int(mol.nelec[1]),
            'source': 'pyscf_basis_count',
        })
        return result
    except Exception:
        total = _atom_electron_count(system)
        nalpha, nbeta = _electron_partition(total, system.spin)
        result.update({'nalpha': nalpha, 'nbeta': nbeta, 'source': 'electron_count_only'})
        return result


def _model_dimensions(request: Dict[str, Any]) -> Dict[str, Any]:
    model = request.get('model_hamiltonian') if isinstance(request.get('model_hamiltonian'), dict) else {}
    spec = model.get('spec') if isinstance(model.get('spec'), dict) else request.get('model_spec')
    spec = spec if isinstance(spec, dict) else {}
    sites = spec.get('sites') if isinstance(spec.get('sites'), list) else []
    nalpha, nbeta = _electron_partition(spec.get('nelec'))
    return {
        'norb': len(sites) or None,
        'nalpha': nalpha,
        'nbeta': nbeta,
        'source': 'model_hamiltonian_sites' if sites else 'unavailable',
    }


def _active_space_dimensions(request: Dict[str, Any], spin: int) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    active = request.get('active_space') if isinstance(request.get('active_space'), dict) else {}
    try:
        ncas = int(active.get('ncas'))
    except (TypeError, ValueError):
        return None, None, None
    nalpha, nbeta = _electron_partition(active.get('nelecas'), spin)
    return ncas, nalpha, nbeta


def _model_method_name(request: Dict[str, Any]) -> str:
    raw = (request.get('solver') or {}).get('name')
    return default_platform_capability_registry().canonical_capability_id(
        raw, namespace='model_hamiltonian.solver'
    ) or str(raw or '').strip().lower()


def _solver_options(request: Dict[str, Any]) -> Dict[str, Any]:
    raw = request.get('solver')
    if isinstance(raw, dict) and isinstance(raw.get('options'), dict):
        return raw['options']
    return {}


def _kuhf_cost(request: Dict[str, Any]) -> Dict[str, Any]:
    model = request.get('model_hamiltonian')
    spec = model.get('spec') if isinstance(model, dict) else None
    primitive = spec.get('primitive_cell') if isinstance(spec, dict) else None
    repetitions = primitive.get('repetitions') if isinstance(primitive, dict) else None
    options = _solver_options(request)
    mesh = options.get('kmesh', repetitions)
    if not isinstance(mesh, (list, tuple)) or len(mesh) != 2 or any(
        type(width) is not int or not 2 <= width <= 64 for width in mesh
    ):
        return {}
    kpoint_count = math.prod(mesh)
    orbital_count = 2  # This solver's admitted primitive cell has two lattice orbitals.
    capability = default_platform_capability_registry().capability('kuhf', namespace='model_hamiltonian.solver')
    if capability is None:
        return {}
    cycle_limit = (capability.metadata.get('numerics') or {}).get('max_cycle')
    if type(cycle_limit) is not int or cycle_limit <= 0:
        return {}
    return {
        'norb': kpoint_count * orbital_count, 'nalpha': kpoint_count, 'nbeta': kpoint_count,
        'source': 'kuhf_kmesh',
        'work_units': cycle_limit * kpoint_count * orbital_count ** 3,
        'memory_mb': round(kpoint_count * orbital_count ** 2 * 2 * 16 * 32 / (1024 ** 2), 2),
    }


def _job_name(request: Dict[str, Any]) -> str:
    raw = (request.get('job') or {}).get('name')
    return str(raw or 'single_point').strip().lower().replace('-', '_')


def _molecular_dynamics_cost_factors(request: Dict[str, Any]) -> Tuple[int, int]:
    molecular_dynamics = (
        request.get('molecular_dynamics')
        if isinstance(request.get('molecular_dynamics'), dict)
        else {}
    )
    try:
        steps = max(1, int(molecular_dynamics.get('steps') or 100))
    except (TypeError, ValueError):
        steps = 100
    try:
        stride = max(1, int(molecular_dynamics.get('sample_stride') or 10))
        offset = max(0, int(molecular_dynamics.get('sample_offset', 9)))
    except (TypeError, ValueError):
        stride, offset = 10, 9
    sampled_frames = len(range(offset, steps, stride)) if offset < steps else 0
    return steps, sampled_frames


def _dmet_block2_dimensions(
    request: Dict[str, Any],
    dimensions: Dict[str, Any],
    options: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Estimate the largest embedded impurity, including its bath orbitals."""
    model = request.get('model_hamiltonian') if isinstance(request.get('model_hamiltonian'), dict) else {}
    spec = model.get('spec') if isinstance(model.get('spec'), dict) else request.get('model_spec')
    spec = spec if isinstance(spec, dict) else {}
    primitive_cell = spec.get('primitive_cell') if isinstance(spec.get('primitive_cell'), dict) else {}
    try:
        basis_size = max(1, int(primitive_cell.get('basis_size') or 1))
    except (TypeError, ValueError):
        basis_size = 1

    fragment_sizes: List[int] = []
    if options.get('fragment_definition') == 'honeycomb_hexagon':
        fragment_sizes.append(6)
    for fragment in options.get('fragments') or []:
        if not isinstance(fragment, dict):
            continue
        indices = fragment.get('orbital_indices') or fragment.get('site_ids') or []
        if isinstance(indices, (list, tuple)) and indices:
            fragment_sizes.append(len(indices))
    impurity_site_ids = options.get('impurity_site_ids') or []
    if isinstance(impurity_site_ids, (list, tuple)) and impurity_site_ids:
        fragment_sizes.append(len(impurity_site_ids))
    try:
        impurity_size = int(options.get('impurity_size'))
    except (TypeError, ValueError):
        impurity_size = 0
    if impurity_size > 0:
        fragment_sizes.append(impurity_size)
    shape = options.get('impurity_shape') or []
    if isinstance(shape, (list, tuple)) and shape:
        try:
            fragment_sizes.append(basis_size * math.prod(max(1, int(item)) for item in shape))
        except (TypeError, ValueError):
            pass
    if not fragment_sizes:
        fragment_sizes.append(basis_size)

    fragment_norb = max(fragment_sizes)
    total_norb = dimensions.get('norb')
    embedded_norb = 2 * fragment_norb
    if total_norb is not None:
        embedded_norb = min(int(total_norb), embedded_norb)
    embedded_norb = max(1, int(embedded_norb))
    total_electrons = None
    if dimensions.get('nalpha') is not None and dimensions.get('nbeta') is not None:
        total_electrons = int(dimensions['nalpha']) + int(dimensions['nbeta'])
    embedded_electrons = (
        min(embedded_norb, max(0, int(round(total_electrons * embedded_norb / int(total_norb)))))
        if total_electrons is not None and total_norb
        else None
    )
    nalpha, nbeta = _electron_partition(embedded_electrons, 0)
    return {
        'norb': embedded_norb,
        'nalpha': nalpha,
        'nbeta': nbeta,
        'source': 'dmet_fragment_plus_bath_upper_bound',
    }, fragment_norb


def _analysis_outputs(request: Dict[str, Any]) -> List[str]:
    analysis = request.get('analysis') if isinstance(request.get('analysis'), dict) else {}
    outputs = analysis.get('outputs')
    if isinstance(outputs, str):
        outputs = [outputs]
    if not isinstance(outputs, (list, tuple)):
        return []
    return [str(item).strip().lower() for item in outputs if str(item).strip()]


def _ci_root_count(request: Dict[str, Any], system_type: str, outputs: List[str]) -> Optional[int]:
    minimum = minimum_output_roots(system_type, outputs)
    raw = _solver_options(request).get('nroots')
    if raw is None:
        return minimum
    # Drafts are costed before per-case validation. Do not allocate root
    # weights or assume a single root when the explicit count is invalid.
    try:
        count = int(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(raw, bool) or str(raw).strip() not in (str(count), f'{count}.0'):
        return None
    return count if count >= minimum else None


def _requires_full_fci_diagonalization(outputs: List[str], system_type: str, method: str) -> bool:
    if system_type != 'model_hamiltonian' or method != 'fci':
        return False
    return any(output in outputs for output in (
        'strong_correlation_diagnostics',
        'gap',
        'energy_levels',
        'energy_level_count',
        'many_body_basis_dimension',
    ))


def estimate_case_cost(case: Any, system_type: str) -> Dict[str, Any]:
    """Estimate relative work using only the dimensions available in a plan.

    The estimate is deliberately transparent: it is a planning safeguard, not
    a scheduler or a promise of wall time on a particular machine.
    """
    request = getattr(case, 'request', None) if not isinstance(case, dict) else case.get('request')
    request = request if isinstance(request, dict) else {}
    normalized_system = normalize_system_type(system_type)
    if normalized_system == 'model_hamiltonian':
        from .schema import StudyCase

        request = case.inputs if isinstance(case, StudyCase) else canonical_task_input(request)
        # Legacy inline cases may take the solver from the method, the
        # Hamiltonian or the task default. Never load a file during estimation.
        model_input = request.get('model_hamiltonian')
        if (not (request.get('solver') or {}).get('name') and isinstance(model_input, dict)
                and not model_input.get('input_file') and 'model_hamiltonian_input_file' not in request):
            request = spec_builder({'task_spec': request})['task_spec']
        method = _model_method_name(request)
        dimensions = _model_dimensions(request)
        system = request.get('system')
        spin = system.get('spin', 0) if isinstance(system, dict) else 0
    else:
        # A persisted task alone never authorizes reuse. Only a validated,
        # unchanged request from this process can take the fast path.
        try:
            resolved = cached_task_spec(case, normalized_system)
            if resolved is None:
                resolved = task_spec_to_dict(task_spec_from_partial(molecular_execution_request(request)))
        except (TypeError, ValueError):
            # Drafts are costed before validation reports each case's errors.
            # Never estimate a different task by guessing from malformed fields.
            request = {}
            method = ''
            dimensions = {'source': 'unavailable'}
        else:
            request = resolved
            method = request['method']['name']
            dimensions = molecular_dimensions(request)
        spin = dimensions.get('spin', 0)
    solver = (request.get('solver') or {}).get('name') or ''
    outputs = _analysis_outputs(request)
    job = _job_name(request)
    norb = dimensions.get('norb')
    nalpha = dimensions.get('nalpha')
    nbeta = dimensions.get('nbeta')
    model = 'scaling_proxy'
    determinant_count = None
    work_units = None
    memory_mb = None
    active_norb = None
    full_diagonalization = False
    full_diagonalization_details: Dict[str, Any] = {}
    bond_dimension = None
    sweeps = None
    nroots = None
    impurity_solver = None
    fragment_norb = None
    trajectory_steps = None
    sampled_frame_count = None
    block2_options: Optional[Dict[str, Any]] = None

    policy = solver_policy(solver, 'model_hamiltonian' if normalized_system == 'model_hamiltonian' else 'molecular')
    if policy and policy.uses_block2 and (normalized_system == 'model_hamiltonian' or method in CAS_METHODS):
        from .task_input import effective_solver_options

        block2_options = effective_solver_options({**request, 'task_type': normalized_system})
    elif normalized_system == 'model_hamiltonian' and solver == 'dmet':
        dmet_options = _solver_options(request)
        raw_impurity_solver = dmet_options.get('impurity_solver') or 'fci'
        impurity = solver_policy(raw_impurity_solver, 'impurity')
        if impurity and impurity.uses_block2:
            impurity_solver = impurity.name
            nested_options = dmet_options.get('impurity_solver_options')
            block2_options = nested_options if isinstance(nested_options, dict) else {}
            dimensions, fragment_norb = _dmet_block2_dimensions(request, dimensions, dmet_options)
            norb = dimensions.get('norb')
            nalpha = dimensions.get('nalpha')
            nbeta = dimensions.get('nbeta')

    if block2_options is not None:
        if normalized_system == 'molecular':
            active_norb, active_alpha, active_beta = _active_space_dimensions(request, spin)
            if active_norb is not None:
                norb, nalpha, nbeta = active_norb, active_alpha, active_beta
        from pyscf_agent.providers.block2.config import normalize_block2_options

        config = normalize_block2_options(block2_options)
        bond_dimension = max(config.bond_dimensions)
        sweeps = config.sweeps
        nroots = config.nroots
        if norb is not None:
            # Transparent tensor-network proxy. It represents contractions and
            # sweep storage, not a wall-time prediction for a particular node.
            work_units = int(nroots * sweeps * ((norb ** 3) * (bond_dimension ** 3) + (norb ** 4) * (bond_dimension ** 2)))
            memory_mb = round(8 * max(1, norb) * (bond_dimension ** 2) * 16 / (1024 ** 2), 2)
            model = (
                'dmet_block2_impurity_sweep_proxy'
                if impurity_solver is not None
                else 'block2_dmrg_sweep_proxy'
            )
    elif method == 'fci' or method in CAS_METHODS:
        nroots = _ci_root_count(request, normalized_system, outputs)
        if method in CAS_METHODS:
            active_norb, active_alpha, active_beta = _active_space_dimensions(request, spin)
            if active_norb is not None:
                norb, nalpha, nbeta = active_norb, active_alpha, active_beta
            model = 'cas_determinant_space'
        else:
            model = 'fci_determinant_space'
        alpha_strings = _comb(norb, nalpha)
        beta_strings = _comb(norb, nbeta)
        if alpha_strings is not None and beta_strings is not None and nroots is not None:
            determinant_count = alpha_strings * beta_strings
            macro_factor = 20 if method == 'casscf' else 1
            work_units = determinant_count * macro_factor * nroots
            # One CI vector per targeted state plus the shared work buffers.
            vectors = nroots + (5 if method == 'casscf' else 3)
            memory_mb = round(determinant_count * 8 * vectors / (1024 ** 2), 2)
            full_diagonalization = _requires_full_fci_diagonalization(outputs, normalized_system, method)
            if full_diagonalization:
                full_diagonalization_details = full_diagonalization_resource_estimate(determinant_count)
                model = 'fci_full_diagonalization'
                # Charge the dense diagnostic once, retaining the original
                # single-root budget and adding only extra solver roots.
                work_units = full_diagonalization_details['work_units'] + determinant_count * (nroots - 1)
                memory_mb = max(memory_mb, full_diagonalization_details['working_memory_mb'])
    elif method in ('mp2', 'ccsd', 'ccsd_t'):
        if norb is not None and nalpha is not None and nbeta is not None:
            nocc = max(nalpha, nbeta)
            nvir = max(0, norb - nocc)
            doubles = nocc * nocc * nvir * nvir
            multiplier = {'mp2': 1, 'ccsd': 12, 'ccsd_t': 40}.get(method, 1)
            work_units = doubles * multiplier
            memory_mb = round(doubles * 8 * (2 if method == 'mp2' else 8) / (1024 ** 2), 2)
            model = '{0}_tensor_proxy'.format(method)
    elif method == 'kuhf':
        estimate = _kuhf_cost(request)
        if estimate:
            dimensions = estimate
            norb, nalpha, nbeta = estimate['norb'], estimate['nalpha'], estimate['nbeta']
            work_units, memory_mb = estimate['work_units'], estimate['memory_mb']
            model = 'kuhf_kmesh_scf_proxy'
    elif method in ('hf', 'dft') and norb is not None:
        # SCF and analytic-gradient work are represented by a transparent
        # quartic AO proxy.  BOMD performs one such electronic-structure and
        # gradient evaluation per integrator frame.
        work_units = max(1, int(norb)) ** 4
        matrix_count = 8
        model = '{0}_scf_proxy'.format(method)
        if job == 'molecular_dynamics':
            trajectory_steps, sampled_frame_count = _molecular_dynamics_cost_factors(request)
            work_units *= trajectory_steps
            matrix_count += 2 * sampled_frame_count
            model = 'bomd_dft_gradient_proxy'
        memory_mb = round(
            max(1, int(norb)) ** 2 * 8 * matrix_count / (1024 ** 2),
            2,
        )

    status = 'estimated' if work_units is not None else 'unavailable'
    if full_diagonalization and not full_diagonalization_details.get('supported'):
        status = 'unsupported'
    return {
        'case_id': getattr(case, 'case_id', None) if not isinstance(case, dict) else case.get('case_id'),
        'label': getattr(case, 'label', None) if not isinstance(case, dict) else case.get('label'),
        'method': method or None,
        'job': job or None,
        'solver': solver or None,
        'impurity_solver': impurity_solver,
        'system_type': normalized_system,
        'estimation_model': model,
        'norb': norb,
        'active_norb': active_norb,
        'fragment_norb': fragment_norb,
        'trajectory_steps': trajectory_steps,
        'sampled_frame_count': sampled_frame_count,
        'nalpha': nalpha,
        'nbeta': nbeta,
        'dimension_source': dimensions.get('source'),
        'determinant_count': determinant_count,
        'work_units': work_units,
        'memory_mb': memory_mb,
        'full_diagonalization': full_diagonalization,
        'full_diagonalization_supported': (
            full_diagonalization_details.get('supported') if full_diagonalization else None
        ),
        'full_diagonalization_limit': (
            full_diagonalization_details.get('max_dimension') if full_diagonalization else None
        ),
        'dense_matrix_memory_mb': (
            full_diagonalization_details.get('matrix_memory_mb') if full_diagonalization else None
        ),
        'estimate_scope': ('initial_dmrg_schedule_only' if block2_options is not None else 'method_proxy'),
        'excluded_stages': (['adaptive_dmrg_extensions', 'final_dmrg_solve', 'casscf_orbital_iterations']
                            if block2_options is not None else []),
        'bond_dimension': bond_dimension,
        'sweeps': sweeps,
        'nroots': nroots,
        'status': status,
    }


def _gate_reasons(
    case_estimates: Iterable[Dict[str, Any]],
    totals: Dict[str, Any],
    policy: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    reasons: List[str] = []
    hard_limit_reasons: List[str] = []
    memory_limit_mb = policy.get('memory_limit_mb')
    for item in case_estimates:
        determinant_count = item.get('determinant_count')
        memory_mb = item.get('memory_mb')
        case_id = item.get('case_id') or 'case'
        if item.get('full_diagonalization') and item.get('full_diagonalization_supported') is False:
            hard_limit_reasons.append(
                '{0}: full FCI diagonalization requires determinant space no larger than {1:,}'.format(
                    case_id,
                    int(item.get('full_diagonalization_limit') or 0),
                )
            )
        if determinant_count is not None and determinant_count >= policy['determinant_review_threshold']:
            reasons.append('{0}: determinant space {1:,} reaches the review threshold'.format(case_id, determinant_count))
        if memory_mb is not None and memory_limit_mb is not None and memory_mb > memory_limit_mb:
            hard_limit_reasons.append(
                '{0}: estimated working memory {1:.1f} MB exceeds the {3} of {2:,} MB'.format(
                    case_id,
                    memory_mb,
                    int(memory_limit_mb),
                    'selected Slurm allocation' if policy.get('memory_limit_source') == 'slurm_profile'
                    else 'memory limit',
                )
            )
        elif memory_mb is not None and memory_limit_mb is None and memory_mb >= policy['memory_review_mb']:
            reasons.append('{0}: estimated working memory {1:.1f} MB reaches the review threshold'.format(case_id, memory_mb))
    if (
        policy.get('review_work_estimates')
        and totals['work_units'] is not None
        and totals['work_units'] >= policy['total_work_review_threshold']
    ):
        reasons.append('combined estimated work {0:,} reaches the review threshold'.format(totals['work_units']))
    return reasons, hard_limit_reasons


def estimate_plan_cost(cases: Iterable[Any], system_type: str, resource_policy: Any = None) -> Dict[str, Any]:
    policy = normalize_resource_policy(resource_policy)
    case_estimates = [estimate_case_cost(case, system_type) for case in cases]
    known_work = [item['work_units'] for item in case_estimates if item.get('work_units') is not None]
    known_memory = [item['memory_mb'] for item in case_estimates if item.get('memory_mb') is not None]
    totals = {
        'work_units': sum(known_work) if known_work else None,
        'peak_memory_mb': max(known_memory) if known_memory else None,
        'estimated_case_count': sum(1 for item in case_estimates if item.get('status') == 'estimated'),
        'unavailable_case_count': sum(1 for item in case_estimates if item.get('status') != 'estimated'),
    }
    review_reasons, hard_limit_reasons = _gate_reasons(case_estimates, totals, policy)
    approval_required = bool(review_reasons or hard_limit_reasons)
    resource_limit_exceeded = bool(hard_limit_reasons)
    approved = bool(policy['approved']) and not resource_limit_exceeded
    return {
        'schema': 'pyscf-agent.cost-estimate.v1',
        'version': 1,
        'status': 'blocked' if resource_limit_exceeded else ('review_required' if approval_required and not approved else 'ready'),
        'approval_required': approval_required,
        'approval_allowed': not resource_limit_exceeded,
        'approved': approved,
        'can_execute': not resource_limit_exceeded and (not approval_required or approved),
        'resource_limit_exceeded': resource_limit_exceeded,
        'review_reason': '; '.join(hard_limit_reasons + review_reasons) if approval_required else None,
        'policy': policy,
        'totals': totals,
        'cases': case_estimates,
        'notes': [
            'Estimates are dimension-based planning proxies, not guaranteed wall times.',
            'FCI/CAS work scales with targeted roots and alpha/beta determinant counts.',
            'Coupled-cluster estimates use tensor scaling proxies.',
            'FCI full-spectrum diagnostics use dense exact diagonalization and include a conservative dense working-set estimate.',
            'Work units are reported as relative scaling proxies and are not an approval gate unless explicitly enabled.',
        ],
    }


def combine_cost_estimates(estimates: Iterable[Dict[str, Any]], resource_policy: Any = None) -> Dict[str, Any]:
    """Aggregate staged adaptive plans without losing their per-stage detail."""
    policy = normalize_resource_policy(resource_policy)
    stage_estimates = [copy.deepcopy(item) for item in estimates if isinstance(item, dict)]
    cases: List[Dict[str, Any]] = []
    for index, estimate in enumerate(stage_estimates, start=1):
        for case in estimate.get('cases') or []:
            if isinstance(case, dict):
                item = copy.deepcopy(case)
                item['stage_index'] = index
                cases.append(item)
    aggregate = estimate_plan_cost([], 'staged', policy)
    aggregate['cases'] = cases
    known_work = [item.get('work_units') for item in cases if item.get('work_units') is not None]
    known_memory = [item.get('memory_mb') for item in cases if item.get('memory_mb') is not None]
    aggregate['totals'] = {
        'work_units': sum(known_work) if known_work else None,
        'peak_memory_mb': max(known_memory) if known_memory else None,
        'estimated_case_count': sum(1 for item in cases if item.get('status') == 'estimated'),
        'unavailable_case_count': sum(1 for item in cases if item.get('status') != 'estimated'),
        'stage_count': len(stage_estimates),
    }
    reasons, hard_limit_reasons = _gate_reasons(cases, aggregate['totals'], policy)
    resource_limit_exceeded = bool(hard_limit_reasons)
    approval_required = bool(reasons or hard_limit_reasons)
    approved = bool(policy['approved']) and not resource_limit_exceeded
    aggregate['approval_required'] = approval_required
    aggregate['approval_allowed'] = not resource_limit_exceeded
    aggregate['approved'] = approved
    aggregate['can_execute'] = not resource_limit_exceeded and (not approval_required or approved)
    aggregate['resource_limit_exceeded'] = resource_limit_exceeded
    aggregate['status'] = 'blocked' if resource_limit_exceeded else ('review_required' if approval_required and not approved else 'ready')
    aggregate['review_reason'] = '; '.join(hard_limit_reasons + reasons) if approval_required else None
    aggregate['stage_estimates'] = stage_estimates
    aggregate['notes'].append('Adaptive totals aggregate every configured initial-scan stage.')
    return aggregate


def _typed_cost_plan(plan: Any) -> Any:
    if isinstance(plan, dict):
        from .schema import StudyPlan

        return StudyPlan.from_dict(plan)
    return plan


def policy_for_new_stage(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Carry explicit Study-wide preauthorization, never a stage's review."""
    policy = copy.deepcopy(policy)
    if 'approval_scope' in policy:
        policy.pop('approval_scope')
        policy['approved'] = False
    return policy


def bind_continuation_budget(contract: Dict[str, Any], plans: Dict[str, Dict[str, Any]]) -> None:
    """Include the executable stages and their costs in the scientific review."""
    stages = {}
    for stage, plan in plans.items():
        estimate = plan['cost_estimate']
        stages[stage] = {
            'resource_profile': estimate['policy'].get('resource_profile'),
            'budget': copy.deepcopy(estimate['totals']),
        }
    contract['cost_scopes'] = stages


def same_approval(shown: Any, current: Dict[str, Any]) -> bool:
    """Whether the review saved in the report still describes the current proposal."""
    return isinstance(shown, dict) and all(
        same_json(shown.get(key), current.get(key)) for key in ('items', 'cost_scopes')
    )


def same_cost(left: Any, right: Dict[str, Any]) -> bool:
    """Compare the cases, budget and limits that a cost approval covers."""
    def terms(estimate):
        policy = normalize_resource_policy(estimate.get('policy'))
        for key in ('approved', 'approval_scope'):
            policy.pop(key, None)
        return [item.get('case_id') for item in estimate.get('cases') or []], estimate.get('totals'), policy

    return isinstance(left, dict) and same_json(terms(left), terms(right))


def ensure_plan_cost_estimate(plan: Any) -> Dict[str, Any]:
    return _refresh_plan_cost_estimate(plan, approve=False)


def approve_plan_cost(
    plan: Any, *, require_preview_match: bool = False, stage: str = 'static',
) -> Dict[str, Any]:
    """Approve the reviewed plan without replacing unrelated saved fields.

    Launching a saved retry or sweep must match its preview. A review action
    can instead select a new subset from a plan carrying an older estimate.
    """
    return _refresh_plan_cost_estimate(
        plan, approve=True, require_preview_match=require_preview_match, stage=stage,
    )


def _refresh_plan_cost_estimate(
    plan: Any, *, approve: bool, require_preview_match: bool = False, stage: str = 'static',
) -> Dict[str, Any]:
    payload = plan if isinstance(plan, dict) else None
    plan = _typed_cost_plan(plan)
    existing = getattr(plan, 'cost_estimate', None)
    existing_approved = False
    if isinstance(existing, dict) and existing:
        # A staged budget can include work beyond the selected plan. Ordinary
        # cached estimates are recomputed below, including stale hard limits.
        if approve and existing.get('stage_estimates') and existing.get('resource_limit_exceeded'):
            raise CostApprovalRequired(existing)
        saved_policy = existing.get('policy') or {}
        existing_approved = boolean(
            existing.get('approved', saved_policy.get('approved', False)), 'cost_estimate.approved',
        )
    policy = normalize_resource_policy(getattr(plan, 'resource_policy', None))
    # The compact scope survives reconstruction from a StudySpec without the
    # estimate. A legacy approved policy with no scope is still a preauthorization.
    scope = policy.pop('approval_scope', None)
    if approve:
        policy['approved'] = True
    elif isinstance(existing, dict) and existing:
        policy['approved'] = existing_approved
    estimate = estimate_plan_cost(
        getattr(plan, 'cases', []),
        getattr(plan, 'system_type', ''),
        policy,
    )
    current = True
    if approve:
        current = not require_preview_match or same_cost(existing, estimate)
    else:
        if isinstance(existing, dict) and existing:
            current = same_cost(existing, estimate)
        if scope is not None:
            stage = scope.get('stage')
            current = bool(
                current and stage and same_json(scope.get('budget'), estimate['totals'])
                and scope.get('resource_profile') == policy.get('resource_profile')
            )
    if estimate['approved'] and not current:
        # The cases, budget or limits changed since they were reviewed.
        policy['approved'] = False
        estimate['approved'] = estimate['policy']['approved'] = False
        estimate['can_execute'] = not estimate['approval_required']
        estimate['status'] = 'ready' if estimate['can_execute'] else 'review_required'
    if approve and not estimate['approved']:
        estimate['policy']['approved'] = False
        raise CostApprovalRequired(estimate)
    if estimate['approved'] and (approve or scope is not None):
        scope = {
            'stage': stage,
            'budget': copy.deepcopy(estimate['totals']),
            'resource_profile': policy.get('resource_profile'),
        }
        policy['approval_scope'] = scope
        estimate['policy']['approval_scope'] = copy.deepcopy(scope)
        estimate['approval'] = {
            **copy.deepcopy(scope),
            'case_ids': [item['case_id'] for item in estimate['cases']],
        }
    elif not approve and (existing_approved or scope is not None) and not estimate['approved']:
        policy['approved'] = estimate['policy']['approved'] = False
        estimate['approval_invalidated'] = True
        estimate['notes'].append('Previous cost approval was invalidated because the cases, budget or limits changed.')
    if payload is not None:
        payload.update(resource_policy=policy, cost_estimate=estimate)
    else:
        plan.resource_policy = policy
        plan.cost_estimate = estimate
    return estimate


def check_retry_budget(preview: Dict[str, Any], current: Dict[str, Any]) -> None:
    """Check both the reviewed request and the scheduler envelope before dispatch."""
    if not same_cost(preview, current):
        if not current['can_execute']:
            raise CostApprovalRequired(current)
        raise ValueError('Retry budget or resource profile changed; preview again')


def require_plan_cost_approval(plan: Any) -> Dict[str, Any]:
    estimate = ensure_plan_cost_estimate(plan)
    if not estimate.get('can_execute'):
        raise CostApprovalRequired(estimate)
    return estimate
