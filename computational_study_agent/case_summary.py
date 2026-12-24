"""Project task reports into Study comparisons without executing tasks or writing files."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from pyscf_agent.registry import default_registry
from pyscf_agent.registry.contracts import ObservableContract

from .case_presentation import case_identity, saved_results
from .schema import StudyCase, StudyPlan


class TaskSummaryInput(TypedDict, total=False):
    """Fields consumed from a task report, including pre-gate and blocked cases."""

    work_dir: str
    run_id: str
    execution_status: str
    gate_decisions: list[dict[str, Any]]
    task_spec: dict[str, Any]
    compact_results: dict[str, Any]
    structured_results: dict[str, Any]
    errors: list[dict[str, Any]]


MODEL_ENERGY_PARAMETER_COLUMNS = {
    'u',
    't',
    'v',
    'epsilon',
    'effective_t',
    'effective_v',
    'omega',
    'phononomega',
    'phonon_omega',
    'electronphonong',
    'electron_phonon_g',
    'g',
}
MODEL_ENERGY_PARAMETER_PREFIXES = (
    'u_',
    't_',
    'v_',
    'epsilon_',
    'omega_',
    'phonon_omega_',
    'phononomega_',
    'g_',
    'electron_phonon_g_',
    'electronphonong_',
)

MODEL_ENERGY_OBSERVABLE_COLUMNS = {
    item.id
    for item in default_registry().observables(
        namespace='model_hamiltonian.observable',
        planner_allowed=True,
    )
    if item.unit == 'energy'
}
MODEL_OBSERVABLE_SUMMARY_COLUMNS = {
    item.id: item.comparison_field
    for item in default_registry().observables(
        namespace='model_hamiltonian.observable',
        planner_allowed=True,
    )
    if item.comparison_field
}
STUDY_OBSERVABLES: dict[tuple[str, str], ObservableContract] = {
    (domain, item.id): item
    for domain in ('molecular', 'model_hamiltonian')
    for item in default_registry().observables(namespace=f'{domain}.observable', planner_allowed=True)
}
NO_RESULT_FIELDS = 'The task returned none of the requested result fields.'
MODEL_POSTPROCESSING_METRICS = tuple(
    default_registry().observables(
        namespace='postprocessing.metric',
        system_type='model_hamiltonian',
        backend_allowed=True,
    )
)

def _observable_value(results: Dict[str, Any], observable: str) -> Any:
    summary_column = MODEL_OBSERVABLE_SUMMARY_COLUMNS.get(observable)
    if summary_column:
        return results.get(summary_column)
    if observable == 'energy_gap':
        return results.get('gap')
    if observable in results:
        value = results[observable]
        if isinstance(value, dict) and value.get('kind') in ('site_vector', 'pair_matrix', 'q_vector'):
            return None
        return value
    return None


def _add_observable_group(
    row: Dict[str, Any], results: Dict[str, Any], group: ObservableContract, energy_unit: str,
) -> Optional[str]:
    """Keep grouped results numeric and return a reason for unavailable data."""
    values = {field: results[field] for field in group.result_fields if field in results}
    if not values:
        row[group.id] = None
        return NO_RESULT_FIELDS
    if group.unit in ('Hartree', 'energy'):
        values['energy_unit'] = energy_unit
    row[group.id] = values
    if group.result_shape == 'scalar_group':
        for field in group.result_fields:
            if field in values:
                row[field] = with_energy_unit(values[field], energy_unit)
        if group.id == 'homo_lumo':
            if results.get('frontier_orbitals'):
                row['frontier_orbitals'] = results['frontier_orbitals']
            if values.get('gap') is None:
                return 'No spin channel has both an occupied and a virtual orbital.'
    if group.result_shape == 'state_vector':
        for field in ('requested_root_count', 'computed_root_count', 'targeted_roots_complete'):
            if field in values:
                row[field] = values[field]
        states = values.get('state_energies') or []
        if len(states) < group.minimum_roots:
            return f'The task returned {len(states)} state energies, but {group.id} requires {group.minimum_roots}.'
        if values.get('targeted_roots_complete') is False:
            return 'The task returned only part of the requested state spectrum.'
        excitations = values.get('excitation_energies') or []
        if len(excitations) > 1:
            row['first_excitation_energy'] = with_energy_unit(excitations[1], energy_unit)
    return None


def _relative_run_dir(task_report: TaskSummaryInput, study_work_dir: Path) -> str:
    work_dir = task_report.get('work_dir')
    run_id = task_report.get('run_id')
    if not work_dir or not run_id:
        return ''
    run_dir = Path(str(work_dir)) / str(run_id)
    try:
        return str(run_dir.relative_to(study_work_dir))
    except ValueError:
        return str(run_dir)


def with_energy_unit(value: Any, unit: str) -> Any:
    if value is None or not unit:
        return value
    if isinstance(value, (int, float)):
        return '{0} {1}'.format(value, unit)
    return value


def _is_model_energy_parameter_column(name: str) -> bool:
    normalized = str(name or '').strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    compact = lowered.replace('-', '_')
    if compact in MODEL_ENERGY_PARAMETER_COLUMNS:
        return True
    return any(compact.startswith(prefix) for prefix in MODEL_ENERGY_PARAMETER_PREFIXES)


def _case_variables_with_units(case: StudyCase, energy_unit: str) -> Dict[str, Any]:
    variables: Dict[str, Any] = copy.deepcopy(case.variables)
    if not case.model_spec or not energy_unit:
        return variables
    for key, value in list(variables.items()):
        if _is_model_energy_parameter_column(key):
            variables[key] = with_energy_unit(value, energy_unit)
    return variables


def observable_artifact_payload(results: Dict[str, Any], observable: str) -> Any:
    value = results.get(observable)
    if isinstance(value, dict) and value.get('kind') in ('site_vector', 'pair_matrix', 'q_vector'):
        return value
    if isinstance(value, list):
        return {'kind': 'array', 'values': value}
    return None


def _diagnostic_value(results: Dict[str, Any], name: str, key: Optional[str] = None) -> Any:
    diagnostics = results.get('strong_correlation_diagnostics')
    items = diagnostics.get('diagnostics') if isinstance(diagnostics, dict) else None
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict) or item.get('name') != name:
            continue
        value = item.get('value')
        if key and isinstance(value, dict):
            return value.get(key)
        return value
    return None


def _model_filling(case: StudyCase, results: Dict[str, Any]) -> Any:
    diagnostics = results.get('strong_correlation_diagnostics')
    parameter_summary = diagnostics.get('parameter_summary') if isinstance(diagnostics, dict) else None
    if isinstance(parameter_summary, dict) and parameter_summary.get('filling') is not None:
        return parameter_summary.get('filling')
    sites = case.model_spec.get('sites') if isinstance(case.model_spec, dict) else None
    nelec = case.model_spec.get('nelec') if isinstance(case.model_spec, dict) else None
    if not isinstance(sites, list) or not sites or not isinstance(nelec, list) or len(nelec) != 2:
        return None
    try:
        return float((float(nelec[0]) + float(nelec[1])) / len(sites))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _add_model_scalar_summary(row: Dict[str, Any], case: StudyCase, results: Dict[str, Any], energy_unit: str) -> None:
    if results.get('task_type') != 'model_hamiltonian':
        return
    if str(results.get('solver') or '').strip().lower() != 'dmet':
        for column in ('reference_energy',):
            if results.get(column) is not None:
                row[column] = with_energy_unit(results.get(column), energy_unit)
    filling = _model_filling(case, results)
    if filling is not None:
        row['filling'] = filling
    gap = results.get('gap')
    if gap is None:
        gap = _diagnostic_value(results, 'many_body_gap', 'gap')
    if gap is not None:
        row['gap'] = with_energy_unit(gap, energy_unit)
    mean_field_gap = results.get('mean_field_gap')
    if mean_field_gap is None:
        mean_field_gap = _diagnostic_value(results, 'mean_field_homo_lumo_gap', 'gap')
    if mean_field_gap is not None:
        row['mean_field_gap'] = with_energy_unit(mean_field_gap, energy_unit)
    natural_fractionality = results.get('natural_occupation_fractionality')
    if natural_fractionality is None:
        natural_fractionality = _diagnostic_value(results, 'natural_orbital_occupations', 'average_fractionality')
    if natural_fractionality is None:
        natural_fractionality = _diagnostic_value(results, 'natural_orbital_occupations', 'max_fractionality')
    if natural_fractionality is not None:
        row['natural_occupation_fractionality'] = natural_fractionality
    fractional_count = results.get('fractional_natural_orbital_count')
    if fractional_count is None:
        fractional_count = _diagnostic_value(results, 'natural_orbital_occupations', 'fractional_orbital_count')
    if fractional_count is not None:
        row['fractional_natural_orbital_count'] = fractional_count
    max_t2 = results.get('max_double_excitation_amplitude')
    if max_t2 is None:
        max_t2 = _diagnostic_value(results, 'max_double_excitation_amplitude', 'max_abs_t2')
    if max_t2 is not None:
        row['max_double_excitation_amplitude'] = max_t2
    for metric in MODEL_POSTPROCESSING_METRICS:
        field = metric.comparison_field or metric.id
        if results.get(metric.id) is not None:
            row[field] = results[metric.id]
            continue
        diagnostic_name = metric.metadata.get('diagnostic_name')
        if not diagnostic_name:
            continue
        value = _diagnostic_value(
            results,
            str(diagnostic_name),
            key=metric.metadata.get('diagnostic_key'),
        )
        if value is not None:
            row[field] = value


def _add_molecular_scalar_summary(row: Dict[str, Any], results: Dict[str, Any]) -> None:
    if results.get('task_type') != 'molecular':
        return
    spin_state = results.get('spin_state')
    if isinstance(spin_state, dict) and spin_state.get('status') in ('matched', 'mismatch'):
        root_spin_square = spin_state.get('root_spin_square') or []
        if root_spin_square:
            row['cas_spin_square'] = root_spin_square[0]
        row['cas_target_total_spin'] = spin_state.get('target_total_spin')
        row['cas_spin_target_source'] = spin_state.get('target_source')
        row['cas_spin_state'] = spin_state['status']
    diagnostics = results.get('correlation_diagnostics')
    if not isinstance(diagnostics, dict):
        return
    t1_d1 = diagnostics.get('ccsd_t1_d1')
    if not isinstance(t1_d1, dict) or t1_d1.get('status') != 'available':
        return
    if t1_d1.get('t1') is not None:
        row['ccsd_t1'] = t1_d1['t1']
    if t1_d1.get('d1') is not None:
        row['ccsd_d1'] = t1_d1['d1']


def _dmrg_result(results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    direct = results.get('dmrg_result')
    if isinstance(direct, dict):
        return direct
    cas_result = results.get('cas_result')
    nested = cas_result.get('dmrg_result') if isinstance(cas_result, dict) else None
    return nested if isinstance(nested, dict) else None


def _add_dmrg_scalar_summary(row: Dict[str, Any], results: Dict[str, Any], energy_unit: str) -> None:
    dmrg = _dmrg_result(results)
    if not isinstance(dmrg, dict):
        return
    state_energies = dmrg.get('state_energies')
    if isinstance(state_energies, list):
        row['dmrg_state_count'] = len(state_energies)
    excitation_energies = dmrg.get('excitation_energies')
    if isinstance(excitation_energies, list) and len(excitation_energies) > 1:
        row['first_excitation_energy'] = with_energy_unit(excitation_energies[1], energy_unit)
    entanglement = dmrg.get('entanglement_diagnostics')
    if isinstance(entanglement, dict):
        scalar_fields = {
            'max_single_orbital_entropy': 'max_single_orbital_entropy',
            'mean_single_orbital_entropy': 'mean_single_orbital_entropy',
            'max_mutual_information': 'max_mutual_information',
            'max_bipartite_entanglement': 'max_bipartite_entanglement',
        }
        for source, target in scalar_fields.items():
            if entanglement.get(source) is not None:
                row[target] = entanglement[source]
    symmetry = dmrg.get('symmetry_analysis')
    if isinstance(symmetry, dict):
        for source, target in (
            ('particle_number', 'dmrg_particle_number'),
            ('spin_square', 'dmrg_spin_square'),
            ('inferred_total_spin', 'dmrg_inferred_total_spin'),
            ('spin_square_deviation', 'dmrg_spin_square_deviation'),
        ):
            if symmetry.get(source) is not None:
                row[target] = symmetry[source]
    convergence = dmrg.get('convergence')
    if isinstance(convergence, dict):
        if convergence.get('final_discarded_weight') is not None:
            row['dmrg_final_discarded_weight'] = convergence['final_discarded_weight']
        if convergence.get('final_energy_change') is not None:
            row['dmrg_final_energy_change'] = with_energy_unit(
                convergence['final_energy_change'],
                energy_unit,
            )
    error_estimate = dmrg.get('energy_error_estimate')
    if isinstance(error_estimate, dict) and error_estimate.get('status') == 'available':
        if error_estimate.get('estimated_absolute_error') is not None:
            row['dmrg_estimated_energy_error'] = with_energy_unit(
                error_estimate['estimated_absolute_error'],
                energy_unit,
            )
        if error_estimate.get('extrapolated_energy') is not None:
            row['dmrg_extrapolated_energy'] = with_energy_unit(
                error_estimate['extrapolated_energy'],
                energy_unit,
            )
        row['dmrg_error_estimate_method'] = error_estimate.get('method')
    recovery = dmrg.get('recovery_recommendation')
    if isinstance(recovery, dict):
        row['dmrg_recovery_action'] = recovery.get('recommended_action')
        row['dmrg_failure_class'] = recovery.get('failure_class')
        row['dmrg_recovery_summary'] = recovery.get('summary')
        row['dmrg_automatic_retry_safe'] = recovery.get('automatic_retry_safe')
    adaptive_schedule = dmrg.get('adaptive_schedule')
    if isinstance(adaptive_schedule, dict):
        row['dmrg_adaptive_stages'] = adaptive_schedule.get('adaptive_stages_used')
        row['dmrg_final_bond_dimension'] = adaptive_schedule.get('final_bond_dimension')
        row['dmrg_adaptive_budget_exhausted'] = adaptive_schedule.get('budget_exhausted')
    restart = dmrg.get('restart')
    if isinstance(restart, dict) and restart.get('requested'):
        row['mps_restart_applied'] = bool(restart.get('applied'))
        if restart.get('source_case_id'):
            row['mps_restart_source_case'] = restart['source_case_id']


def _add_common_scalar_summary(row: Dict[str, Any], results: Dict[str, Any], energy_unit: str) -> None:
    final_energy = results.get('final_energy')
    if final_energy is None:
        final_energy = results.get('energy')
    if final_energy is not None:
        row['final_energy'] = with_energy_unit(final_energy, energy_unit)
    if results.get('energy_per_site') is not None:
        row['energy_per_site'] = with_energy_unit(results['energy_per_site'], '{0}/site'.format(energy_unit))
    for field in ('energy_over_abs_t', 'energy_per_site_over_abs_t'):
        if results.get(field) is not None:
            row[field] = results[field]
    is_dmet = (
        results.get('task_type') == 'model_hamiltonian'
        and str(results.get('solver') or '').strip().lower() == 'dmet'
    )
    if is_dmet:
        return
    for field in ('correlation_reference', 'reference_converged', 'reference_status'):
        if results.get(field) is not None:
            row[field] = results[field]
    for column in ('reference_energy',):
        if column not in row and results.get(column) is not None:
            row[column] = with_energy_unit(results.get(column), energy_unit)


def case_summary(
    case: StudyCase,
    task_report: TaskSummaryInput,
    observables: List[str],
    study_work_dir: Path,
    *,
    execution_source: str = 'executed',
    attempt_count: int = 1,
) -> Dict[str, Any]:
    structured = saved_results(task_report)
    execution_status = str(task_report.get('execution_status') or '').strip().lower()
    quality_decision = next((
        decision for decision in reversed(task_report.get('gate_decisions') or [])
        if isinstance(decision, dict)
        and decision.get('gate_id') == 'task.execution_quality'
    ), {})
    details = quality_decision.get('details')
    quality_details = details if isinstance(details, dict) else {}
    quality_status = str(quality_details.get('quality_status') or 'legacy')
    publication_eligible = quality_details.get('publication_eligible')
    if execution_status != 'succeeded':
        publication_eligible = False
    energy_unit = str(structured.get('energy_unit') or case.model_spec.get('energy_unit') or '').strip()
    if not energy_unit and structured.get('task_type') != 'model_hamiltonian':
        energy_unit = 'Ha'
    row: Dict[str, Any] = {
        'case_id': case.case_id,
        'label': case.label,
        'status': task_report.get('execution_status'),
        'quality_status': quality_status,
        'publication_eligible': publication_eligible,
        'run_dir': _relative_run_dir(task_report, study_work_dir),
        'execution_source': execution_source,
        'attempt_count': attempt_count,
    }
    # Preserve authored axes in the case record without allowing a coordinate
    # named "status" or "case_id" to replace measured execution metadata.
    for name, value in _case_variables_with_units(case, energy_unit).items():
        if name not in row:
            row[name] = value
    spec = task_report.get('task_spec') or case.prepared_task.get('task_spec') or {}
    identity = case_identity(case.inputs, spec, structured, case.model_spec)
    provider = identity.solver or (identity.method if identity.method not in ('casci', 'casscf') else None)
    missing_observables = {}
    for observable in observables:
        if observable == 'correlation_energy':
            continue
        contract = STUDY_OBSERVABLES.get((identity.task_type, observable))
        # A historical report may lack the solver identity or use an old alias.
        # Capability metadata can explain an absence, never erase measured data.
        unavailable = (f'Not applicable to {provider}.' if contract and provider
                       and not contract.supports_solver(provider) else None)
        if contract and contract.result_shape in ('scalar_group', 'state_vector'):
            reason = _add_observable_group(row, structured, contract, energy_unit)
            if reason and execution_status == 'succeeded':
                missing_observables[observable] = (unavailable or reason) if row[observable] is None else reason
            continue
        value = _observable_value(structured, observable)
        if value is None and execution_status == 'succeeded':
            if observable in (structured.get('missing_requested_outputs') or []):
                missing_observables[observable] = structured.get('missing_outputs_reason') or NO_RESULT_FIELDS
            elif unavailable or identity.task_type == 'molecular':
                missing_observables[observable] = unavailable or NO_RESULT_FIELDS
        row[observable] = with_energy_unit(value, energy_unit) if observable in MODEL_ENERGY_OBSERVABLE_COLUMNS else value
        if observable == 'dipole' and structured.get('dipole_source'):
            row['dipole_source'] = structured['dipole_source']
    if missing_observables:
        row['missing_observables'] = missing_observables
    _add_common_scalar_summary(row, structured, energy_unit)
    _add_model_scalar_summary(row, case, structured, energy_unit)
    _add_molecular_scalar_summary(row, structured)
    _add_dmrg_scalar_summary(row, structured, energy_unit)
    if not row.get('dmrg_recovery_action'):
        for error in reversed(task_report.get('errors') or []):
            details = error.get('details') if isinstance(error, dict) else None
            recovery = details.get('recovery_recommendation') if isinstance(details, dict) else None
            if not isinstance(recovery, dict):
                continue
            if error.get('code') == 'spin_state_mismatch':
                row['cas_spin_recovery_action'] = recovery.get('recommended_action')
                row['cas_spin_recovery_summary'] = recovery.get('summary')
                break
            row['dmrg_recovery_action'] = recovery.get('recommended_action')
            row['dmrg_failure_class'] = recovery.get('failure_class')
            row['dmrg_recovery_summary'] = recovery.get('summary')
            row['dmrg_automatic_retry_safe'] = recovery.get('automatic_retry_safe')
            break
    if identity.task_type != 'model_hamiltonian' and identity.method:
        row['method'] = identity.method
    if identity.solver:
        row['solver'] = identity.solver
    if identity.basis:
        row['basis'] = identity.basis
    if identity.final_method:
        row['final_method'] = identity.final_method
    return row


def comparison_table_text(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return ''
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    lines = ['\t'.join(columns)]
    for row in rows:
        lines.append('\t'.join('' if row.get(column) is None else str(row.get(column)) for column in columns))
    return '\n'.join(lines) + '\n'


def study_summary(plan: StudyPlan, rows: List[Dict[str, Any]]) -> str:
    succeeded = sum(1 for row in rows if row.get('status') == 'succeeded')
    pieces = [
        'Computational Study completed.',
        'name={0}'.format(plan.name),
        'objective={0}'.format(plan.objective),
        'system_type={0}'.format(plan.system_type),
        'cases={0}'.format(len(rows)),
        'succeeded={0}'.format(succeeded),
    ]
    energies = [
        row['energy']
        for row in rows
        if isinstance(row.get('energy'), (int, float))
    ]
    if energies:
        pieces.append('energy_min={0}'.format(min(energies)))
        pieces.append('energy_max={0}'.format(max(energies)))
    return '; '.join(pieces)
