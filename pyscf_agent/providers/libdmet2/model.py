"""Public model workflow and result boundary for the libDMET2 native driver."""

from __future__ import annotations

import copy
import math
from pathlib import Path

from ..libdmet.density_restart import load_density_seed, state_metadata, validate_density
from .availability import libdmet2_availability
from .model_contracts import normalize_model_dmet_options, validate_model_dmet_request


_REQUIRED_NATIVE_CHECKS = frozenset({
    'dmet_energy_change', 'dmet_mean_field_density_change',
    'dmet_all_impurity_calls_converged', 'dmet_spin_particle_error',
    'dmet_physical_energy_reconstruction', 'dmet_embedding_basis_orthogonality',
    'dmet_lattice_mean_field_valid', 'dmet_spin_rdm2_contractions',
})


def _availability():
    status = libdmet2_availability()
    if not status['available'] or not status.get('model_dmet_available'):
        raise RuntimeError('Model DMET requires the libDMET2 RDMET/UDMET model API: '
                           + (status.get('reason') or ', '.join(status.get('missing_model_files', []))))
    return status


def _check_impurity_runtime(configuration):
    if configuration['impurity_solver'] == 'block2_dmrg':
        from ..block2.availability import block2_availability
        status = block2_availability()
        if not status.get('available'):
            raise RuntimeError('libDMET2 DMET with block2_dmrg requires the optional block2 provider: '
                               + (status.get('reason') or 'provider unavailable'))


def prepare_model_dmet_provider(state, invocation):
    from ...backend.state import append_log

    state = copy.deepcopy(state)
    task = state.get('task_spec') or {}
    if (task.get('task_type') != 'model_hamiltonian'
            or (task.get('solver') or {}).get('name') != 'dmet'
            or (task.get('embedding') or {}).get('provider') != 'libdmet2'):
        return state
    if getattr(invocation, 'configuration', None):
        raise ValueError('Configure libDMET2 model DMET through solver.options')
    availability = _availability()
    options = normalize_model_dmet_options(task['solver'].get('options'))
    errors, configuration = validate_model_dmet_request((task.get('model_hamiltonian') or {}).get('spec') or {}, options)
    if errors:
        raise ValueError('; '.join(errors))
    _check_impurity_runtime(configuration)
    task['solver']['options'] = options
    state['solver_provider'] = {'provider': 'libdmet2', 'method': 'dmet',
                                'system_type': 'model_hamiltonian',
                                'configuration': configuration, 'provenance': availability}
    append_log(state, 'info', 'provider.libdmet2.model_prepared', {
        'impurity_solver': configuration['impurity_solver'], 'reference': configuration['reference'],
        'lattice_shape': configuration['lattice_shape'], 'impurity_shape': configuration['impurity_shape'],
        'interacting_bath': configuration['interacting_bath'],
        'execution_mode': configuration['execution_mode'],
        'fragment_count': configuration['fragment_count'],
        'contains_intersite_v': configuration['contains_intersite_v'],
    })
    return state


def _finite_real(value, label):
    result = complex(value)
    if not math.isfinite(result.real) or not math.isfinite(result.imag) or abs(result.imag) > 1e-8:
        raise ValueError(label + ' must be finite and real')
    return float(result.real)


def _fragment_array(arrays, position, suffix):
    first = 'embedding_basis' if suffix == 'embedding_basis' else 'fragment_' + suffix
    if position == 0 and first in arrays:
        return arrays[first]
    key = 'fragment_{0}_{1}'.format(position + 1, suffix)
    if key not in arrays and suffix == 'embedding_basis':
        key = 'fragment_{0}_basis'.format(position + 1)
    return arrays.get(key)


def _check_arrays(arrays, spec, configuration, *, collect_local_rdms):
    import numpy as np

    metadata = state_metadata(spec, configuration, converged=False)
    # These are full densities in sorted Builder site order, per spin. The
    # correlated democratic density need not be globally N-representable, so
    # enforce occupation bounds only for the mean-field continuation artifact.
    arrays['mean_field_density_matrix'] = validate_density(
        arrays['mean_field_density_matrix'], metadata, np=np)
    nsite = configuration['site_count']
    nspin = 1 if configuration['reference'] == 'restricted' else 2
    global_rho = np.asarray(arrays['global_embedding_density_matrix_full'])
    if (global_rho.shape != (nspin, nsite, nsite) or not np.all(np.isfinite(global_rho))
            or not np.allclose(global_rho, global_rho.conj().transpose(0, 2, 1), atol=1e-7, rtol=0)):
        raise ValueError('libDMET2 global density must be finite Hermitian in the complete Builder site basis')
    populations = []
    for position, fragment in enumerate(configuration['fragments']):
        nimp = len(fragment['site_ids'])
        rho = np.asarray(_fragment_array(arrays, position, 'density_matrix'))
        if (rho.shape != (nspin, nimp, nimp) or not np.all(np.isfinite(rho))
                or not np.allclose(rho, rho.conj().transpose(0, 2, 1), atol=1e-7, rtol=0)):
            raise ValueError('libDMET2 impurity density has an invalid spin or orbital layout: ' + fragment['fragment_id'])
        if collect_local_rdms:
            rdm2 = np.asarray(_fragment_array(arrays, position, 'spin_rdm2'))
            allowed = (1, 3) if nspin == 1 else (3,)
            if (rdm2.ndim != 5 or rdm2.shape[0] not in allowed
                    or rdm2.shape[1:] != (nimp,) * 4 or not np.all(np.isfinite(rdm2))):
                raise ValueError('Requested model observables require finite impurity two-particle densities')
        counts = np.trace(rho, axis1=-2, axis2=-1).real
        populations.append(np.repeat(counts, 2) if nspin == 1 else counts)
    global_counts = np.trace(global_rho, axis1=-2, axis2=-1).real
    if nspin == 1:
        global_counts = np.repeat(global_counts, 2)
    return populations, float(np.max(np.abs(global_counts
                                      - [configuration['nalpha'], configuration['nbeta']])))


def _assemble_result(raw, arrays, log, files, spec, configuration, initialization, availability, *, collect_local_rdms):
    import numpy as np
    from ...result_quality import evaluate_quality_checks
    from ..libdmet.dmet import _ccsd_smearing_metadata, _spin_population_summary

    populations, particle_error = _check_arrays(arrays, spec, configuration, collect_local_rdms=collect_local_rdms)
    nsite = configuration['site_count']
    translated = configuration['execution_mode'] == 'translational'
    energy_per_site = _finite_real(raw['energy_per_site'], 'DMET energy per site')
    energy_total = _finite_real(raw.get('energy_total', energy_per_site * nsite), 'DMET total lattice energy')
    reported_fragments = raw.get('fragments') or raw.get('fragment_results')
    if reported_fragments is None and translated:
        reported_fragments = [{'energy': raw['energy_per_cell']}]
    if not isinstance(reported_fragments, list) or len(reported_fragments) != len(configuration['fragments']):
        raise ValueError('Native DMET must report every configured fragment')
    fragments = []
    for position, (configured, reported, counts) in enumerate(zip(configuration['fragments'], reported_fragments, populations)):
        for key in ('fragment_id', 'site_ids'):
            if key in reported and reported[key] != configured[key]:
                raise ValueError('Native DMET fragment membership/order differs from the resolved request')
        basis = _fragment_array(arrays, position, 'embedding_basis')
        if basis is None:
            raise ValueError('Native DMET did not retain the fragment embedding basis')
        fragment = {**copy.deepcopy(configured), **copy.deepcopy(reported)}
        fragment.update(energy=_finite_real(reported['energy'], 'Fragment energy'),
            energy_normalization='representative_fragment_estimate' if translated else 'finite_graph_fragment_partition',
            electron_count=float(counts.sum()), translation_equivalent=translated,
            embedding_orbital_count=int(basis.shape[-1]),
            spin_population={**_spin_population_summary(
                _fragment_array(arrays, position, 'density_matrix'), configuration, np),
                'nalpha': float(counts[0]), 'nbeta': float(counts[1])})
        fragments.append(fragment)
    fragment_sum = sum(f['energy'] for f in fragments)
    normalization_error = max(abs(energy_total - energy_per_site * nsite),
        abs(fragment_sum - (energy_per_site * len(fragments[0]['site_ids']) if translated else energy_total)))
    records = copy.deepcopy(raw['iteration_records'])
    final = records[-1] if records else {}
    checks = copy.deepcopy(raw.get('scientific_checks') or [])
    declared = {check.get('id') for check in checks if isinstance(check, dict)
                and check.get('required') is not False}
    checks.append({'id': 'libdmet2_model_required_native_evidence', 'category': 'constraint',
                   'observed': _REQUIRED_NATIVE_CHECKS <= declared,
                   'operator': 'equal', 'expected': True, 'required': True,
                   'source': 'libdmet2_model_adapter',
                   'missing_checks': sorted(_REQUIRED_NATIVE_CHECKS - declared)})
    for name, observed, op, limit, required in (
        ('energy_change', final.get('energy_change'), 'absolute_less_than', configuration['energy_tolerance'], True),
        ('mean_field_rdm1_change', final.get('mean_field_rdm1_change_max_abs'), 'less_than', configuration['density_tolerance'], True),
        ('density_fit_error', final.get('density_fit_error'), 'less_than', configuration['density_fit_tolerance'], False),
        ('energy_normalization', normalization_error, 'less_than', 1e-9 * max(1., abs(energy_total)), True),
        ('global_particle_count', particle_error, 'less_than', max(1e-5, nsite * 1e-5), True),
    ):
        checks.append({'id': 'libdmet2_model_' + name, 'category': 'convergence' if 'change' in name else 'constraint',
                       'observed': observed, 'operator': op, 'limit': limit, 'required': required,
                       'source': 'libdmet2_model_adapter'})
    checks.append({'id': 'libdmet2_model_native_converged', 'category': 'convergence',
                   'observed': bool(raw.get('converged')), 'operator': 'equal', 'expected': True,
                   'required': True, 'source': 'libdmet2_model_adapter'})
    quality = evaluate_quality_checks(checks)
    converged = bool(raw.get('converged') and quality['publication_eligible'])
    state = state_metadata(spec, configuration, converged=converged)
    state.update(provider='libdmet2', quality_passed=converged,
                 provider_source_sha256=availability.get('source_sha256'))
    reference_initialization = copy.deepcopy(initialization or raw.get('reference_density_initialization') or {})
    result = {
        'schema': 'pyscf-agent.dmet-result.v1', 'provider': 'libdmet2', 'method': 'dmet',
        'impurity_solver': configuration['impurity_solver'], 'converged': converged, 'energy': energy_total,
        'energy_per_site': energy_per_site,
        'energy_normalization': 'total_lattice_estimate' if translated else 'finite_graph_fragment_partition',
        'energy_unit': spec.get('energy_unit', 'a.u.'), 'site_count': nsite,
        'fragment_count': len(fragments), 'fragment_site_count': sum(len(f['site_ids']) for f in fragments),
        'fragment_electron_count': sum(f['electron_count'] for f in fragments),
        'fragments': fragments, 'configuration': copy.deepcopy(configuration),
        'reference_density_initialization': reference_initialization,
        'spin_reference': {'mode': 'restricted' if configuration['reference'] == 'restricted' else 'unrestricted_fixed_sz',
                           'initial_density_strategy': reference_initialization.get('strategy', configuration['reference_density_guess']),
                           'nalpha': configuration['nalpha'], 'nbeta': configuration['nbeta'],
                           'total_sz': configuration['physical_sz'], 'libdmet_sz': configuration['libdmet_sz']},
        **_ccsd_smearing_metadata(configuration),
        'mean_field_state': state,
        'iteration_history': {'schema': 'pyscf-agent.dmet-iteration-history.v1', 'converged': converged,
            'iteration_count': len(records), 'records': records, 'convergence_contract': {
                'energy_tolerance': configuration['energy_tolerance'], 'density_tolerance': configuration['density_tolerance'],
                'density_fit_tolerance': configuration['density_fit_tolerance'], 'density_fit_error_is_diagnostic_only': True,
                'energy_measure': 'energy_per_cell' if translated else 'finite_graph_total_energy',
            }},
        'initial_correlation_potential': {**raw.get('correlation_initialization', {'strategy': 'zero'}), 'array_key': 'initial_correlation_potential',
            'mean_field_baseline': 'reference_density_seed_hartree_fock',
            'mean_field_baseline_array_key': 'mean_field_baseline_potential'},
        'impurity_solver_details': copy.deepcopy(raw.get('impurity_calls') or []),
        'bath': copy.deepcopy(raw.get('bath') or {}), 'native_evidence': copy.deepcopy(raw),
        'quality_checks': checks, 'provenance': availability, 'provider_log': log,
        'provider_files': files, '_transient_dmet_arrays': arrays,
        '_transient_provider_logs': [dict(log, provider='libdmet2', kind='dmet_output_log', mime_type='text/plain')],
    }
    if raw.get('correlation_potential_fit'):
        result['iteration_history']['correlation_potential_fit'] = copy.deepcopy(raw['correlation_potential_fit'])
    for key in ('chemical_potential', 'impurity_chemical_potential_shift', 'chemical_potential_convention',
                'impurity_hamiltonians', 'numerical_array_metadata',
                'mean_field_energy_per_site', 'mean_field_energy_convention'):
        if key in raw:
            result[key] = copy.deepcopy(raw[key])
    return result


def run_hubbard_dmet(spec, options=None, *, scratch_directory=None, collect_local_rdms=False):
    import numpy as np

    errors, configuration = validate_model_dmet_request(spec, options)
    if errors:
        raise ValueError('; '.join(errors))
    if configuration['execution_mode'] == 'finite_graph':
        from .model_finite_graph import run_finite_graph_dmet as run_model_dmet
    else:
        from .model_adapter import run_model_dmet
    availability = _availability()
    _check_impurity_runtime(configuration)
    density, initialization = None, None
    if configuration.get('reference_density_source'):
        density, initialization = load_density_seed(spec, configuration, np=np)
        if configuration.get('correlation_potential_source'):
            initialization['transfer'] = 'mean_field_density_and_correlation_correction'
    raw, arrays, log, files = run_model_dmet(
        spec, configuration, scratch_directory=Path(scratch_directory or 'libdmet2-model-scratch').resolve(),
        reference_density=density, collect_local_rdms=collect_local_rdms,
    )
    try:
        return _assemble_result(raw, arrays, log, files, spec, configuration, initialization, availability,
                                collect_local_rdms=collect_local_rdms)
    except Exception as exc:
        from .runtime import LibDMET2ExecutionError
        raise LibDMET2ExecutionError(str(exc), provider_log=log, provider_files=files,
                                    stage='model_result_validation') from exc
