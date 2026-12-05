"""Run bounded, opt-in libDMET2 native and provider numerical benchmarks.

This harness does not install dependencies, alter libDMET2, or submit user jobs.
Each case runs in a fresh subprocess and temporary working directory. Only logs
and structured evidence are retained unless --keep-work-dir is requested.
Workflow cases also retain their prepared and executed application artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback


CASES = {
    'hubbard_1d_rhf': {
        'module': 'dmet.test.test_rdmet',
        'function': 'test_hubbard_1d_rhf',
        'reference_energy': -0.595581324745 * 2,
        'tolerance': 1e-5,
        'energy_unit': 'hopping_t',
        'normalization': 'two_site_impurity_cell',
    },
    'periodic_h2_rhf': {
        'module': 'dmet.test.test_rdmet',
        'function': 'test_rdmet',
        'reference_energy': -0.8605063783,
        'tolerance': 1e-5,
        'energy_unit': 'hartree',
        'normalization': 'primitive_cell',
    },
}
DEFAULT_CASES = tuple(CASES)
NAMESPACES = ('libdmet', 'libdmet2')
for _solver in ('fci', 'ccsd'):
    CASES[f'adapter_gamma_h2_{_solver}'] = {
        'kind': 'adapter', 'solver': _solver, 'tolerance': 1e-6,
        'energy_unit': 'hartree', 'normalization': 'primitive_cell',
    }
    CASES[f'workflow_h2_{_solver}'] = {
        'kind': 'workflow', 'solver': _solver,
        'energy_unit': 'hartree', 'normalization': 'primitive_cell',
    }
for _first in ('legacy', 'libdmet2'):
    CASES[f'coexistence_{_first}_first'] = {
        'kind': 'coexistence', 'first': _first,
        'legacy_reference_energy_per_site': -0.586516085615,
        'legacy_reference_tolerance': 1e-4,
        'repeat_energy_tolerance': 1e-10,
    }

_H4_NATIVE_ENERGIES = {
    'gamma': {'fci': -1.8306316363220192, 'ccsd': -1.830610456153841},
    '3k': {'fci': -1.9930181613758393, 'ccsd': -1.9930017465564778},
}
for _mesh in ('gamma', '3k'):
    for _solver in ('fci', 'ccsd'):
        CASES[f'workflow_multifragment_h4_{_mesh}_{_solver}'] = {
            'kind': 'workflow', 'solver': _solver, 'multifragment': True,
            'kmesh': [1, 1, 1 if _mesh == 'gamma' else 3],
            'native_reference_energy': _H4_NATIVE_ENERGIES[_mesh][_solver],
            'native_parity_tolerance': 1e-5, 'independent_gamma': _mesh == 'gamma',
            'energy_unit': 'hartree', 'normalization': 'primitive_cell',
        }
CASES['workflow_multifragment_h4_3k_fci_reversed'] = {
    **CASES['workflow_multifragment_h4_3k_fci'], 'compare_reversed': True,
}
CASES['workflow_multifragment_h4_gamma_pao_fci'] = {
    **CASES['workflow_multifragment_h4_gamma_fci'], 'basis': 'gth-dzv',
    'native_reference_energy': -1.8743918316191188, 'independent_gamma': False,
}
CASES['workflow_multifragment_h4_gamma_unequal_fci'] = {
    **CASES['workflow_multifragment_h4_gamma_fci'], 'unequal_partition': True,
    'native_reference_energy': -1.8286278948142312, 'independent_gamma': False,
}
CASES['workflow_multifragment_h4_gamma_pao_rank_rejection'] = {
    **CASES['workflow_multifragment_h4_gamma_pao_fci'],
    'unequal_partition': True, 'expected_rank_rejection': True,
}


def _application_imports() -> None:
    # Add this checkout for provider tests, while the native library is sourced
    # from the caller-selected external PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def adapter_benchmark(case: dict, output: Path, namespace: str) -> dict:
    _application_imports()
    import numpy as np
    from pyscf import fci
    from pyscf.pbc import gto, scf
    from pyscf_agent.providers.libdmet2.adapter import run_periodic_dmet

    make_lo = importlib.import_module(f'{namespace}.lo.make_lo')

    cell = gto.Cell()
    cell.a = np.diag([5., 5., 3.])
    cell.atom = 'H 0 0 0; H 0 0 1.5'
    cell.basis = '321g'
    cell.verbose = 4
    cell.precision = 1e-10
    cell.build()
    mean_field = scf.KRHF(cell, cell.make_kpts([1, 1, 1]), exxdiv=None).density_fit()
    mean_field.conv_tol = 1e-12
    mean_field.kernel()
    coefficients, core, valence, virtual = make_lo.get_iao(
        mean_field, minao='minao', occ_smearing=False, full_return=True)
    task = {
        'task_type': 'periodic', 'system': {'spin': 0},
        'method': {'name': 'hf', 'restricted': True},
        'periodic': {'kmesh': [1, 1, 1], 'density_fitting_method': 'gdf', 'exxdiv': 'none'},
        'embedding': {'enabled': True, 'provider': 'libdmet2', 'localization_method': 'iao_pao'},
        'solver': {'name': 'dmet', 'options': {'impurity_solver': case['solver']}},
    }
    try:
        result, arrays, log, files = run_periodic_dmet(
            mean_field, task, scratch_directory=Path.cwd() / 'adapter',
            coefficients=coefficients,
            fragments=[{'fragment_id': 'unit-cell', 'orbital_indices': list(range(cell.nao_nr()))}],
            orbital_partition={'core': [int(i) for i in core],
                               'valence': [int(i) for i in valence],
                               'virtual': [int(i) for i in virtual]})
    except Exception as error:
        log = getattr(error, 'provider_log', {})
        if log.get('path'):
            shutil.copy2(log['path'], output.with_suffix('.provider.log'))
        raise
    saved_log = output.with_suffix('.provider.log')
    shutil.copy2(log['path'], saved_log)
    # At Gamma the complete-cell impurity contains the full orbital space.
    # With two electrons, FCI independently verifies both FCI and CCSD energies.
    orbitals = np.asarray(mean_field.mo_coeff[0])
    h1 = orbitals.conj().T @ mean_field.get_hcore()[0] @ orbitals
    eri = mean_field.with_df.ao2mo(orbitals, compact=True)
    reference, _ = fci.direct_spin1.kernel(h1.real, eri.real, cell.nao_nr(),
                                         cell.nelectron, ecore=mean_field.energy_nuc(), tol=1e-12)
    error = abs(result['energy'] - float(reference))
    from pyscf_agent.result_quality import evaluate_quality_checks
    quality = evaluate_quality_checks(result['quality_checks'])
    return {'energy': result['energy'], 'independent_fci_energy': float(reference),
            'absolute_energy_error': error, 'provider_result': result,
            'result_quality': quality,
            'provider_log': str(saved_log),
            'array_shapes': {key: list(value.shape) for key, value in arrays.items()},
            'native_file_count': len(files),
            'passed': bool(result['converged'] and error < case['tolerance']
                           and quality['publication_eligible'])}


def verify_multifragment_evidence(requested: list, preparation: dict, result: dict) -> dict:
    """Check review identity and independent sums, including every solver call."""
    audit = preparation['audit']['fragment_partition']
    identity = lambda fragment: {key: fragment[key] for key in ('fragment_id', 'label', 'orbital_indices')}
    if [identity(fragment) for fragment in audit['fragments']] != requested:
        raise AssertionError('Reviewed fragment identities or memberships differ from the request')
    if audit['sha256'] != result['fragment_partition_sha256']:
        raise AssertionError('Execution partition fingerprint differs from the reviewed partition')
    fragments = result['fragment_results']
    if len(fragments) != len(requested) or [identity(fragment) for fragment in fragments] != requested:
        raise AssertionError('Execution did not preserve every reviewed fragment')
    details = result['impurity_solver_details']
    if len(details) != len(requested) or [item['fragment_id'] for item in details] != [item['fragment_id'] for item in requested]:
        raise AssertionError('Missing independent impurity solver evidence')
    for fragment, reviewed, solver in zip(fragments, audit['fragments'], details):
        for key in ('valence_orbital_indices', 'virtual_orbital_indices'):
            if fragment[key] != reviewed[key]:
                raise AssertionError('Executed fragment orbital roles differ from review')
        population = fragment['impurity_electron_population']
        if not math.isfinite(population) or not -1e-7 <= population <= 2 * len(fragment['orbital_indices']) + 1e-7:
            raise AssertionError('Fragment population is outside the spin-traced physical range')
        if not solver['calls'] or not all(call['converged'] for call in solver['calls']):
            raise AssertionError('Every fragment solver call must converge')
        if not solver.get('energy_evaluations'):
            raise AssertionError('Missing per-fragment DMET energy evaluation evidence')
    population_sum = math.fsum(item['impurity_electron_population'] for item in fragments)
    population_residual = abs(population_sum - result['electron_count_per_cell'])
    energy_sum = math.fsum(item['energy_contribution'] for item in fragments)
    decomposition = result['energy_decomposition']
    reconstructed = decomposition['constant_energy'] + energy_sum
    residual = abs(reconstructed - result['energy'])
    if not math.isfinite(reconstructed) or residual >= 1e-8 or population_residual >= 1e-8:
        raise AssertionError('Fragment populations or energies do not reconstruct the cell result')
    if abs(population_sum - 4) >= 1e-5:
        raise AssertionError('The H4 fragment population sum does not preserve four electrons')
    if result['correlation_potential_fit'] != 'fragment_embedding' or result['bath_policy'] != 'native_valence_svd':
        raise AssertionError('Multi-fragment native fitting or bath policy changed')
    return {'reviewed_partition_sha256': audit['sha256'], 'fragment_count': len(fragments),
            'population_sum': population_sum, 'population_residual': population_residual,
            'fragment_energy_sum': energy_sum, 'constant_energy': decomposition['constant_energy'],
            'reconstructed_energy': reconstructed, 'energy_residual': residual, 'passed': True}


def independent_gamma_h4_reference(solver: str) -> dict:
    """Direct PySCF FCI/CCSD in the complete four-orbital Gamma space."""
    import numpy as np
    from pyscf import cc, fci, gto as molecular_gto, scf as molecular_scf
    from pyscf.pbc import gto, scf
    cell = gto.Cell()
    cell.a = np.diag([8., 8., 5.])
    cell.atom = 'H 0 0 0; H 0 0 0.8; H 0 0 2.5; H 0 0 3.3'
    cell.basis, cell.pseudo, cell.precision = 'gth-szv', 'gth-pbe', 1e-10
    cell.verbose = 0
    cell.build()
    mean_field = scf.KRHF(cell, cell.make_kpts([1, 1, 1]), exxdiv=None).density_fit()
    mean_field.conv_tol = 1e-12
    mean_field.kernel()
    if not mean_field.converged:
        raise AssertionError('Independent Gamma reference HF did not converge')
    orbitals = np.asarray(mean_field.mo_coeff[0])
    h1 = (orbitals.conj().T @ mean_field.get_hcore()[0] @ orbitals).real
    eri = mean_field.with_df.ao2mo(orbitals, compact=True).real
    if solver == 'fci':
        engine = fci.direct_spin1.FCI()
        engine.conv_tol = 1e-12
        energy, _ = engine.kernel(h1, eri, cell.nao_nr(), cell.nelectron, ecore=cell.energy_nuc())
    else:
        molecule = molecular_gto.M(verbose=0)
        molecule.nelectron = cell.nelectron
        mf = molecular_scf.RHF(molecule)
        mf.get_hcore = lambda *args: h1
        mf.get_ovlp = lambda *args: np.eye(cell.nao_nr())
        mf.energy_nuc = lambda *args: cell.energy_nuc()
        mf._eri = eri
        mf.conv_tol = 1e-12
        mf.kernel(dm0=np.diag(mean_field.mo_occ[0]))
        if not mf.converged:
            raise AssertionError('Independent integral-space HF did not converge')
        engine = cc.CCSD(mf)
        engine.conv_tol = 1e-10
        engine.max_cycle = 200
        engine.kernel()
        energy = engine.e_tot
    if not engine.converged:
        raise AssertionError('Independent Gamma correlated reference did not converge')
    return {'method': solver, 'energy': float(energy), 'energy_unit': 'hartree',
            'scope': 'complete Gamma cell, direct PySCF integrals and solver', 'converged': True}


def verify_rank_rejection(executed: dict) -> dict:
    """A negative numerical case passes only when the known bath defect is rejected."""
    from pyscf_agent.result_quality import evaluate_quality_checks
    structured = executed.get('structured_results') or {}
    failure = structured.get('periodic_dmet') or {}
    message = str(failure.get('message', ''))
    expected_error = ('embedding dimension exceeds' in message or 'rank deficient' in message)
    quality = evaluate_quality_checks(structured.get('quality_checks'))
    rejected = bool(executed.get('execution_status') == 'failed'
                    and failure.get('failure_stage') == 'native_dmet' and expected_error
                    and failure.get('converged') is False and failure.get('energy_available') is False
                    and failure.get('energy') is None and structured.get('energy') is None
                    and structured.get('final_energy') is None and not quality['publication_eligible'])
    if not rejected:
        raise AssertionError('Rank-invalid fixture was not rejected without a final energy: ' + str(failure))
    return {'passed': True, 'expected_rejection': True, 'scientific_success': False,
            'failure': failure, 'result_quality': quality, 'final_energy_available': False}


def workflow_benchmark(case: dict, output: Path, namespace: str) -> dict:
    if namespace != 'libdmet2':
        raise ValueError('Provider workflow benchmarks require --namespace libdmet2')
    _application_imports()
    from pyscf_agent.backend.state import default_state
    from pyscf_agent.backend.workflow import run_workflow_sequential

    if case.get('compare_reversed'):
        ordered_case = {key: value for key, value in case.items() if key != 'compare_reversed'}
        ordered = workflow_benchmark(ordered_case, output.with_name(output.stem + '-ordered.json'), namespace)
        reversed_case = {**ordered_case, 'reverse_fragments': True}
        reversed_result = workflow_benchmark(reversed_case, output.with_name(output.stem + '-reversed.json'), namespace)
        difference = abs(ordered['energy'] - reversed_result['energy'])
        return {'ordered': ordered, 'reversed': reversed_result, 'energy': reversed_result['energy'],
                'fragment_order_energy_error': difference,
                'passed': bool(ordered['passed'] and reversed_result['passed'] and difference < 1e-9)}
    example_name = 'libdmet2_periodic_h4_fragments.json' if case.get('multifragment') else 'libdmet2_periodic_h2.json'
    example = Path(__file__).resolve().parents[1] / 'examples' / example_name
    request = json.loads(example.read_text())
    request['solver']['options']['impurity_solver'] = case['solver']
    if case.get('multifragment'):
        request['periodic']['kmesh'] = case['kmesh']
        if case.get('basis') == 'gth-dzv':
            request['periodic']['basis'] = 'gth-dzv'
            request['embedding']['fragments'][0]['orbital_indices'] = [0, 1, 2, 3]
            request['embedding']['fragments'][1]['orbital_indices'] = [4, 5, 6, 7]
        if case.get('unequal_partition'):
            atom_orbitals = 2 if case.get('basis') == 'gth-dzv' else 1
            request['embedding']['fragments'][0].update(
                label='First hydrogen', orbital_indices=list(range(atom_orbitals)))
            request['embedding']['fragments'][1].update(
                label='Other three hydrogens', orbital_indices=list(range(atom_orbitals, atom_orbitals * 4)))
        if case.get('reverse_fragments'):
            request['embedding']['fragments'].reverse()
    requested_fragments = request['embedding'].get('fragments', [])
    # Retain all application artifacts next to the report so audit/checksum
    # references remain usable after the disposable subprocess cwd is removed.
    artifact_root = output.parent / (output.stem + '-artifacts')
    prepared = run_workflow_sequential(default_state(
        json.dumps(request), channel='benchmark', work_dir=str(artifact_root), run_id='prepare'))['task_report']
    write_json(output.with_suffix('.prepare.json'), prepared)
    approval = prepared.get('approval') or {}
    patch = approval.get('task_spec_patch')
    preparation = (prepared.get('structured_results') or {}).get('embedding_preparation') or {}
    if (not patch or approval.get('status') != 'requires_user_review'
            or preparation.get('status') != 'review_required'):
        raise AssertionError('Preparation did not return a reviewable correlated-subspace patch: '
                             + str(prepared.get('errors') or prepared.get('execution_status')))
    if (prepared['structured_results'].get('periodic_dmet') or {}).get('energy') is not None:
        raise AssertionError('Preparation unexpectedly executed DMET before review')
    if case.get('multifragment'):
        reviewed = preparation['audit']['fragment_partition']['fragments']
        reviewed = [{key: item[key] for key in ('fragment_id', 'label', 'orbital_indices')} for item in reviewed]
        if reviewed != requested_fragments or patch['embedding']['fragments'] != requested_fragments:
            raise AssertionError('Preparation did not preserve the requested fragment partition for approval')
    request.update(patch)
    request['embedding']['approved'] = True
    # Approval is scoped to this fixed internal benchmark, never a user request.
    executed = run_workflow_sequential(default_state(
        json.dumps(request), channel='benchmark', work_dir=str(artifact_root), run_id='execute'))['task_report']
    write_json(output.with_suffix('.execute.json'), executed)
    result = (executed.get('structured_results') or {}).get('periodic_dmet') or {}
    from pyscf_agent.result_quality import evaluate_quality_checks
    quality = evaluate_quality_checks(result.get('quality_checks'))
    evidence = {'preparation_execution_status': prepared.get('execution_status'),
            'preparation_approval': approval,
            'execution_status': executed.get('execution_status'),
            'energy': result.get('energy'), 'provider_result': result,
            'result_quality': quality,
            'artifact_root': str(artifact_root), 'errors': executed.get('errors'),
            'passed': bool(executed.get('execution_status') == 'succeeded' and result.get('converged')
                           and quality['publication_eligible'])}
    if case.get('expected_rank_rejection'):
        evidence.update(verify_rank_rejection(executed))
        return evidence
    if case.get('multifragment') and evidence['passed']:
        evidence['fragment_verification'] = verify_multifragment_evidence(requested_fragments, preparation, result)
        error = abs(result['energy'] - case['native_reference_energy'])
        evidence['adapter_native_parity'] = {
            'native_reference_energy': case['native_reference_energy'], 'absolute_energy_error': error,
            'tolerance': case['native_parity_tolerance'],
            'reference_scope': 'same fixture through native RDMET with explicit fragment vcor blocks',
            'evidence_directory': 'reports/verification/libdmet2-2026-10-22/multifragment-exploration',
            'passed': error < case['native_parity_tolerance']}
        evidence['passed'] = bool(evidence['passed'] and evidence['adapter_native_parity']['passed'])
        if case.get('independent_gamma'):
            reference = independent_gamma_h4_reference(case['solver'])
            reference['absolute_energy_error'] = abs(result['energy'] - reference['energy'])
            reference['passed'] = reference['absolute_energy_error'] < 1e-6
            evidence['independent_gamma_reference'] = reference
            evidence['passed'] = bool(evidence['passed'] and reference['passed'])
    return evidence


def namespace_isolation(modules: dict, roots: dict[str, Path]) -> dict:
    """Audit real module origins and reject cross-namespace object aliases."""
    origins = {}
    loaded = {}
    for namespace, root in roots.items():
        entries = {}
        for name, module in modules.items():
            if name != namespace and not name.startswith(namespace + '.'):
                continue
            if module is None:
                continue
            entries[name[len(namespace):]] = module
            location = getattr(module, '__file__', None)
            if location and not Path(location).resolve().is_relative_to(root.resolve()):
                raise AssertionError(f'{name} comes from {location}, outside {root}')
        loaded[namespace] = entries
        origins[namespace] = {
            'root': str(root.resolve()), 'module_count': len(entries),
            'logger_path': getattr(entries.get('.utils.logger'), '__file__', None),
        }
    old_objects = {id(module): suffix for suffix, module in loaded['libdmet'].items()}
    for suffix, module in loaded['libdmet2'].items():
        if id(module) in old_objects:
            raise AssertionError(f'libdmet{old_objects[id(module)]} and libdmet2{suffix} share a module object')
    if roots['libdmet'].resolve() == roots['libdmet2'].resolve():
        raise AssertionError('Legacy and namespaced libraries share a package root')
    return {'packages': origins, 'cross_namespace_aliases': [],
            'sys_verbose_type': type(getattr(sys, 'verbose', None)).__name__,
            'sys_verbose_repr': repr(getattr(sys, 'verbose', None))}


def legacy_hubbard_benchmark(scratch: Path, log_destination: Path) -> dict:
    """The existing interacting-bath 18-site regression, without test imports."""
    from pyscf_agent.backend.model_hamiltonian.solver import run_model_hamiltonian_solver
    from pyscf_agent.result_quality import evaluate_quality_checks

    site_count = 18
    spec = {
        'schema': 'pyscf-agent.model-hamiltonian.v1', 'model': 'hubbard',
        'representation': 'finite_cluster', 'dimension': 1, 'preset': 'ring',
        'boundary': 'periodic', 'energy_unit': 'a.u.', 'nelec': [9, 9],
        'sites': [{'id': index, 'x': float(index), 'y': 0., 'epsilon': 0., 'U': 4.}
                  for index in range(site_count)],
        'bonds': [{'id': index, 'source': index, 'target': (index + 1) % site_count,
                   't': -1., 'V': 0., 'effective_t': -1., 'effective_V': 0.,
                   'periodic': index == site_count - 1} for index in range(site_count)],
    }
    try:
        result = run_model_hamiltonian_solver(
            spec, solver_name='dmet', outputs=['energy'],
            solver_options={'impurity_shape': [2], 'reference': 'restricted',
                            'impurity_solver': 'fci', 'interacting_bath': True,
                            'max_iterations': 50, 'solver_tolerance': 1e-11,
                            'solver_max_memory_mb': 4000}, scratch_directory=str(scratch))
    finally:
        log = scratch / 'log-libdmet-output.log'
        if log.exists():
            shutil.copy2(log, log_destination)
    return {'energy': float(result['energy']), 'energy_per_site': float(result['energy_per_site']),
            'converged': bool(result['converged']),
            'result_quality': evaluate_quality_checks(result['quality_checks']),
            'provider_log': str(log_destination),
            'iteration_count': result['dmet_result']['iteration_history']['iteration_count']}


def coexistence_benchmark(case: dict, output: Path, *, namespace: str, source: Path) -> dict:
    """Exercise both numerical providers in one process, in both import orders."""
    if namespace != 'libdmet2':
        raise ValueError('Coexistence cases require --namespace libdmet2')
    _application_imports()
    from pyscf_agent.providers.libdmet.availability import libdmet_availability
    from pyscf_agent.providers.libdmet2.availability import libdmet2_availability

    for availability in (libdmet_availability(), libdmet2_availability()):
        if not availability['available']:
            raise RuntimeError('Both libraries are required for coexistence: ' + str(availability))
    order = ['libdmet', 'libdmet2'] if case['first'] == 'legacy' else ['libdmet2', 'libdmet']
    evidence = {'import_order': order, 'stages': [], 'passed': False}
    evidence_path = output.with_suffix('.coexistence.json')
    roots = {}
    for package in order:
        library = importlib.import_module(package)
        roots[package] = Path(library.__file__).resolve().parent
        importlib.import_module(f'{package}.utils.logger')
        driver = 'Hubbard' if package == 'libdmet' else 'rdmet'
        importlib.import_module(f'{package}.dmet.{driver}')
    if roots['libdmet2'] != (source / 'libdmet2').resolve():
        raise AssertionError('libdmet2 was not imported from --source-root')
    library = sys.modules['libdmet2']
    evidence['library'] = {'namespace': 'libdmet2', 'version': library.__version__,
                           'file': library.__file__}

    def snapshot(stage):
        state = namespace_isolation(dict(sys.modules), roots)
        state['stage'] = stage
        state['availability'] = [libdmet_availability(), libdmet2_availability()]
        if not all(item['available'] for item in state['availability']):
            raise AssertionError(f'Provider availability changed at {stage}')
        evidence['stages'].append(state)
        write_json(evidence_path, evidence)

    snapshot('imports_complete')
    evidence['legacy_before'] = legacy_hubbard_benchmark(
        Path.cwd() / 'legacy-before', output.with_suffix('.legacy-before.log'))
    snapshot('legacy_before_complete')
    evidence['new_provider'] = adapter_benchmark(
        CASES['adapter_gamma_h2_fci'], output.with_suffix('.new-provider.json'), 'libdmet2')
    snapshot('new_provider_complete')
    evidence['legacy_after'] = legacy_hubbard_benchmark(
        Path.cwd() / 'legacy-after', output.with_suffix('.legacy-after.log'))
    snapshot('legacy_after_complete')
    legacy_ok = True
    for key in ('legacy_before', 'legacy_after'):
        result = evidence[key]
        result['absolute_reference_error_per_site'] = abs(
            result['energy_per_site'] - case['legacy_reference_energy_per_site'])
        legacy_ok = bool(legacy_ok and result['converged']
                         and result['result_quality']['publication_eligible']
                         and result['absolute_reference_error_per_site'] < case['legacy_reference_tolerance'])
    difference = abs(evidence['legacy_before']['energy'] - evidence['legacy_after']['energy'])
    evidence['legacy_repeat_energy_error'] = difference
    evidence['passed'] = bool(legacy_ok and evidence['new_provider']['passed']
                              and difference < case['repeat_energy_tolerance'])
    write_json(evidence_path, evidence)
    return evidence


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def source_identity(source: Path, namespace: str = 'libdmet') -> dict:
    """Identify the actual Python source, including archives without Git data."""
    if namespace not in NAMESPACES:
        raise ValueError(f'Unknown native namespace: {namespace}')
    digest = hashlib.sha256()
    paths = sorted((source / namespace).rglob('*.py'))
    for path in paths:
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return {'path': str(source), 'namespace': namespace,
            'python_source_sha256': digest.hexdigest(),
            'python_file_count': len(paths)}


def select_namespace(source: Path, cases: list[str] | tuple[str, ...],
                     requested: str | None = None) -> str:
    """Preserve original upstream runs; provider runs require the renamed package."""
    if requested is not None and requested not in NAMESPACES:
        raise ValueError(f'Unknown native namespace: {requested}')
    needs_provider = any(CASES[name].get('kind') in ('adapter', 'workflow', 'coexistence') for name in cases)
    if needs_provider:
        if requested == 'libdmet':
            raise ValueError('Adapter/workflow/coexistence cases require --namespace libdmet2; '
                             'libdmet is supported only for original upstream benchmarks')
        return 'libdmet2'
    if requested:
        return requested
    if (source / 'libdmet2').is_dir() and not (source / 'libdmet').is_dir():
        return 'libdmet2'
    return 'libdmet'


def worker_environment(source: Path, scratch: Path) -> dict[str, str]:
    environment = dict(os.environ)
    # Deliberately exclude any ambient libdmet_preview or user PYTHONPATH.
    environment.update(PYTHONPATH=str(source), PYTHONNOUSERSITE='1',
                       PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       MPLCONFIGDIR=str(scratch / 'matplotlib'))
    return environment


def environment_identity() -> dict:
    versions = {}
    for name in ('pyscf', 'numpy', 'scipy', 'h5py', 'mpi4py'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': sys.version, 'executable': sys.executable,
            'platform': platform.platform(), 'packages': versions,
            'thread_limits': {name: os.environ.get(name) for name in
                              ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}


def run_worker(case_name: str, output: Path, *, namespace: str, source: Path) -> int:
    case = dict(CASES[case_name])
    if case.get('module'):
        case['module'] = f'{namespace}.{case["module"]}'
    result = {'case': case_name, 'namespace': namespace, 'environment': environment_identity(),
              'reference': case, 'status': 'running'}
    start = time.monotonic()
    try:
        if case.get('kind') == 'coexistence':
            result.update(coexistence_benchmark(case, output, namespace=namespace, source=source))
            result['status'] = 'passed' if result['passed'] else 'failed'
            return 0 if result['passed'] else 1
        library = importlib.import_module(namespace)
        result['library'] = {'namespace': namespace, 'version': library.__version__,
                             'file': library.__file__}
        expected = (source / namespace / '__init__.py').resolve()
        if Path(library.__file__).resolve() != expected:
            raise RuntimeError(f'{namespace} imported from {library.__file__}, '
                               f'but --source-root selects {expected}')
        rdmet = importlib.import_module(f'{namespace}.dmet.rdmet')
        if case.get('kind') in ('adapter', 'workflow'):
            runner = adapter_benchmark if case['kind'] == 'adapter' else workflow_benchmark
            result.update(runner(case, output, namespace))
            result['status'] = 'passed' if result['passed'] else 'failed'
            return 0 if result['passed'] else 1
        original_kernel = rdmet.RDMET.kernel

        def observed_kernel(dmet, *args, **kwargs):
            # Observation only: the upstream kernel and numerical inputs are unchanged.
            answer = original_kernel(dmet, *args, **kwargs)
            result['energy'] = float(dmet.e_tot)
            result['iterations'] = [list(map(float, row)) for row in dmet.iter_history]
            last = dmet.iter_history[-1]
            result['dmet_convergence'] = {
                'energy_tolerance': float(dmet.tol_energy),
                'density_tolerance': float(dmet.tol_rdm1),
                'energy_change': float(last[2]),
                'density_change': float(last[4]),
                'passed': bool(abs(last[2]) < dmet.tol_energy and last[4] < dmet.tol_rdm1),
            }
            result['impurity_solver_converged'] = [
                bool(solver.cisolver.converged) for solver in dmet.solvers]
            return answer

        rdmet.RDMET.kernel = observed_kernel
        try:
            getattr(importlib.import_module(case['module']), case['function'])()
        finally:
            rdmet.RDMET.kernel = original_kernel
        result['absolute_energy_error'] = abs(result['energy'] - case['reference_energy'])
        result['passed'] = (result['absolute_energy_error'] < case['tolerance']
                            and result['dmet_convergence']['passed']
                            and all(result['impurity_solver_converged']))
        result['status'] = 'passed' if result['passed'] else 'failed'
    except Exception as error:
        result.update(status='failed', passed=False, error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        result['elapsed_seconds'] = time.monotonic() - start
        write_json(output, result)
    return 0 if result.get('passed') else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'libdmet2-main',
                        help='Directory containing the selected libdmet/ or libdmet2/ package.')
    parser.add_argument('--namespace', choices=NAMESPACES,
                        help='Native package name. Upstream cases default to libdmet '
                             '(or libdmet2 when that is the only source package); '
                             'adapter/workflow/coexistence cases require libdmet2.')
    parser.add_argument('--python', type=Path, default=Path(sys.executable),
                        help='Optional dedicated libDMET2 Python interpreter.')
    parser.add_argument('--output', type=Path, required=True,
                        help='New report directory; existing summary files are never replaced.')
    parser.add_argument('--case', choices=tuple(CASES), action='append', dest='cases')
    parser.add_argument('--timeout', type=float, default=600,
                        help='Maximum seconds per subprocess (default: 600).')
    parser.add_argument('--keep-work-dir', action='store_true')
    parser.add_argument('--worker', choices=tuple(CASES), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    source = args.source_root.resolve()
    cases = [args.worker] if args.worker else (args.cases or DEFAULT_CASES)
    try:
        namespace = select_namespace(source, cases, args.namespace)
    except ValueError as error:
        parser.error(str(error))
    if args.worker:
        return run_worker(args.worker, args.output.resolve(), namespace=namespace, source=source)
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    if args.cases and len(args.cases) != len(set(args.cases)):
        parser.error('--case values must be unique')
    if not (source / namespace / 'dmet' / 'rdmet.py').is_file():
        parser.error(f'--source-root must contain {namespace}/dmet/rdmet.py; '
                     'use the matching upstream or repackaged source/install directory')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        parser.error('output already has summary.json; select a new directory')
    report = {'started_at': datetime.now(timezone.utc).isoformat(),
              'source': source_identity(source, namespace), 'namespace': namespace,
              'cases': [], 'status': 'running',
              'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'timeout_seconds_per_case': args.timeout}
    write_json(output / 'summary.json', report)
    for case_name in cases:
        scratch = Path(tempfile.mkdtemp(prefix=f'libdmet2-{case_name}-'))
        evidence = output / f'{case_name}.json'
        log_path = output / f'{case_name}.log'
        command = [str(args.python.absolute()), '-B', str(Path(__file__).resolve()),
                   '--worker', case_name, '--namespace', namespace,
                   '--source-root', str(source), '--output', str(evidence)]
        print(f'Running {case_name}; log: {log_path}', flush=True)
        start = time.monotonic()
        try:
            launch_error = None
            with log_path.open('w') as log:
                try:
                    completed = subprocess.run(command, cwd=scratch,
                                               env=worker_environment(source, scratch),
                                               stdout=log, stderr=subprocess.STDOUT,
                                               timeout=args.timeout, check=False)
                    exit_code = completed.returncode
                    timed_out = False
                except subprocess.TimeoutExpired:
                    exit_code = None
                    timed_out = True
                except OSError as error:
                    exit_code = None
                    timed_out = False
                    launch_error = f'{type(error).__name__}: {error}'
            data = json.loads(evidence.read_text()) if evidence.exists() else {}
            data.update(case=case_name, namespace=namespace,
                        exit_code=exit_code, timed_out=timed_out,
                        wall_seconds=time.monotonic() - start, log=str(log_path),
                        work_dir=str(scratch), work_dir_retained=args.keep_work_dir)
            if launch_error:
                data['error'] = launch_error
            data['passed'] = bool(data.get('passed') and exit_code == 0 and not timed_out)
            data['status'] = 'passed' if data['passed'] else ('timed_out' if timed_out else 'failed')
            write_json(evidence, data)
            report['cases'].append(data)
            write_json(output / 'summary.json', report)
            print(f'{case_name}: {data["status"]} ({data["wall_seconds"]:.1f}s)', flush=True)
        finally:
            if not args.keep_work_dir:
                shutil.rmtree(scratch)
    report['passed'] = all(case['passed'] for case in report['cases'])
    report['status'] = 'passed' if report['passed'] else 'failed'
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'summary.json', report)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
