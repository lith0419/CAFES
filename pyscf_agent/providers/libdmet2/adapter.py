"""Restricted periodic libDMET2 execution with explicit scientific evidence."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import traceback

from .. import close_temporary_scf_checkpoint
from .availability import libdmet2_availability
from .evidence import real_scalar, audit_restricted_density
from .runtime import LibDMET2ExecutionError, NATIVE_EXECUTION_LOCK, native_context, checkpoint_files
from .contracts import validate_periodic_dmet_request
from .fragments import fragment_partition_sha256, normalize_periodic_fragments


RESULT_SCHEMA = 'pyscf-agent.periodic-dmet-result.v1'


def _native_modules():
    from libdmet2.dmet import rdmet
    from libdmet2.system import lattice
    from libdmet2.solver import fci_solver, cc_solver
    from libdmet2.mean_field import vcor
    return rdmet, lattice, fci_solver, cc_solver, vcor


class _AuditedImpuritySolver:
    """Audit every chemical-potential solver call, including preliminary HF."""

    def __init__(self, native, solver_name, *, fragment=None):
        self.native = native
        self.solver_name = solver_name
        self.fragment = copy.deepcopy(fragment or {})
        self.calls = []
        self.energy_evaluations = []
        self._scf_records = []
        original = native.scfsolver.RHF

        def guarded_rhf(*args, **kwargs):
            energy, density = original(*args, **kwargs)
            mf = native.scfsolver._scf
            record = {'converged': bool(getattr(mf, 'converged', False)),
                      'energy': real_scalar(energy, 'impurity SCF energy')}
            self._scf_records.append(record)
            if not record['converged']:
                raise RuntimeError('libDMET2 preliminary impurity SCF did not converge')
            import numpy as np
            if not np.all(np.isfinite(density)):
                raise RuntimeError('libDMET2 preliminary impurity SCF returned nonfinite density')
            return energy, density

        native.scfsolver.RHF = guarded_rhf

    def __getattr__(self, name):
        return getattr(self.native, name)

    def run(self, ham, *, nelec, spin=0, **kwargs):
        record = {'call': len(self.calls) + 1, 'fragment_id': self.fragment.get('fragment_id'),
                  'converged': False, 'scf_converged': False}
        self.calls.append(record)
        start = len(self._scf_records)
        try:
            import numpy as np
            count = real_scalar(nelec, 'embedding electron count')
            spin_value = real_scalar(spin, 'embedding spin')
            norb = int(ham.norb)
            if spin_value != 0:
                raise ValueError('Restricted periodic DMET requires spin-zero impurities')
            if count != int(count) or count < 0 or int(count) % 2 or count > 2 * norb:
                raise ValueError('Restricted embedding electron count must be even and within [0, 2*norb]')
            record.update(nelec=int(count), spin=0, embedding_orbital_count=norb)
            projected = np.asarray(kwargs.get('dm0'))
            if projected.shape != (norb, norb) or not np.all(np.isfinite(projected)):
                raise ValueError('Projected mean-field embedding density must be finite with shape [norb, norb]')
            projected_count = real_scalar(np.trace(projected), 'projected embedding electron count')
            record['projected_electron_count'] = projected_count
            record['electron_count_rounding_difference'] = count - projected_count
            density, energy = self.native.run(ham, nelec=nelec, spin=spin, **kwargs)
            scf_records = self._scf_records[start:]
            record['scf_converged'] = bool(scf_records) and all(item['converged'] for item in scf_records)
            record['preliminary_scf'] = copy.deepcopy(scf_records)
            record['energy'] = real_scalar(energy, 'impurity energy')
            record.update(audit_restricted_density(density, nelec=nelec, name='impurity density'))
            ci = self.native.cisolver
            record['solver_converged'] = bool(np.all(getattr(ci, 'converged', False)))
            if self.solver_name == 'ccsd':
                record['lambda_converged'] = bool(getattr(ci, 'converged_lambda', False))
            record['converged'] = (record['scf_converged'] and record['solver_converged']
                                   and record.get('lambda_converged', True))
            if not record['converged']:
                raise RuntimeError('libDMET2 impurity {0} did not converge'.format(self.solver_name))
            return density, energy
        except Exception as exc:
            record['error'] = str(exc)
            record['preliminary_scf'] = copy.deepcopy(self._scf_records[start:])
            raise
        finally:
            close_temporary_scf_checkpoint(getattr(self.native.scfsolver, '_scf', None))

    def run_dmet_ham(self, *args, **kwargs):
        record = {'evaluation': len(self.energy_evaluations) + 1,
                  'fragment_id': self.fragment.get('fragment_id'),
                  'solver_call': len(self.calls), 'valid': False}
        self.energy_evaluations.append(record)
        try:
            if not self.calls or not self.calls[-1]['converged']:
                raise RuntimeError('Fragment energy requires a converged impurity solver state')
            energy = real_scalar(self.native.run_dmet_ham(*args, **kwargs), 'DMET fragment energy')
            record.update(energy=energy, energy_unit='hartree', valid=True)
            return energy
        except Exception as exc:
            record['error'] = str(exc)
            raise


def _embedding_basis_audit(basis, *, fragment, nkpts, nlo):
    """Check the native basis before any rank reduction inside impurity SCF."""
    import numpy as np
    coeff = np.asarray(basis)
    indices = fragment['orbital_indices']
    nimp = len(indices)
    if (coeff.ndim != 4 or coeff.shape[:3] != (1, nkpts, nlo)
            or not np.all(np.isfinite(coeff))):
        raise ValueError('Fragment {0} has an invalid restricted embedding basis'.format(fragment['fragment_id']))
    neo = coeff.shape[-1]
    if not nimp <= neo <= nkpts * nlo:
        raise ValueError('Fragment embedding dimension exceeds its environment or omits impurity orbitals')
    flat = coeff[0].reshape(nkpts * nlo, neo)
    overlap = flat.conj().T @ flat
    eigenvalues = np.linalg.eigvalsh(overlap)
    smallest = real_scalar(eigenvalues[0], 'embedding overlap eigenvalue')
    residual = float(np.max(np.abs(overlap - np.eye(neo))))
    if smallest < 1e-8 or residual > 1e-7:
        raise ValueError('Fragment {0} embedding basis is rank deficient or not orthonormal; '
                         'automatic bath removal is unsupported'.format(fragment['fragment_id']))
    impurity = np.zeros((nkpts * nlo, nimp))
    impurity[indices, np.arange(nimp)] = 1.0
    if not np.allclose(flat[:, :nimp], impurity, rtol=0, atol=1e-7):
        raise ValueError('Native embedding basis does not preserve canonical impurity columns')
    return {'impurity_orbital_count': nimp, 'embedding_orbital_count': neo,
            'bath_orbital_count': neo - nimp, 'rank': neo,
            'smallest_overlap_eigenvalue': smallest, 'orthonormality_residual': residual}


def _copy_reference(mean_field, attempt):
    from pyscf.pbc import df
    from pyscf.pbc.scf.khf import KRHF
    from pyscf.pbc.dft.rks import KohnShamDFT

    # Current Gamma RHF exposes kpts too. The public conversion handles both
    # Gamma and k-point references without relying on that ambiguous attribute.
    kmf = mean_field.to_kscf().copy()
    if not isinstance(kmf, KRHF) or isinstance(kmf, KohnShamDFT):
        raise ValueError('Periodic DMET requires a native restricted HF reference')
    if not isinstance(mean_field.with_df, df.GDF) or isinstance(mean_field.with_df, df.MDF):
        raise ValueError('Periodic DMET requires a native GDF reference')
    if getattr(mean_field, 'sigma', None):
        raise ValueError('Periodic DMET requires an unsmeared reference HF')
    kmf.cell = mean_field.cell.copy()
    # copy.copy invokes PySCF's pickle hook, which deliberately drops _cderi
    # and _cderi_to_save. The public copy() preserves the live DF tensors.
    kmf.with_df = mean_field.with_df.copy()
    kmf.with_df.cell = kmf.cell
    kmf.with_df._cderi_to_save = str(attempt / 'reference-gdf.h5')
    # Native libDMET2 interprets any _eri as *localized model* integrals. Gamma
    # PySCF can cache AO ERIs here, which must instead follow the ab initio GDF
    # transformation. Clear only the execution copy, retaining the reference.
    kmf._eri = None
    return kmf


def _validated_orbitals(coefficients, fragments, partition, mean_field, mesh):
    import numpy as np
    coeff = np.asarray(coefficients)
    nao = int(mean_field.cell.nao_nr())
    if coeff.shape != (math.prod(mesh), nao, nao) or not np.all(np.isfinite(coeff)):
        raise ValueError('Periodic DMET requires complete finite C_ao_lo[nk, nao, nao]')
    if set(partition) != {'core', 'valence', 'virtual'} or partition['core']:
        raise ValueError('Periodic DMET requires an explicit orbital partition without frozen cores')
    val = list(partition['valence'])
    virt = list(partition['virtual'])
    indices = val + virt
    if any(isinstance(i, bool) or not isinstance(i, int) for i in indices) or sorted(indices) != list(range(nao)):
        raise ValueError('Valence and virtual orbitals must partition the full localized space')
    if not val:
        raise ValueError('Periodic DMET requires at least one valence orbital')
    normalize_periodic_fragments(fragments, norb=nao, orbital_partition=partition)
    overlap = np.asarray(mean_field.get_ovlp())
    if overlap.ndim == 2:
        overlap = overlap[None]
    orth = np.einsum('kpi,kpq,kqj->kij', coeff.conj(), overlap, coeff)
    if not np.allclose(orth, np.eye(nao), rtol=0, atol=1e-7):
        raise ValueError('Approved local orbitals are not orthonormal in the reference AO metric')
    return coeff, val, virt


def _iteration_records(native, *, fragments=None):
    multiple = bool(fragments and len(fragments) > 1)
    records = []
    for cycle, energy, delta, fit, density, vcor in native.iter_history:
        records.append({'iteration': int(cycle), 'energy': real_scalar(energy, 'iteration energy'),
                        'energy_change': real_scalar(delta, 'energy change'),
                        'density_fit_error': real_scalar(fit, 'density fit error'),
                        'density_fit_error_scope': 'last_fragment' if multiple else 'unit_cell',
                        'density_fit_error_fragment_id': fragments[-1]['fragment_id'] if multiple else None,
                        'mean_field_rdm1_change_max_abs': real_scalar(density, 'density change'),
                        'correlation_potential_change_max_abs': real_scalar(vcor, 'potential change')})
    return records


def _fragment_results(native, fragments, solvers, *, valence, virtual, nkpts, nlo):
    import numpy as np
    count = len(fragments)
    if any(len(values) != count for values in
           (solvers, native.C_lo_eos, native.rdm1_embs, native.nelec_embs)):
        raise ValueError('Native fragment results do not match the approved fragment partition')
    results = []
    for index, (fragment, solver) in enumerate(zip(fragments, solvers)):
        basis = _embedding_basis_audit(native.C_lo_eos[index], fragment=fragment, nkpts=nkpts, nlo=nlo)
        density = np.asarray(native.rdm1_embs[index])
        neo = basis['embedding_orbital_count']
        if density.shape != (neo, neo):
            raise ValueError('Fragment density and embedding basis dimensions differ')
        density_audit = audit_restricted_density(density, nelec=native.nelec_embs[index], name='final fragment density')
        if (not solver.energy_evaluations or not solver.energy_evaluations[-1]['valid']
                or solver.energy_evaluations[-1]['solver_call'] != len(solver.calls)):
            raise ValueError('Final fragment energy does not correspond to its last impurity solver state')
        nimp = len(fragment['orbital_indices'])
        population = real_scalar(np.trace(density[:nimp, :nimp]), 'fragment electron population')
        results.append({**copy.deepcopy(fragment),
                        'valence_orbital_indices': [i for i in fragment['orbital_indices'] if i in valence],
                        'virtual_orbital_indices': [i for i in fragment['orbital_indices'] if i in virtual],
                        'impurity_orbital_count': nimp, 'embedding_orbital_count': neo,
                        'bath_orbital_count': basis['bath_orbital_count'],
                        'embedding_electron_count': density_audit['electron_count'],
                        'impurity_electron_population': population,
                        'energy_contribution': solver.energy_evaluations[-1]['energy'],
                        'energy_unit': 'hartree', 'basis_audit': basis})
    return results


def run_periodic_dmet(mean_field, task_spec, *, scratch_directory, coefficients,
                      fragments, orbital_partition):
    """Run the native RDMET loop and return JSON result, arrays, log, native files."""
    import numpy as np
    scratch = Path(scratch_directory).expanduser().resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='libdmet2-', dir=scratch))
    log_path = attempt / 'log-libdmet2-output.log'
    provider_log = {'provider': 'libdmet2', 'kind': 'periodic_dmet_output_log', 'path': str(log_path)}
    stage = 'validation'
    with NATIVE_EXECUTION_LOCK, log_path.open('w', encoding='utf-8') as output:
        try:
            configuration = validate_periodic_dmet_request(task_spec)
            options = configuration['options']
            availability = libdmet2_availability()
            if not availability['available']:
                raise RuntimeError(availability['reason'])
            if not bool(getattr(mean_field, 'converged', False)):
                raise RuntimeError('Periodic DMET requires a converged reference HF')
            if int(mean_field.cell.spin) != 0 or int(mean_field.cell.nelectron) % 2:
                raise ValueError('Restricted periodic DMET requires an even-electron spin-zero cell')
            if getattr(mean_field, 'exxdiv', None) is not None:
                raise ValueError('Reference HF must use exxdiv=None')
            # Preserve the reference result; convert Gamma RHF with the PySCF API.
            kmf = _copy_reference(mean_field, attempt)
            coeff, val, virt = _validated_orbitals(
                coefficients, fragments, orbital_partition, kmf, configuration['kmesh'])
            fragments = normalize_periodic_fragments(
                fragments, norb=coeff.shape[-1], orbital_partition=orbital_partition)
            with native_context(attempt, kmf, output):
                stage = 'initialization'
                rdmet, lattice, fci_solver, cc_solver, vcor_module = _native_modules()
                # Preparation uses get_iao(ao_order=True) without frozen cores,
                # so the complete LO space retains these AO label positions.
                labels = list(kmf.cell.ao_labels())
                latts, solvers, solver_argss, vcor_frags = [], [], [], []
                solver_class = fci_solver.FCI if options['impurity_solver'] == 'fci' else cc_solver.CCSolver
                for index, fragment in enumerate(fragments):
                    latt = lattice.Lattice(kmf.cell, configuration['kmesh'])
                    # Different Bloch ordering or shifted grids cannot reuse approved C.
                    if not np.allclose(latt.kpts, kmf.kpts, rtol=0, atol=1e-10):
                        raise ValueError('Native and reference k-point ordering differ')
                    selected = fragment['orbital_indices']
                    latt.build(idx_val=[i for i in selected if i in val],
                               idx_virt=[i for i in selected if i in virt], labels=labels)
                    latts.append(latt)
                    native_solver = solver_class(
                        restricted=True, ghf=False, newton_ah=False, restart=False,
                        beta=options['beta'], tol=options['solver_tolerance'],
                        max_cycle=options['solver_max_cycle'],
                        max_memory=options['solver_max_memory_mb'], verbose=kmf.verbose, stdout=output)
                    native_solver.scfsolver.chkfile = str(attempt / 'impurity-{0}-scf.h5'.format(index))
                    solvers.append(_AuditedImpuritySolver(
                        native_solver, options['impurity_solver'], fragment=fragment))
                    solver_args = [('scf_max_cycle', options['solver_max_cycle'])]
                    if options['impurity_solver'] == 'ccsd':
                        solver_args.append(('fname_cc', str(attempt / 'impurity-{0}-cc.h5'.format(index))))
                    solver_argss.append(solver_args)
                    if len(fragments) > 1:
                        vcor_frags.append(vcor_module.RVcor(nao=coeff.shape[-1], imp_idx=selected))
                # Preserve the established full-cell global fitting for one
                # fragment. Multi-fragment fitting uses independent local blocks.
                fragment_kwargs = {'vcor_frags': vcor_frags} if len(fragments) > 1 else {}
                native = rdmet.RDMET(
                    latts, kmf, solvers, coeff, chkfile=str(attempt / 'native-rdmet.h5'),
                    load_mu_history=False,
                    solver_argss=solver_argss, **fragment_kwargs)
                native.max_cycle = options['max_iterations']
                native.tol_energy = options['energy_tolerance']
                native.tol_rdm1 = options['mean_field_density_tolerance']
                native.fit_max_cycle = options['fit_max_iterations']
                native.beta = options['beta']
                native.int_bath = True
                native.restart_file = None
                # With one k point the full-cell impurity spans the complete
                # supercell. There is no environment from which to form a bath.
                # The native valence-only SVD would otherwise add null columns
                # after projecting its local virtual orbitals out.
                gamma_full_cell = len(kmf.kpts) == 1 and len(fragments) == 1
                if gamma_full_cell:
                    native.nbath = 0
                native.mu_solver_args['tol'] = min(1e-4, native.tol_rdm1 * 0.1)
                basis_records = []
                get_bath = native.get_bath

                def audited_bath(imp_id, *args, **kwargs):
                    basis = get_bath(imp_id, *args, **kwargs)
                    audit = _embedding_basis_audit(
                        basis, fragment=fragments[imp_id], nkpts=len(kmf.kpts), nlo=coeff.shape[-1])
                    basis_records.append({'fragment_id': fragments[imp_id]['fragment_id'],
                                          'iteration': int(native.cycle), **audit})
                    return basis

                native.get_bath = audited_bath
                mf_records = []
                solve_mf = native.solve_mf

                def audited_mf(*args, **kwargs):
                    result = solve_mf(*args, **kwargs)
                    rho = np.asarray(native.rdm1_mf)
                    if rho.shape == (1, len(kmf.kpts), coeff.shape[-1], coeff.shape[-1]):
                        rho = rho[0]
                    if rho.shape != (len(kmf.kpts), coeff.shape[-1], coeff.shape[-1]):
                        raise ValueError('Native restricted mean-field density has an unexpected layout')
                    record = audit_restricted_density(rho.mean(axis=0), nelec=kmf.cell.nelectron,
                                                 name='lattice mean-field density')
                    if not np.all(np.isfinite(rho)) or not np.allclose(rho, rho.conj().swapaxes(-1, -2), atol=1e-7):
                        raise ValueError('Lattice mean-field density is not finite Hermitian')
                    record['energy'] = real_scalar(native.e_mf, 'lattice mean-field energy')
                    mf_records.append(record)
                    return result

                native.solve_mf = audited_mf
                stage = 'native_dmet'
                native.kernel()
                stage = 'result_validation'
                records = _iteration_records(native, fragments=fragments)
                energy = real_scalar(native.e_tot, 'DMET energy per cell')
                global_density = np.asarray(native.rdm1_glob)
                expected_shape = (1, len(kmf.kpts), coeff.shape[-1], coeff.shape[-1])
                if global_density.shape != expected_shape or not np.all(np.isfinite(global_density)):
                    raise ValueError('Native global density has an unexpected restricted layout')
                electron_count = real_scalar(np.trace(global_density[0, 0]), 'global electron count')
                particle_error = abs(electron_count - kmf.cell.nelectron)
                fragment_results = _fragment_results(native, fragments, solvers, valence=val, virtual=virt,
                                                      nkpts=len(kmf.kpts), nlo=coeff.shape[-1])
                population_sum = math.fsum(item['impurity_electron_population'] for item in fragment_results)
                population_residual = abs(population_sum - electron_count)
                constant_energy = real_scalar(native.h0, 'DMET constant energy')
                energy_sum = math.fsum(item['energy_contribution'] for item in fragment_results)
                reconstructed_energy = constant_energy + energy_sum
                energy_residual = abs(reconstructed_energy - energy)
                decomposition_limit = 1e-8
                final = records[-1] if records else {}
                outer_converged = (bool(records) and abs(final['energy_change']) < native.tol_energy
                                   and final['mean_field_rdm1_change_max_abs'] < native.tol_rdm1)
                impurity_converged = bool(solvers) and all(
                    solver.calls and all(call['converged'] for call in solver.calls) for solver in solvers)
                particle_limit = max(1e-8, native.mu_solver_args['tol'])
                converged = bool(outer_converged and impurity_converged and mf_records
                                 and particle_error < particle_limit
                                 and population_residual < decomposition_limit
                                 and energy_residual < decomposition_limit)
                checks = [
                    {'id': 'periodic_dmet_reference_converged', 'category': 'convergence',
                     'observed': True, 'operator': 'equal', 'expected': True, 'required': True},
                    {'id': 'periodic_dmet_energy_change', 'category': 'convergence',
                     'observed': final.get('energy_change'), 'operator': 'absolute_less_than',
                     'limit': native.tol_energy, 'required': True},
                    {'id': 'periodic_dmet_mean_field_rdm1_change', 'category': 'convergence',
                     'observed': final.get('mean_field_rdm1_change_max_abs'), 'operator': 'less_than',
                     'limit': native.tol_rdm1, 'required': True},
                    {'id': 'periodic_dmet_impurity_converged', 'category': 'convergence',
                     'observed': impurity_converged, 'operator': 'equal', 'expected': True, 'required': True},
                    {'id': 'periodic_dmet_energy_finite', 'category': 'constraint',
                     'observed': energy, 'operator': 'finite', 'required': True},
                    {'id': 'periodic_dmet_electron_count', 'category': 'constraint',
                     'observed': particle_error, 'operator': 'less_than', 'limit': particle_limit, 'required': True},
                    {'id': 'periodic_dmet_fragment_population_sum', 'category': 'constraint',
                     'observed': population_residual, 'operator': 'less_than',
                     'limit': decomposition_limit, 'required': True},
                    {'id': 'periodic_dmet_energy_decomposition', 'category': 'constraint',
                     'observed': energy_residual, 'operator': 'less_than',
                     'limit': decomposition_limit, 'required': True},
                ]
                for check in checks:
                    check['source'] = 'libdmet2_native_adapter'
                result = {
                    'schema': RESULT_SCHEMA, 'provider': 'libdmet2', 'method': 'dmet',
                    'impurity_solver': options['impurity_solver'],
                    'converged': converged, 'reference_converged': True,
                    'energy': energy, 'energy_per_cell': energy, 'energy_unit': 'hartree',
                    'energy_normalization': 'per_unit_cell', 'reference': 'restricted',
                    'configuration': configuration, 'fragments': copy.deepcopy(list(fragments)),
                    'fragment_partition_sha256': fragment_partition_sha256(fragments),
                    'fragment_count': len(fragments), 'fragment_results': fragment_results,
                    'electron_count_per_cell': electron_count,
                    'fragment_population_sum': population_sum,
                    'fragment_population_sum_residual': population_residual,
                    'energy_decomposition': {'constant_energy': constant_energy,
                        'fragment_energy_sum': energy_sum, 'reconstructed_energy': reconstructed_energy,
                        'residual': energy_residual, 'energy_unit': 'hartree'},
                    'density_convention': 'restricted_spin_traced',
                    'bath_policy': ('gamma_full_cell_no_environment' if gamma_full_cell
                                    else 'native_valence_svd'),
                    'correlation_potential_fit': 'fragment_embedding' if len(fragments) > 1 else 'global_unit_cell',
                    'embedding_basis_evaluations': basis_records,
                    'iteration_history': {
                        'schema': 'pyscf-agent.periodic-dmet-iteration-history.v1',
                        'iteration_count': len(records), 'records': records,
                        'convergence_contract': {'criteria': 'energy_and_mean_field_rdm1',
                            'energy_tolerance': native.tol_energy, 'density_tolerance': native.tol_rdm1,
                            'density_fit_error_is_diagnostic_only': True,
                            'density_fit_error_scope': 'last_fragment' if len(fragments) > 1 else 'unit_cell'}},
                    'impurity_solver_details': [{**copy.deepcopy(fragment),
                        'solver': options['impurity_solver'], 'calls': copy.deepcopy(solver.calls),
                        'energy_evaluations': copy.deepcopy(solver.energy_evaluations)}
                        for fragment, solver in zip(fragments, solvers)],
                    'mean_field_evaluations': mf_records, 'quality_checks': checks,
                    'provenance': availability, 'provider_log': provider_log,
                    'restart_supported': False,
                }
                arrays = {'C_ao_lo': np.array(coeff, copy=True),
                          'global_density_matrix': np.array(global_density, copy=True),
                          'mean_field_density_matrix': np.array(native.rdm1_mf, copy=True),
                          'correlation_potential': np.array(native.vcor.get(), copy=True)}
                for index, (basis, density) in enumerate(zip(native.C_lo_eos, native.rdm1_embs)):
                    arrays['fragment_{0}_embedding_basis'.format(index)] = np.array(basis, copy=True)
                    arrays['fragment_{0}_density'.format(index)] = np.array(density, copy=True)
                files = checkpoint_files(attempt, kind='periodic_dmet_checkpoint')
                return result, arrays, provider_log, files
        except Exception as exc:
            traceback.print_exc(file=output)
            output.flush()
            raise LibDMET2ExecutionError(str(exc), provider_log=provider_log,
                                        provider_files=checkpoint_files(attempt, kind='periodic_dmet_checkpoint'), stage=stage) from exc
