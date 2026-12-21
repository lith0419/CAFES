"""Finite-graph DMET using libDMET2's native multi-impurity kernel.

The complete Builder graph is one Gamma cell. Fragment membership remains an
explicit list of graph orbitals; it is never inferred from cell boundaries.
"""

from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from pathlib import Path
import tempfile
import traceback

from .. import close_temporary_scf_checkpoint
from .availability import libdmet2_availability
from .evidence import real_scalar
from .runtime import LibDMET2ExecutionError, NATIVE_EXECUTION_LOCK, native_context, checkpoint_files
from .model_adapter import (
    _audit_basis, _audit_rdm2, _embedding_sector,
    _iteration_records, _max_spin_bath, _mix_parameters,
    audit_model_density, configure_model_occupations, create_model_impurity_solver, get_beta_policy,
    native_fit_residual, physical_mean_field_energy,
)


def build_finite_graph_bridge(spec, configuration, *, scratch_directory, reference_density=None):
    """Create a native Gamma model in sorted Builder site order."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from libdmet2.system import lattice
    from libdmet2.mean_field.scf_model import KRHF_MODEL, KUHF_MODEL
    from libdmet2.mean_field.vcor import RVcor, UVcor
    from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices
    from pyscf_agent.embedding.reference_density import build_reference_density_seed

    h1, h2, metadata = build_model_hamiltonian_matrices(spec)
    nsite = h1.shape[0]
    restricted = configuration['reference'] == 'restricted'
    cell = lattice.fake_cell(np.diag([nsite + 2., 2., 2.]),
                             [('X', [float(i + 1), 1., 1.]) for i in range(nsite)], verbose=0)
    whole = lattice.LatticeModel(cell, [1, 1, 1])
    whole.build()
    lattices = []
    for fragment in configuration['fragments']:
        local = copy.copy(whole)
        local.build(val=list(fragment['orbital_indices']), virt=[])
        lattices.append(local)
    seed, initialization = build_reference_density_seed(spec, configuration, nsite, np=np)
    if reference_density is not None:
        seed = np.asarray(reference_density)
        if restricted and seed.shape == (1, nsite, nsite):
            seed = np.repeat(seed, 2, axis=0)
        initialization = {'strategy': 'provided_density', 'label': 'Provided reference density',
                          'applied_bias': 0., 'requested_seed_ignored': True,
                          'supplied_layout': 'full_site'}
    if seed.shape != (2, nsite, nsite):
        raise ValueError('Finite-graph reference density must contain the complete graph in sorted site order')
    audit_model_density(seed, populations=[configuration['nalpha'], configuration['nbeta']],
                        name='finite-graph reference density')
    occupations = np.linalg.eigvalsh(seed)
    if occupations.min() < -1e-8 or occupations.max() > 1. + 1e-8:
        raise ValueError('Reference density eigenvalues must lie between zero and one')
    if restricted and not np.allclose(seed[0], seed[1], atol=1e-8, rtol=0):
        raise ValueError('Restricted reference requires equal alpha and beta density')
    native_seed = seed.sum(axis=0)[None] if restricted else seed[:, None]
    nelec = configuration['nalpha'] + configuration['nbeta']
    mf = (KRHF_MODEL if restricted else KUHF_MODEL)(whole, nelec=nelec,
        spin=configuration['libdmet_sz'], h0=0., h1=h1[None], h2=h2, verbose=0)
    mf.chkfile = str(Path(scratch_directory) / 'model-reference.h5')
    close_temporary_scf_checkpoint(mf)
    vj, vk = mf.get_jk(dm_kpts=native_seed)
    baseline = (vj - .5 * vk)[None, 0] if restricted else (vj.sum(axis=0)[None] - vk)[:, 0]
    baseline = np.asarray(baseline).real
    potential = (RVcor if restricted else UVcor)(nao=nsite)
    potential.assign(baseline)
    w = np.einsum('iijj->ij', h2)
    return {'lattices': lattices, 'mean_field': mf, 'vcor': potential,
            'restricted': restricted, 'initial_density_k': native_seed,
            'reference_density_seed': np.array(seed[:1] if restricted else seed, copy=True),
            'baseline_potential': baseline, 'interaction_matrix': csr_matrix(w),
            'native_nelec': nelec, 'initialization': initialization,
            'metadata': {**metadata, 'execution_mode': 'finite_graph',
                'site_order': [int(site['id']) for site in sorted(spec['sites'], key=lambda item: int(item['id']))],
                'reference_self_consistent': False,
                'correlation_potential_strategy': 'seed_hf_baseline_plus_fitted_correction',
                'noninteracting_v_convention': {
                    'environment': 'density_updated_physical_fock_minus_impurity_jk',
                    'auxiliary_potential': 'fitted_correction_without_seed_hf_baseline_or_fragment_block',
                    'energy': 'full_physical_hamiltonian_democratic_partition',
                    'energy_environment': 'half_frozen_mean_field_core',
                } if configuration['contains_intersite_v'] and not configuration['interacting_bath'] else None},
            'hamiltonian_audit': []}


def _fragment_for_basis(bridge, basis):
    """Identify an explicit fragment by its canonical leading basis columns."""
    import numpy as np
    coefficients = np.asarray(basis)
    matches = []
    for position, latt in enumerate(bridge['lattices']):
        if coefficients.shape[-1] < latt.nimp:
            continue
        canonical = np.zeros((latt.nlo, latt.nimp))
        canonical[latt.imp_idx, np.arange(latt.nimp)] = 1.
        if np.allclose(coefficients[:, 0, :, :latt.nimp], canonical, atol=1e-9, rtol=0):
            matches.append(position)
    if len(matches) != 1:
        raise ValueError('Embedding basis must identify exactly one configured fragment')
    return matches[0]


def project_finite_interaction(bridge, basis, *, fragment_id=None):
    """Project either the complete U+V interaction or one fragment's subblock."""
    import numpy as np
    from .model_hamiltonian import project_density_density

    if fragment_id is None:
        return project_density_density(bridge, basis)
    indices = bridge['lattices'][fragment_id].imp_idx
    masked = np.zeros_like(basis)
    masked[:, 0, indices] = np.asarray(basis)[:, 0, indices]
    return project_density_density(bridge, masked)


def install_finite_graph_hooks(native, bridge, configuration):
    """Keep the solving and physical-energy Hamiltonians explicitly distinct."""
    import numpy as np
    from libdmet2.dmet import rdmet_helper
    from libdmet2.system.integral import Integral

    contains_v = configuration['contains_intersite_v']
    native.int_bath = configuration['interacting_bath']
    native.use_hcore_as_emb_ham = not contains_v
    native.calc_e_nib = False

    def get_ham_emb(C_lo_eo, vcor=None, int_bath=None, h0_emb=0., h2_emb=None, fname=None):
        del fname
        fragment_id = _fragment_for_basis(bridge, C_lo_eo)
        latt = native.latts[fragment_id]
        interacting = native.int_bath if int_bath is None else int_bath
        basis_k = latt.R2k(C_lo_eo)
        h2 = (project_finite_interaction(bridge, C_lo_eo,
                fragment_id=None if interacting else fragment_id) if h2_emb is None else np.asarray(h2_emb))
        h1 = native.trans_h1(native.hcore_lo, basis_k)
        if interacting or contains_v:
            projected = native.trans_rdm1(native.rdm1_lo, basis_k)
            h1 += native.trans_h1(native.vhf_lo, basis_k) - rdmet_helper.get_veff(projected, h2)
        if not interacting and contains_v:
            potential = native.vcor if vcor is None else vcor
            correction = np.array(potential.get() - bridge['baseline_potential'], copy=True)
            indices = np.asarray(latt.imp_idx)
            correction[:, indices[:, None], indices] = 0.
            h1 += native.trans_h1(correction[:, None], basis_k)
        # Legacy U-only finite Gamma NIB removes the entire local-cell vcor.
        # Its bath still changes through the mean-field density; no auxiliary
        # field is inserted in the solving Hamiltonian in that convention.
        return Integral(h0=h0_emb or 0., h1=h1[0] if native.restricted else h1,
                        h2=h2[0] if native.restricted else h2, basis=np.array(C_lo_eo, copy=True))

    def get_ham_dmet(imp_id, rdm1_emb, vhf_glob, ham_emb=None, imp_idx=None, compact=True):
        del rdm1_emb, vhf_glob, compact
        basis = native.C_lo_eos[imp_id] if ham_emb is None else ham_emb.basis
        latt = native.latts[imp_id]
        basis_k = latt.R2k(basis)
        h2 = project_finite_interaction(bridge, basis)
        projected = native.trans_rdm1(native.rdm1_lo, basis_k)
        frozen_core = native.trans_h1(native.vhf_lo, basis_k) - rdmet_helper.get_veff(projected, h2)
        h1 = native.trans_h1(native.hcore_lo, basis_k) + .5 * frozen_core
        selected = list(range(latt.nimp)) if imp_idx is None else list(imp_idx)
        rdmet_helper.get_h1_scaled(h1, selected)
        rdmet_helper.get_h2_scaled(h2, selected)
        bridge['hamiltonian_audit'].append({'iteration': int(native.cycle), 'impurity_id': int(imp_id),
            'solving_interaction': 'full_embedding' if native.int_bath else 'impurity_only',
            'energy_interaction': 'full_physical_U_plus_V_democratic_partition',
            'energy_environment': 'half_frozen_mean_field_core',
            'auxiliary_correlation_potential_in_energy': False})
        return Integral(h0=0., h1=h1[0] if native.restricted else h1,
                        h2=h2[0] if native.restricted else h2, basis=np.array(basis, copy=True))

    native.get_ham_emb = native.get_ham_imp = get_ham_emb
    native.get_ham_dmet = get_ham_dmet


def fragment_potential(value, fragments, *, restricted, tied=False):
    """Adapt the pure fragment parameterization to the native spin convention."""
    import numpy as np
    from pyscf_agent.providers.libdmet.fragment_fitting import FragmentLocalCorrelationPotential

    class NativeFragmentPotential(FragmentLocalCorrelationPotential):
        def get(self, _cell=0, kspace=True):
            result = super().get(_cell, kspace=kspace)
            return result[:1] if self.restricted else result

        def gradient(self):
            result = super().gradient()
            return result[:, :1] if self.restricted else result

    initial = np.asarray(value)
    if restricted and initial.shape[0] == 1:
        initial = np.repeat(initial, 2, axis=0)
    return NativeFragmentPotential(initial, fragments, restricted=restricted, tied=tied)


def fit_fragment_potentials(native, configuration, *, beta, adiis):
    """Fit explicit density blocks in the complete graph using native fitting."""
    import numpy as np
    fragments = configuration['fragments']
    tied = bool(configuration['translation_symmetry']['eligible']
        and configuration['translation_symmetry']['checks']['automatic_fragment_selector']
        and not configuration['contains_intersite_v'])
    before = np.array(native.vcor.get(), copy=True)
    before_parameters = np.array(native.vcor.param, copy=True)
    value = before.copy()
    records = []
    previous_fock = native.fock_lo
    native.fock_lo = np.broadcast_to(native.hcore_lo, previous_fock.shape).copy()
    try:
        groups = [fragments] if tied else [[fragment] for fragment in fragments]
        for group in groups:
            potential = fragment_potential(value, group, restricted=native.restricted, tied=tied)
            fitted, begin, end = native.fit_vcor_full(native.rdm1_glob[:, 0], vcor=potential,
                beta=beta, imp_fit=True, imp_idx=group[0]['orbital_indices'],
                max_cycle=300, method='BFGS', ytol=1e-7, gtol=1e-5,
                num_grad=math.isinf(beta), test_grad=False)
            value = np.array(fitted.get(), copy=True)
            native_begin, native_end = real_scalar(begin, 'fragment fit cost'), real_scalar(end, 'fragment fit cost')
            # Native fitting minimizes spin * ||delta rho||^2. Public model
            # diagnostics retain the legacy per-spin RMS residual convention.
            begin, end = native_fit_residual(native_begin), native_fit_residual(native_end)
            records.append({'fragment_ids': [item['fragment_id'] for item in group],
                'error_begin': begin, 'error_end': end,
                'native_cost_begin': native_begin, 'native_cost_end': native_end,
                'shared_parameters': tied})
    finally:
        native.fock_lo = previous_fock
    if native.cycle >= configuration['trace_fix_start']:
        shift = np.diagonal(value-before, axis1=-2, axis2=-1).mean()
        value -= shift * np.eye(native.nlo)
    fitted = copy.copy(native.vcor)
    fitted.assign(value)
    parameters, evidence = _mix_parameters(before_parameters, fitted.param, configuration, native.cycle, adiis)
    fitted.update(parameters)
    begin = max(item['error_begin'] for item in records)
    end = max(item['error_end'] for item in records)
    evidence.update(iteration=int(native.cycle)+1, density_fit_error_begin=begin,
                    density_fit_error=end, fragments=records,
                    fit_scope='fragment_local_blocks', translation_tied=tied,
                    density_fit_error_convention='per_spin_rms_frobenius_residual',
                    residual_aggregation='maximum_fragment_block_residual')
    return fitted, max(record['native_cost_begin'] for record in records), max(record['native_cost_end'] for record in records), evidence


def run_finite_graph_dmet(spec, configuration, *, scratch_directory, reference_density=None,
                          collect_local_rdms=False):
    """Return native finite-graph evidence, complete arrays, log and checkpoints."""
    import numpy as np
    del collect_local_rdms  # Retain the 2RDM evidence required to audit every solve.
    restricted = configuration['reference'] == 'restricted'
    root = Path(scratch_directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='libdmet2-finite-', dir=root))
    log_path = attempt / 'log-libdmet2-output.log'
    provider_log = {'provider': 'libdmet2', 'kind': 'dmet_output_log', 'path': str(log_path)}
    stage = 'finite_graph_bridge'
    records, mf_records, bath_records, fit_records, solvers = [], [], [], [], []
    adiis = None
    with NATIVE_EXECUTION_LOCK, log_path.open('w', encoding='utf-8') as output, \
            redirect_stdout(output), redirect_stderr(output):
        try:
            from pyscf import lib
            from libdmet2.dmet import rdmet, udmet
            from libdmet2.system.integral import load as load_integral
            bridge = build_finite_graph_bridge(spec, configuration, scratch_directory=attempt,
                                               reference_density=reference_density)
            mf = bridge['mean_field']
            for latt in bridge['lattices']:
                latt.stdout = latt.cell.stdout = latt.supercell.stdout = output
            with native_context(attempt, mf, output):
                stage = 'initialization'
                betas = get_beta_policy(configuration)
                solver_argss = []
                for position, fragment in enumerate(configuration['fragments']):
                    solver, args = create_model_impurity_solver(configuration, output=output,
                        scratch_directory=attempt, fragment_id='impurity-{0}'.format(position+1))
                    solvers.append(solver)
                    solver_argss.append(args)
                native = (rdmet.RDMET if restricted else udmet.UDMET)(bridge['lattices'], mf, solvers, None,
                    vcor=bridge['vcor'], rdm1_ao=bridge['initial_density_k'],
                    nelec=bridge['native_nelec'], solver_argss=solver_argss,
                    chkfile=str(attempt / 'native-finite-dmet.h5'), diis=False, diis_on_vcor=False,
                    load_mu_history=False, fit_spin=not restricted)
                install_finite_graph_hooks(native, bridge, configuration)
                configure_model_occupations(native)
                native.max_cycle = configuration['max_iterations']
                native.tol_energy = configuration['energy_tolerance']
                native.tol_rdm1 = configuration['density_tolerance'] * (2 if restricted else 1)
                native.beta = betas['lattice']
                native.charge_self_consistency = bool(configuration['contains_intersite_v'] or native.int_bath)
                native.restart_file = None
                native.mu_solver_args['tol'] = min(1e-4, configuration['density_tolerance'] * .1)
                native.save_ham = True
                adiis = lib.diis.DIIS(filename=str(attempt / 'outer-vcor-diis.h5'))
                adiis.space = configuration['diis_space']
                solve_mf, get_bath = native.solve_mf, native.get_bath
                nsite = configuration['site_count']
                populations = [configuration['nalpha'], configuration['nbeta']]

                def audited_mf(*args, **kwargs):
                    kwargs['fock_lo'] = native.hcore_lo
                    result = physical_mean_field_energy(native, solve_mf(*args, **kwargs))
                    rho = np.asarray(native.rdm1_mf)
                    rho = rho.reshape((1 if restricted else 2), 1, nsite, nsite)
                    evidence = audit_model_density(rho[:, 0], restricted=restricted,
                                                   populations=populations, name='finite-graph mean-field density')
                    occ = np.asarray(native.mo_occ) / (2 if restricted else 1)
                    fractional = int(np.count_nonzero((occ > 1e-8) & (occ < 1-1e-8)))
                    native.type_bath = 'eig' if fractional else 'svd'
                    native.nelec_embs_given = [None] * len(solvers)
                    native.spin_embs_given = [0] * len(solvers)
                    evidence.update(iteration=int(native.cycle)+1, energy=real_scalar(native.e_mf, 'mean-field energy'),
                                    fractional_occupation_count=fractional, kind=native.type_bath)
                    mf_records.append(evidence)
                    return result

                def audited_bath(imp_id, *args, **kwargs):
                    latt = native.latts[imp_id]
                    if native.type_bath == 'eig' and configuration['bath_spin_dimension_policy'] == 'max' and not native.int_bath:
                        density = np.asarray(native.rdm1_mf_R).reshape(1 if restricted else 2, 1, nsite, nsite)
                        basis, evidence = _max_spin_bath(latt, density * (.5 if restricted else 1.))
                    else:
                        # A Gamma graph still has an environment outside this fragment.
                        # Native default bath size is nimp, capped by the environment.
                        native.nbath = min(latt.nimp, nsite-latt.nimp) if native.type_bath == 'svd' else None
                        basis = get_bath(imp_id, *args, **kwargs)
                        evidence = {'policy': 'native', 'kind': native.type_bath}
                    evidence.update(_audit_basis(basis, latt))
                    projected = native.trans_rdm1(native.rdm1_mf, latt.R2k(basis))
                    fractional = mf_records[-1]['fractional_occupation_count']
                    number, sector = _embedding_sector(projected, nimp=latt.nimp,
                        fractional_count=fractional, restricted=restricted)
                    if fractional:
                        number = min(number, int(sum(populations)))
                        sector['selected_electron_count'] = number
                    native.nelec_embs_given[imp_id] = number
                    evidence.update(iteration=int(native.cycle)+1, fragment_id=configuration['fragments'][imp_id]['fragment_id'],
                                    electron_count_selection=sector)
                    bath_records.append(evidence)
                    return basis

                def mixed_fit(*args, **kwargs):
                    del args, kwargs
                    fitted, begin, end, evidence = fit_fragment_potentials(native, configuration, beta=betas['fit'], adiis=adiis)
                    fit_records.append(evidence)
                    return fitted, begin, end

                native.solve_mf, native.get_bath, native.fit_vcor = audited_mf, audited_bath, mixed_fit
                collect_results, evaluated, iteration_details = native.collect_results, {}, {}

                def collect_evidence(*args, **kwargs):
                    value = collect_results(*args, **kwargs)
                    evaluated.update(density_R=np.array(native.rdm1_mf_R, copy=True),
                                     density_k=np.array(native.rdm1_mf, copy=True),
                                     mf_energy=real_scalar(native.e_mf, 'mean-field energy'),
                                     lattice_mu=copy.deepcopy(getattr(native, '_model_lattice_mu', None)))
                    fragment_counts = []
                    for latt, density, basis in zip(native.latts, native.rdm1_embs, native.C_lo_eos):
                        _, counts = native.get_rdm1_nelec_imp(latt, density, basis)
                        fragment_counts.append(real_scalar(np.sum(counts), 'fragment electron count'))
                    iteration_details[int(native.cycle)+1] = {
                        'energy': real_scalar(value[2], 'finite-graph energy'),
                        'mean_field_energy': evaluated['mf_energy'],
                        'mean_field_energy_per_site': evaluated['mf_energy']/nsite,
                        'fragment_electron_counts': fragment_counts,
                        'embedding_orbital_counts': [basis.shape[-1] for basis in native.C_lo_eos],
                        'impurity_electron_counts': list(map(int, native.nelec_embs)),
                        'chemical_potential': getattr(native, '_model_lattice_mu', None),
                        'impurity_chemical_potential_shift': np.asarray(native.mu_glob).tolist(),
                        'bath_basis': {'kind': native.type_bath,
                            'fractional_occupation_count': mf_records[-1]['fractional_occupation_count']},
                    }
                    return value

                native.collect_results = collect_evidence
                print_history = native.print_iter_history

                def retain_history():
                    records[:] = _iteration_records(native, nimp=nsite, fit_records=fit_records)
                    if restricted:
                        for record in records:
                            record['mean_field_rdm1_change_max_abs'] *= .5
                    for record in records:
                        record.update(iteration_details.get(record['iteration'], {}))
                    return print_history()

                native.print_iter_history = retain_history
                stage = 'native_model_dmet'
                native.kernel()
                stage = 'scientific_validation'
                retain_history()
                total_energy = real_scalar(native.e_tot, 'finite-graph DMET energy')
                density_global = np.asarray(native.rdm1_glob)
                global_evidence = audit_model_density(density_global[:, 0], restricted=restricted,
                                                     name='assembled correlated graph density')
                particle_error = float(np.max(np.abs(np.asarray(global_evidence['spin_electron_counts'])-populations)))
                density_mf = evaluated['density_R'].reshape(1 if restricted else 2, 1, nsite, nsite)[:, 0]
                arrays = {'global_embedding_density_matrix': density_global * (.5 if restricted else 1.),
                    'global_embedding_density_matrix_full': density_global[:, 0] * (.5 if restricted else 1.),
                    'mean_field_density_matrix': np.repeat(density_mf*.5, 2, axis=0) if restricted else density_mf,
                    'mean_field_density_R': evaluated['density_R'], 'mean_field_density_k': evaluated['density_k'],
                    'reference_density_seed': bridge['reference_density_seed'],
                    'mean_field_baseline_potential': bridge['baseline_potential'],
                    'initial_correlation_potential': np.zeros_like(bridge['baseline_potential']),
                    'correlation_potential': np.asarray(native.vcor.get())-bridge['baseline_potential'],
                    'effective_local_potential': np.asarray(native.vcor.get())}
                fragment_results, rdm2_residuals = [], []
                for position, (latt, solver, fragment) in enumerate(zip(native.latts, solvers, configuration['fragments'])):
                    rho_emb = np.asarray(native.rdm1_embs[position])
                    rho_imp, _ = native.get_rdm1_nelec_imp(latt, rho_emb, native.C_lo_eos[position])
                    evidence = audit_model_density(rho_imp, restricted=restricted, name='physical fragment density')
                    if not solver.calls or not solver.energy_evaluations:
                        raise ValueError('Every fragment requires correlated solving and physical energy evidence')
                    rdm2 = solver.make_spin_rdm2()
                    call = solver.calls[-1]
                    rdm2_residuals.append(_audit_rdm2(rdm2, rho_emb,
                        ((call['nelec']+call['spin'])/2, (call['nelec']-call['spin'])/2)))
                    # Native lattices sort imp_idx; public fragment arrays follow
                    # the user's explicitly requested site order.
                    order = [list(latt.imp_idx).index(index) for index in fragment['orbital_indices']]
                    embedding_order = order + list(range(latt.nimp, rho_emb.shape[-1]))
                    rho_imp = np.take(np.take(rho_imp, order, axis=-2), order, axis=-1)
                    rho_emb = np.take(np.take(rho_emb, embedding_order, axis=-2), embedding_order, axis=-1)
                    local_rdm2 = rdm2[:, :latt.nimp, :latt.nimp, :latt.nimp, :latt.nimp]
                    for axis in range(1, 5):
                        local_rdm2 = np.take(local_rdm2, order, axis=axis)
                    local_arrays = {'density_matrix': rho_imp[None]*.5 if restricted else rho_imp,
                        'embedding_density_matrix': rho_emb[None]*.5 if restricted else rho_emb,
                        'spin_rdm2': local_rdm2,
                        'embedding_basis': np.take(native.C_lo_eos[position], embedding_order, axis=-1)}
                    for suffix, value in local_arrays.items():
                        arrays['fragment_{0}_{1}'.format(position+1, suffix)] = value
                        if position == 0:
                            arrays[suffix if suffix in ('embedding_basis', 'embedding_density_matrix') else 'fragment_'+suffix] = value
                    # Read the evaluated Hamiltonian saved before each chemical-
                    # potential solve. Rebuilding after kernel() would use the
                    # next fitted potential and its final extra mean-field solve.
                    saved_ham = load_integral(str(attempt / ('ham_imp_{0}.h5'.format(position))))
                    saved_h1, saved_h2 = np.asarray(saved_ham.h1), np.asarray(saved_ham.h2)
                    if restricted:
                        saved_h1, saved_h2 = saved_h1[None], saved_h2[None]
                    for axis in (-2, -1):
                        saved_h1 = np.take(saved_h1, embedding_order, axis=axis)
                    for axis in (-4, -3, -2, -1):
                        saved_h2 = np.take(saved_h2, embedding_order, axis=axis)
                    arrays['fragment_{0}_impurity_h1_cd'.format(position+1)] = saved_h1
                    arrays['fragment_{0}_impurity_h2_ccdd'.format(position+1)] = saved_h2
                    fragment_results.append({**copy.deepcopy(fragment),
                        'energy': solver.energy_evaluations[-1]['energy'],
                        'electron_count': evidence['electron_count'],
                        'embedding_orbital_count': rho_emb.shape[-1]})
                reconstruction = real_scalar(native.h0, 'constant energy') + sum(f['energy'] for f in fragment_results)
                energy_error = abs(total_energy-reconstruction)
                calls = [{**call, 'fragment_id': fragment['fragment_id']}
                         for fragment, solver in zip(configuration['fragments'], solvers) for call in solver.calls]
                energy_evaluations = [{**item, 'fragment_id': fragment['fragment_id']}
                    for fragment, solver in zip(configuration['fragments'], solvers) for item in solver.energy_evaluations]
                final = records[-1]
                checks = [
                    {'id': 'dmet_energy_change', 'category': 'convergence', 'observed': final['energy_change'],
                     'operator': 'absolute_less_than', 'limit': configuration['energy_tolerance']},
                    {'id': 'dmet_mean_field_density_change', 'category': 'convergence',
                     'observed': final['mean_field_rdm1_change_max_abs'], 'operator': 'less_than', 'limit': configuration['density_tolerance']},
                    {'id': 'dmet_all_impurity_calls_converged', 'category': 'convergence',
                     'observed': bool(calls) and all(item['converged'] for item in calls), 'operator': 'equal', 'expected': True},
                    {'id': 'dmet_spin_particle_error', 'category': 'constraint', 'observed': particle_error,
                     'operator': 'less_than', 'limit': native.mu_solver_args['tol']},
                    {'id': 'dmet_physical_energy_reconstruction', 'category': 'constraint', 'observed': energy_error,
                     'operator': 'less_than', 'limit': 1e-8},
                    {'id': 'dmet_embedding_basis_orthogonality', 'category': 'constraint',
                     'observed': max(item['orthogonality_max_abs'] for item in bath_records), 'operator': 'less_than', 'limit': 1e-7},
                    {'id': 'dmet_lattice_mean_field_valid', 'category': 'constraint', 'observed': len(mf_records) >= len(records),
                     'operator': 'equal', 'expected': True},
                    {'id': 'dmet_spin_rdm2_contractions', 'category': 'constraint', 'observed': max(rdm2_residuals),
                     'operator': 'less_than', 'limit': 1e-6}]
                for check in checks:
                    check.update(required=True, source='libdmet2_native_finite_graph_adapter')
                from pyscf_agent.result_quality import evaluate_quality_checks
                converged = evaluate_quality_checks(checks)['publication_eligible']
                raw = {'provider': 'libdmet2', 'execution_mode': 'finite_graph',
                    'native_driver': 'libdmet2.dmet.'+('rdmet.RDMET' if restricted else 'udmet.UDMET')+'.kernel',
                    'converged': bool(converged), 'energy_total': total_energy,
                    'energy_per_site': total_energy/nsite, 'fragments': fragment_results,
                    'mean_field_energy_per_site': evaluated['mf_energy']/nsite,
                    'mean_field_energy_convention': 'physical_hartree_fock_energy_at_auxiliary_lattice_density',
                    'iteration_records': records, 'scientific_checks': checks,
                    'impurity_calls': calls, 'energy_evaluations': energy_evaluations,
                    'particle_error': particle_error, 'energy_reconstruction_error': energy_error,
                    'bath_evidence': bath_records, 'mean_field_evidence': mf_records[:len(records)],
                    'bath': {'interacting_bath': native.int_bath,
                        'spin_dimension_policy': configuration['bath_spin_dimension_policy'],
                        'basis_policy': 'eig_for_fractional_mean_field_occupations_otherwise_svd',
                        'fragment_embedding_orbital_counts': [f['embedding_orbital_count'] for f in fragment_results],
                        'noninteracting_v_convention': bridge['metadata']['noninteracting_v_convention']},
                    'metadata': bridge['metadata'], 'provider_availability': libdmet2_availability(),
                    'reference_density_initialization': bridge['initialization'],
                    'hamiltonian_evidence': bridge['hamiltonian_audit'],
                    'numerical_array_metadata': {
                        'impurity_hamiltonians': {
                            'iteration': int(records[-1]['iteration']),
                            'stage': 'evaluated_embedding_before_chemical_potential_shift',
                            'source': 'native_saved_ham_imp_files',
                            'chemical_potential_included': False,
                            'auxiliary_correlation_potential': 'evaluated_iteration_solving_hamiltonian',
                            'orbital_order': 'requested_fragment_site_order_then_native_bath',
                            'h1_spin_order': ['spin_independent'] if restricted else ['alpha', 'beta'],
                            'h2_spin_order': ['spin_independent'] if restricted else ['aa', 'bb', 'ab'],
                            'interaction_scope': 'full_embedding' if native.int_bath else 'fragment_only',
                        },
                        'fragment_spin_rdm2': {'convention': 'spin_summed' if restricted else 'aa_bb_ab',
                                              'orbital_order': 'requested_fragment_site_order'},
                        'global_embedding_density_matrix_full': {'orbital_order': 'sorted_builder_site_ids',
                                                                'normalization': 'per_spin'},
                    },
                    'rdm2_contraction_residual': max(rdm2_residuals),
                    'chemical_potential': evaluated['lattice_mu'],
                    'impurity_chemical_potential_shift': np.asarray(native.mu_glob).tolist(),
                    'chemical_potential_convention': {'chemical_potential': 'evaluated_lattice_fermi_level',
                        'impurity_chemical_potential_shift': 'native_mu_glob_subtracted_on_impurity',
                        'null_lattice_fermi_level': 'empty_or_full_sector_infinite_limit'},
                    'correlation_potential_fit': {'implementation': 'native_libdmet2_fit_vcor_full',
                        'beta': None if math.isinf(betas['fit']) else betas['fit'],
                        'max_iterations': 300, 'method': 'BFGS', 'num_grad': math.isinf(betas['fit']),
                        'objective': 'spin_weighted_squared_density_residual',
                        'reported_residual': 'sqrt_native_objective_divided_by_two',
                        'residual_aggregation': 'maximum_fragment_block_residual',
                        'scope': 'fragment_local_blocks',
                        'translation_tied': bool(fit_records and fit_records[-1]['translation_tied'])},
                    'energy_convergence_measure': 'finite_graph_total_energy',
                    'density_fit_error_is_diagnostic_only': True}
                (attempt / 'scientific-evidence.json').write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')
                return raw, arrays, provider_log, checkpoint_files(attempt, kind='dmet_checkpoint')
        except Exception as exc:
            traceback.print_exc(file=output)
            evidence = {'stage': stage, 'error': str(exc), 'iteration_records': records,
                        'mean_field_evidence': mf_records, 'bath_evidence': bath_records,
                        'impurity_calls': [{**call, 'fragment_id': fragment['fragment_id']}
                            for fragment, solver in zip(configuration['fragments'], solvers) for call in solver.calls]}
            (attempt / 'failure-evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n')
            raise LibDMET2ExecutionError(str(exc), provider_log=provider_log,
                provider_files=checkpoint_files(attempt, kind='dmet_checkpoint'), stage=stage) from exc
        finally:
            handle = getattr(adiis, '_diisfile', None)
            if handle is not None:
                handle.close()
                adiis._diisfile = None
