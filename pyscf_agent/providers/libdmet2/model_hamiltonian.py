"""Translated lattice Hamiltonians and physical energies for native libDMET2.

The solving Hamiltonian retains impurity interactions for NIB, or projected
full interactions for an interacting bath. The energy observable uses democratic impurity
weights and half the frozen mean-field environment potential. Auxiliary
correlation potentials never enter that observable.
"""
from __future__ import annotations

import itertools
import copy
from pathlib import Path

from .. import close_temporary_scf_checkpoint


def _translation_source(spec, configuration):
    """Add deterministic one-site cell metadata for legacy regular lattices."""
    import numpy as np
    from pyscf_agent.providers.libdmet.translation import audit_builder_translation

    if audit_builder_translation(spec)['eligible']:
        return spec, 'builder_primitive_cell'
    if configuration.get('translation_backend') != 'native_lattice':
        raise ValueError('Model translation requires audited Builder cells or a validated regular lattice')
    source = copy.deepcopy(spec)
    dimension = int(configuration['dimension'])
    sites = source['sites']
    use_cells = all(isinstance(site.get('cell_index'), (list, tuple)) and
                    len(site['cell_index']) >= dimension for site in sites)
    coords = [tuple(site['cell_index'][:dimension]) if use_cells else
              tuple(round(float(site.get(axis, 0.)), 10) for axis in ('x', 'y', 'z')[:dimension])
              for site in sites]
    axes = [sorted({coordinate[axis] for coordinate in coords}) for axis in range(dimension)]
    shape = [len(axis) for axis in axes]
    if len(set(coords)) != len(sites) or np.prod(shape) != len(sites):
        raise ValueError('Regular lattice coordinates must form a complete unique rectangular grid')
    if shape != list(configuration['lattice_shape']):
        raise ValueError('Regular lattice coordinates disagree with the validated lattice shape')
    for site, coordinate in zip(sites, coords):
        index = [axes[axis].index(value) for axis, value in enumerate(coordinate)]
        site.update(cell_index=index, basis_index=0)
        for axis, value in zip(('x', 'y', 'z'), index):
            site[axis] = float(value)
    source['primitive_cell'] = {'vectors': np.eye(dimension).tolist(), 'repetitions': shape, 'basis_size': 1}
    return source, 'synthetic_regular_lattice'


def translate_builder_model(spec, configuration):
    """Translate the audited primitive-cell template without legacy imports."""
    import numpy as np
    from libdmet2.system import lattice
    from pyscf_agent.providers.libdmet.translation import audit_builder_translation

    source, translation_source = _translation_source(spec, configuration)
    audit = audit_builder_translation(source)
    if not audit['eligible']:
        raise ValueError('libDMET2 model translation requires an audited Builder template: '
                         + '; '.join(audit['issues']))
    dimension = int(audit['dimension'])
    repetitions = np.asarray(audit['repetitions'], dtype=int)
    shape = np.asarray(configuration['impurity_shape'], dtype=int)
    if shape.shape != repetitions.shape or np.any(shape <= 0) or np.any(repetitions % shape):
        raise ValueError('The impurity shape must divide the audited Builder repetitions')
    vectors = np.asarray(source['primitive_cell']['vectors'], dtype=float)[:, :dimension]
    if vectors.shape != (dimension, dimension) or abs(np.linalg.det(vectors)) < 1e-10:
        # Match the shared legacy template convention for degenerate drawing vectors.
        lengths = np.linalg.norm(vectors, axis=1)
        vectors = np.diag(np.where(lengths > 1e-8, lengths, 1.))
    basis = sorted(audit['basis_sites'], key=lambda site: site['basis_index'])
    internal = list(itertools.product(*[range(int(length)) for length in shape]))
    by_cell_basis = {(tuple(site['cell_index']), int(site['basis_index'])): int(site['id'])
                     for site in source['sites']}
    configured_fragments = configuration.get('fragments') or []
    representative_ids = list(configured_fragments[0].get('site_ids') or []) if configured_fragments else []
    if representative_ids:
        # Regular square fragments use row-major geometry order, whereas
        # itertools.product is column-major. Choose the physical LO order
        # before creating the cell so every density/integral shares the
        # request's representative fragment order.
        positions = {int(site_id): index for index, site_id in enumerate(representative_ids)}
        try:
            internal.sort(key=lambda cell: positions[by_cell_basis[cell, int(basis[0]['basis_index'])]])
            ordered_ids = [by_cell_basis[cell, int(site['basis_index'])] for cell in internal for site in basis]
        except KeyError as exc:
            raise ValueError('The translated representative fragment must contain the reference cell orbitals') from exc
        if ordered_ids != representative_ids:
            raise ValueError('The translated local orbital order does not match the representative fragment')
    internal_position = {tuple(cell): index for index, cell in enumerate(internal)}
    atom = [('X', np.asarray(cell) @ vectors + np.asarray(site['position']))
            for cell in internal for site in basis]
    fake = lattice.fake_cell(shape[:, None] * vectors, atom, verbose=0)
    mesh = list(map(int, repetitions // shape)) + [1] * (3 - dimension)
    latt = lattice.LatticeModel(fake, mesh)
    latt.build()
    nlo, ncell, nbasis = latt.nao, latt.ncells, len(basis)
    h1 = np.zeros((ncell, nlo, nlo))
    interaction = np.zeros_like(h1)
    for inner in internal:
        for term in audit['one_body_terms']:
            target = np.asarray(inner) + np.asarray(term['cell_offset'])
            within = tuple(target % shape)
            outer = np.zeros(3, dtype=int)
            outer[:dimension] = target // shape
            r = latt.cell_pos2idx(outer)
            source_index = internal_position[inner] * nbasis + int(term['source_basis'])
            target_index = internal_position[within] * nbasis + int(term['target_basis'])
            multiplicity = int(term.get('multiplicity', 1))
            h1[r, target_index, source_index] += float(term['t']) * multiplicity
            interaction[r, target_index, source_index] += float(term['V']) * multiplicity
    for inner_index in range(len(internal)):
        for site in basis:
            orbital = inner_index * nbasis + int(site['basis_index'])
            h1[0, orbital, orbital] += float(site['epsilon'])
            interaction[0, orbital, orbital] += float(site['U'])
    hcore_k = latt.R2k(h1)
    if not np.allclose(hcore_k, hcore_k.swapaxes(-1, -2).conj(), rtol=0, atol=1e-9):
        raise ValueError('Builder translation did not produce Hermitian hopping blocks')
    # (ii|jj)=W_ij: U n_up n_down and V n_i n_j with each physical bond once.
    h2 = np.zeros((ncell, nlo, nlo, nlo, nlo))
    indices = np.arange(nlo)
    h2[:, indices[:, None], indices[:, None], indices, indices] = interaction
    sorted_ids = sorted(int(site['id']) for site in spec['sites'])
    sorted_position = {site_id: index for index, site_id in enumerate(sorted_ids)}
    native_ids = []
    for outer in latt.Rs:
        for inner in internal:
            cell = tuple((outer[:dimension] * shape + inner) % repetitions)
            native_ids.extend(by_cell_basis[cell, int(site['basis_index'])] for site in basis)
    site_order = np.asarray([sorted_position[site_id] for site_id in native_ids], dtype=int)
    if sorted(site_order.tolist()) != list(range(len(sorted_ids))):
        raise ValueError('Translated native orbitals do not bijectively cover Builder sites')
    return {'lattices': [latt], 'hcore_r': h1, 'hcore_k': hcore_k, 'h2': h2,
            'interaction_r': interaction, 'site_order': site_order, 'site_ids': native_ids,
            'sorted_site_ids': sorted_ids, 'metadata': {
                'translation_audit': audit, 'kmesh': mesh, 'impurity_shape': shape.tolist(),
                'translation_source': translation_source,
                'translation_replica_site_ids': [native_ids[start:start+nlo]
                                                 for start in range(0, len(native_ids), nlo)],
                'impurity_site_ids': native_ids[:nlo], 'impurity_orbital_count': nlo,
                'cell_count': ncell, 'site_count': len(sorted_ids),
                'site_order_convention': 'native_flat_index_to_sorted_builder_site_index',
                'interaction_convention': 'U*n_up*n_down + sum_unique_bonds(V*n_i*n_j)',
                'energy_unit': spec.get('energy_unit', 'a.u.'),
            }}


def expand_density_to_site(bridge, density_r):
    """Return spin densities in ascending original Builder site-id order."""
    import numpy as np
    density = np.asarray(density_r)
    if bridge.get('restricted', False):
        if density.ndim == 3:
            density = density[None]
        if density.ndim != 4 or density.shape[0] != 1:
            raise ValueError('Restricted native density must have zero or one spin axis')
        density = density * .5
    expanded = np.asarray(bridge['lattices'][0].expand(density))
    inverse = np.argsort(bridge['site_order'])
    return expanded[:, inverse][:, :, inverse]


def build_model_bridge(spec, configuration, *, scratch_directory, reference_density=None):
    """Build the native model and spin seed; no self-consistent HF is run here."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from libdmet2.mean_field.scf_model import KRHF_MODEL, KUHF_MODEL
    from libdmet2.mean_field.vcor import RVcor, UVcor
    from pyscf_agent.embedding.reference_density import build_reference_density_seed

    bridge = translate_builder_model(spec, configuration)
    restricted = configuration['reference'] == 'restricted'
    bridge['restricted'] = restricted
    latt = bridge['lattices'][0]
    nlo, nkpts = latt.nao, latt.nkpts
    seed_configuration = {**configuration, 'execution_mode': 'translational',
                          'fragments': [{'site_ids': bridge['site_ids'][:nlo]}]}
    local_seed, initialization = build_reference_density_seed(spec, seed_configuration, nlo, np=np)
    seed_r = np.zeros((2, nkpts, nlo, nlo))
    seed_r[:, 0] = local_seed
    if reference_density is not None:
        supplied = np.asarray(reference_density)
        if restricted and supplied.shape in ((1, nlo, nlo), (1, len(spec['sites']), len(spec['sites']))):
            supplied = np.repeat(supplied, 2, axis=0)
        if supplied.shape == local_seed.shape:
            seed_r[:, 0] = supplied
        elif supplied.shape == (2, len(spec['sites']), len(spec['sites'])):
            order = bridge['site_order']
            native = supplied[:, order][:, :, order]
            seed_r = native[:, :, :nlo].reshape(2, nkpts, nlo, nlo)
            if not np.allclose(latt.expand(seed_r), native, rtol=0, atol=1e-8):
                raise ValueError('Supplied reference density violates the audited translation symmetry')
        else:
            raise ValueError('Reference density must have local-cell or complete site spin layout')
        initialization = {'strategy': 'provided_density', 'label': 'Provided reference density',
                          'applied_bias': 0.0, 'requested_seed_ignored': True,
                          'supplied_layout': 'local_cell' if supplied.shape == local_seed.shape else 'full_site'}
    seed_k = latt.R2k(seed_r)
    target = np.asarray(configuration['spin_filling']) * nlo
    if (not np.all(np.isfinite(seed_k)) or
            not np.allclose(seed_k, seed_k.swapaxes(-1, -2).conj(), rtol=0, atol=1e-8) or
            not np.allclose(np.trace(seed_r[:, 0], axis1=-2, axis2=-1), target, rtol=0, atol=1e-8)):
        raise ValueError('Reference density must preserve finite Hermitian spin populations')
    occupations = np.linalg.eigvalsh(seed_k)
    if occupations.min() < -1e-8 or occupations.max() > 1. + 1e-8:
        raise ValueError('Reference density eigenvalues must lie between zero and one')
    if restricted and not np.allclose(seed_k[0], seed_k[1], rtol=0, atol=1e-8):
        raise ValueError('Restricted reference requires equal alpha and beta density')
    native_seed_r = seed_r.sum(axis=0) if restricted else seed_r
    native_seed_k = seed_k.sum(axis=0) if restricted else seed_k
    native_nelec = float(target.sum())
    mean_field = (KRHF_MODEL if restricted else KUHF_MODEL)(latt, nelec=native_nelec,
                            spin=int(configuration.get('nalpha', 0) - configuration.get('nbeta', 0)),
                            h0=0., h1=bridge['hcore_k'], h2=bridge['h2'], verbose=0)
    mean_field.chkfile = str(Path(scratch_directory).resolve() / 'model-reference.h5')
    close_temporary_scf_checkpoint(mean_field)
    vj, vk = mean_field.get_jk(dm_kpts=native_seed_k)
    vhf_k = vj - .5*vk if restricted else vj.sum(axis=0)[None] - vk
    baseline = np.asarray(latt.k2R(vhf_k)[None, 0] if restricted else latt.k2R(vhf_k)[:, 0]).real
    potential = (RVcor if restricted else UVcor)(nao=nlo)
    from .correlation_restart import load_correlation_seed
    correction, correlation_initialization = load_correlation_seed(
        spec, configuration, site_order=bridge['site_order'], shape=baseline.shape, np=np)
    potential.assign(baseline + correction)
    interaction = csr_matrix(latt.expand(bridge['interaction_r']))
    if (interaction - interaction.T).nnz and np.max(abs((interaction-interaction.T).data)) > 1e-9:
        raise ValueError('Translated density-density interaction is not symmetric')
    bridge.update(mean_field=mean_field, initial_density_k=native_seed_k, native_nelec=native_nelec,
                  initial_density_r=native_seed_r,
                  reference_density_seed=np.array(seed_r[:1, 0] if restricted else seed_r[:, 0], copy=True),
                  baseline_potential=baseline, initial_correction=correction,
                  correlation_initialization=correlation_initialization,
                  vcor=potential, interaction_matrix=interaction,
                  native_init_kwargs={'rdm1_ao': native_seed_k, 'vj_ao': vj, 'vk_ao': vk, 'nelec': native_nelec},
                  initialization=initialization)
    bridge['metadata'].update(reference_initialization=initialization,
                              reference_self_consistent=False,
                              correlation_potential_strategy='seed_hf_baseline_plus_fitted_correction',
                              noninteracting_v_convention={
                                  'environment': 'density_updated_physical_fock_minus_impurity_jk',
                                  'auxiliary_potential': 'fitted_correction_without_seed_hf_baseline',
                                  'energy': 'full_physical_hamiltonian_democratic_partition',
                                  'energy_environment': 'half_frozen_mean_field_core',
                              } if configuration['contains_intersite_v'] and not configuration['interacting_bath'] else None)
    return bridge


def project_density_density(bridge, basis, *, impurity_only=False):
    """Sparse W projection into aa, bb, ab ERIs without a lattice ERI tensor."""
    import numpy as np
    coeff = np.asarray(basis)
    latt = bridge['lattices'][0]
    if coeff.ndim != 4 or coeff.shape[0] not in (1, 2) or coeff.shape[1:3] != (latt.ncells, latt.nao):
        raise ValueError('Model embedding basis must have (1|2,ncell,nlo,neo) layout')
    if np.max(np.abs(coeff.imag), initial=0) > 1e-10:
        raise ValueError('Model U+V projection requires real real-space embedding orbitals')
    neo = coeff.shape[-1]
    flat = coeff.real.reshape(coeff.shape[0], latt.ncells * latt.nao, neo)
    interaction = bridge['interaction_matrix']
    if impurity_only:
        flat = flat[:, :latt.nao]
        interaction = interaction[:latt.nao, :latt.nao]
    pairs = [np.einsum('xi,xj->xij', block, block).reshape(flat.shape[1], neo * neo) for block in flat]
    spin_pairs = ((0, 0),) if coeff.shape[0] == 1 else ((0, 0), (1, 1), (0, 1))
    return np.asarray([(pairs[a].T @ (interaction @ pairs[b])).reshape((neo,) * 4)
                       for a, b in spin_pairs])


def install_model_hooks(native, bridge, configuration):
    """Install instance-local NIB and physical-energy hooks; leave upstream untouched."""
    import numpy as np
    from libdmet2.dmet import rdmet_helper
    from libdmet2.mean_field.vcor import RVcor, UVcor
    from libdmet2.system.integral import Integral

    contains_v = bool(configuration['contains_intersite_v'])
    native.int_bath = bool(configuration['interacting_bath'])
    native.use_hcore_as_emb_ham = not contains_v
    native.calc_e_nib = False
    original_ham = native.get_ham_emb
    bridge['hamiltonian_audit'] = []

    def get_h2_emb(basis, int_bath=True, **_kwargs):
        return project_density_density(bridge, basis, impurity_only=not int_bath)

    def get_ham_emb(C_lo_eo, vcor=None, int_bath=None, h0_emb=0., h2_emb=None, fname=None):
        potential = native.vcor if vcor is None else vcor
        interacting = native.int_bath if int_bath is None else int_bath
        if not interacting and contains_v:
            potential_correction = (RVcor if native.restricted else UVcor)(nao=native.nlo)
            potential_correction.assign(potential.get() - bridge['baseline_potential'])
            potential = potential_correction
        return original_ham(C_lo_eo, vcor=potential, int_bath=interacting,
                            h0_emb=h0_emb, h2_emb=h2_emb, fname=fname)

    def get_ham_dmet(imp_id, rdm1_emb, vhf_glob, ham_emb=None, imp_idx=None, compact=True):
        del rdm1_emb, vhf_glob, compact
        basis = native.C_lo_eos[imp_id] if ham_emb is None else ham_emb.basis
        latt = native.latts[imp_id]
        basis_k = latt.R2k(basis)
        physical_h2 = project_density_density(bridge, basis)
        hcore = native.trans_h1(native.hcore_lo, basis_k)
        mf_density = native.trans_rdm1(native.rdm1_lo, basis_k)
        frozen_core = native.trans_h1(native.vhf_lo, basis_k) - rdmet_helper.get_veff(mf_density, physical_h2)
        h1 = hcore + 0.5 * frozen_core
        selected = list(range(latt.nimp)) if imp_idx is None else list(imp_idx)
        rdmet_helper.get_h1_scaled(h1, selected)
        rdmet_helper.get_h2_scaled(physical_h2, selected)
        physical = Integral(h0=0., h1=h1[0] if native.restricted else h1,
                            h2=physical_h2[0] if native.restricted else physical_h2,
                            basis=np.array(basis, copy=True))
        bridge['hamiltonian_audit'].append({
            'iteration': int(native.cycle), 'impurity_id': int(imp_id),
            'solving_interaction': 'full_embedding' if native.int_bath else 'impurity_only',
            'energy_interaction': 'full_physical_U_plus_V_democratic_partition',
            'energy_environment': 'half_frozen_mean_field_core',
            'auxiliary_correlation_potential_in_energy': False,
        })
        return physical

    native.get_h2_emb = get_h2_emb
    native.get_ham_emb = get_ham_emb
    native.get_ham_imp = get_ham_emb
    native.get_ham_dmet = get_ham_dmet
    return bridge
