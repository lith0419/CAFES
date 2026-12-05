"""Primitive-cell collinear k-point Hartree–Fock for an interacting U+V model."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...contracts import RuntimeSpec
from ...providers.libdmet.translation import audit_builder_translation
from ...registry import default_registry
from .lattice_resize import periodic_bond_stencil


BondStencil = dict[tuple[int, int, int, int], dict[str, Any]]


def prepare_kuhf_model(
    spec: dict[str, Any], options: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], BondStencil]:
    """Validate a two-sublattice Builder graph and resolve its primitive stencil."""
    capability = default_registry().capability('kuhf', namespace='model_hamiltonian.solver')
    if capability is None:
        raise RuntimeError('Periodic model KUHF is missing from the capability registry')
    option_contract = capability.metadata['solver_options']
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError('KUHF solver.options must be an object')
    unknown = sorted(set(options).difference(option_contract))
    if unknown:
        raise ValueError('Unknown KUHF solver option(s): ' + ', '.join(unknown))
    seed = options.get('reference_density_guess', option_contract['reference_density_guess']['default'])
    if seed not in option_contract['reference_density_guess']['enum']:
        raise ValueError('KUHF reference_density_guess must be af or cdw')
    if spec.get('representation', 'finite_cluster') != 'finite_cluster' or spec.get('boundary') != 'periodic':
        raise ValueError('KUHF requires a finite periodic Builder lattice')
    audit = audit_builder_translation(spec)
    if not audit['eligible'] or audit['dimension'] != 2 or audit['basis_size'] != 2:
        issues = ' '.join(audit['issues'])
        raise ValueError('KUHF requires a translation-equivalent 2D lattice with two sites per cell. ' + issues)

    template_mesh = audit['repetitions']
    counts = spec.get('nelec')
    cells = math.prod(template_mesh)
    if not isinstance(counts, (list, tuple)) or list(counts) != [cells, cells]:
        raise ValueError('KUHF requires equal spin populations at half filling')
    kmesh = options.get('kmesh', template_mesh)
    if (
        not isinstance(kmesh, (list, tuple))
        or len(kmesh) != 2
        or any(type(size) is not int or not 2 <= size <= 64 for size in kmesh)
    ):
        raise ValueError('KUHF kmesh must contain two integers from 2 to 64')
    return (
        {
            'kmesh': list(kmesh),
            'template_repetitions': list(template_mesh),
            'reference_density_guess': seed,
            **capability.metadata['numerics'],
        },
        audit['basis_sites'],
        periodic_bond_stencil(spec, template_mesh),
    )


def _model_integrals(
    kmesh: list[int], basis: list[dict[str, Any]], stencil: BondStencil,
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    lx, ly = kmesh
    hopping = np.zeros((lx, ly, 2, 2))
    interaction = np.zeros_like(hopping)
    for (source, target, dx, dy), bond in stencil.items():
        t = bond.get('effective_t', bond.get('t', 0.0))
        v = bond.get('effective_V', bond.get('V', 0.0))
        for index in ((dx % lx, dy % ly, target, source), (-dx % lx, -dy % ly, source, target)):
            hopping[index] += t
            interaction[index] += v
    for site in basis:
        index = (0, 0, site['basis_index'], site['basis_index'])
        hopping[index] += site['epsilon']
        interaction[index] += site['U']
    hcore = np.fft.fftn(hopping, axes=(0, 1)).reshape(lx * ly, 2, 2)
    if np.max(np.abs(hcore - hcore.conj().transpose(0, 2, 1))) >= 1e-12:
        raise ValueError('KUHF received a non-Hermitian model Hamiltonian')
    return hcore, interaction


def _coulomb_exchange(
    dm: ArrayLike, interaction: NDArray[np.float64], kmesh: list[int],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    lx, ly = kmesh
    dm = np.asarray(dm).reshape(2, lx, ly, 2, 2)
    real_space_density = np.fft.ifftn(dm, axes=(1, 2))
    primitive_occupations = np.diagonal(real_space_density[:, 0, 0], axis1=-2, axis2=-1).real
    coulomb_diagonal = np.einsum('ab,sb->sa', interaction.sum(axis=(0, 1)), primitive_occupations)
    coulomb = np.zeros_like(dm, dtype=complex)
    coulomb[:, :, :, 0, 0] = coulomb_diagonal[:, 0, None, None]
    coulomb[:, :, :, 1, 1] = coulomb_diagonal[:, 1, None, None]
    exchange = np.fft.fftn(interaction[None] * real_space_density, axes=(1, 2))
    return coulomb.reshape(2, lx * ly, 2, 2), exchange.reshape(2, lx * ly, 2, 2)


def _build_mean_field(
    hcore: NDArray[np.complex128], interaction: NDArray[np.float64],
    settings: dict[str, Any], verbose: int,
) -> tuple[Any, NDArray[np.float64]]:
    from pyscf.pbc import gto, scf  # type: ignore[import-untyped]
    from pyscf.pbc.scf import addons  # type: ignore[import-untyped]

    lx, ly = settings['kmesh']
    nkpoints = lx * ly
    # PySCF needs a two-orbital cell for the SCF driver. The model supplies
    # its own Hamiltonian, overlap, interaction and zero nuclear energy.
    cell = gto.Cell()
    cell.a = np.diag([4.0, 4.0, 20.0])
    cell.atom = 'H 0 0 0; H 0 0 1.4'
    cell.unit = 'Bohr'
    cell.basis = 'sto-3g'
    cell.spin = 0
    cell.verbose = 0
    cell.build()
    cell.energy_nuc = lambda *args: 0.0
    kpoints = cell.make_kpts([lx, ly, 1], wrap_around=False, with_gamma_point=True)
    mean_field = scf.KUHF(cell, kpoints, exxdiv=None)
    mean_field.get_hcore = lambda *args: hcore
    mean_field.get_ovlp = lambda *args: np.broadcast_to(np.eye(2), (nkpoints, 2, 2)).copy()

    def get_jk(
        cell: Any = None, dm_kpts: Any = None, hermi: int = 1, kpts: Any = None,
        kpts_band: Any = None, **kwargs: Any,
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        if kpts_band is not None:
            raise ValueError('KUHF Coulomb and exchange use the SCF mesh only')
        return _coulomb_exchange(dm_kpts, interaction, settings['kmesh'])

    mean_field.get_jk = get_jk
    mean_field.eig = lambda fock, overlap, **kwargs: np.linalg.eigh(np.asarray(fock))
    mean_field = addons.smearing_(mean_field, sigma=1 / settings['beta'], method='fermi', fix_spin=True)
    mean_field.chkfile = None
    mean_field.max_cycle = settings['max_cycle']
    mean_field.conv_tol = settings['energy_tolerance_per_primitive_cell']
    mean_field.conv_tol_grad = settings['orbital_gradient_tolerance']
    mean_field.diis_space = settings['diis_space']
    mean_field.diis_start_cycle = settings['diis_start_cycle']
    mean_field.damp = settings['damping']
    mean_field.verbose = verbose

    more = 0.5 + settings['seed_bias']
    less = 0.5 - settings['seed_bias']
    beta_diagonal = (less, more) if settings['reference_density_guess'] == 'af' else (more, less)
    diagonal = np.asarray([(more, less), beta_diagonal])
    density = np.zeros((2, nkpoints, 2, 2))
    density[:, :, 0, 0] = diagonal[:, 0, None]
    density[:, :, 1, 1] = diagonal[:, 1, None]
    return mean_field, density


def _final_state(charge: float, magnetization: float, threshold: float) -> str:
    charge_order = abs(charge) > threshold
    magnetic_order = abs(magnetization) > threshold
    if charge_order and magnetic_order:
        return 'mixed'
    if charge_order:
        return 'CDW-like'
    if magnetic_order:
        return 'AF-like'
    return 'near-unordered'


def run_periodic_kuhf(
    spec: dict[str, Any], outputs: list[str], *, options: Any, runtime: RuntimeSpec,
) -> dict[str, Any]:
    """Solve the finite-mesh mean-field problem without a full-lattice matrix."""
    settings, basis, stencil = prepare_kuhf_model(spec, options)
    kmesh = settings['kmesh']
    nkpoints = math.prod(kmesh)
    hcore, interaction = _model_integrals(kmesh, basis, stencil)
    mean_field, density = _build_mean_field(hcore, interaction, settings, runtime.verbose)
    history: list[dict[str, float | int]] = []

    def record(env: Mapping[str, Any]) -> None:
        history.append({
            'cycle': int(env['cycle']) + 1,
            'energy_per_site': float(env['e_tot']) / 2,
            'orbital_gradient_norm': float(env['norm_gorb']),
            'density_change_norm': float(env['norm_ddm']),
        })

    mean_field.callback = record
    mean_field.kernel(dm0=density)
    density = np.asarray(mean_field.make_rdm1())
    veff = mean_field.get_veff(dm_kpts=density)
    orbital_energies, coefficients = mean_field.eig(hcore[None] + veff, None)
    occupations = np.asarray(mean_field.get_occ(orbital_energies, coefficients))
    mapped_density = np.asarray(mean_field.make_rdm1(coefficients, occupations))
    residual = float(np.max(np.abs(mapped_density - density)))
    spin_sublattice_density = np.diagonal(density.mean(axis=1), axis1=-2, axis2=-1).real
    filling_error = float(np.max(np.abs(spin_sublattice_density.sum(axis=1) - 1)))
    total_density = spin_sublattice_density.sum(axis=0)
    spin_density = spin_sublattice_density[0] - spin_sublattice_density[1]
    charge = float((total_density[0] - total_density[1]) / 2)
    magnetization = float((spin_density[0] - spin_density[1]) / 2)
    kinetic = float(np.einsum('kij,skji->', hcore, density).real / nkpoints / 2)
    interaction_energy = float(np.einsum('skij,skji->', veff, density).real / nkpoints / 4)
    energy = kinetic + interaction_energy
    if not math.isfinite(energy) or abs(energy - mean_field.e_tot / 2) >= 1e-9:
        raise RuntimeError('KUHF energy disagrees with the per-site model energy functional')
    occupation_complement = 1 - occupations
    entropy = float(-np.sum(
        occupations * np.log(np.clip(occupations, 1e-300, 1))
        + occupation_complement * np.log(np.clip(occupation_complement, 1e-300, 1))
    ) / nkpoints / 2)
    double_occupancy = float(np.mean(spin_sublattice_density[0] * spin_sublattice_density[1]))
    phase = _final_state(charge, magnetization, settings['order_parameter_threshold'])
    quality_source = 'periodic_model_kuhf'
    quality_checks = [
        {'id': 'kuhf_scf_convergence', 'category': 'convergence', 'operator': 'equal',
         'observed': bool(mean_field.converged), 'expected': True, 'source': quality_source},
        {'id': 'kuhf_density_fixed_point', 'category': 'convergence', 'operator': 'less_than',
         'observed': residual, 'limit': settings['fixed_point_density_tolerance_max'], 'source': quality_source},
        {'id': 'kuhf_spin_filling', 'category': 'constraint', 'operator': 'less_than',
         'observed': filling_error, 'limit': settings['spin_filling_tolerance'], 'source': quality_source},
    ]
    converged = (
        bool(mean_field.converged)
        and residual < settings['fixed_point_density_tolerance_max']
        and filling_error < settings['spin_filling_tolerance']
    )
    site_count = 2 * nkpoints
    energy_unit = str(spec.get('energy_unit') or 'a.u.').strip() or 'a.u.'
    result = {
        'task_type': 'model_hamiltonian',
        'model': spec.get('model', 'hubbard'),
        'solver': 'kuhf',
        'reference': 'kuhf',
        'restricted_reference': False,
        'runtime': asdict(runtime),
        'kuhf_configuration': settings,
        'lattice_shape': kmesh,
        'site_count': site_count,
        'bond_count': len(stencil) * nkpoints,
        'norb': site_count,
        'nelec': [nkpoints, nkpoints],
        'energy_unit': energy_unit,
        'energy': energy * site_count,
        'energy_per_site': energy,
        'energy_per_cell': 2 * energy,
        'kinetic_energy_per_site': kinetic,
        'interaction_energy_per_site': interaction_energy,
        'free_energy_per_site': energy - entropy / settings['beta'],
        'entropy_per_site': entropy,
        'mean_double_occupancy': double_occupancy,
        'spin_sublattice_density': spin_sublattice_density.tolist(),
        'charge_imbalance': charge,
        'absolute_charge_imbalance': abs(charge),
        'staggered_magnetization': magnetization,
        'absolute_staggered_magnetization': abs(magnetization),
        'final_state': phase,
        'converged': converged,
        'pyscf_scf_converged': bool(mean_field.converged),
        'reference_converged': bool(mean_field.converged),
        'reference_initial_guess': settings['reference_density_guess'],
        'density_fixed_point_residual_max': residual,
        'spin_filling_error': filling_error,
        'hermiticity_error': float(np.max(np.abs(density - density.conj().transpose(0, 1, 3, 2)))),
        'iterations': len(history),
        'scf_history': history,
        'quality_checks': quality_checks,
        'analysis_text': f'Periodic model KUHF on {kmesh[0]}×{kmesh[1]}, E/N={energy:.12g} {energy_unit}, {phase}',
        'requested_outputs': outputs,
    }
    result['missing_requested_outputs'] = [output for output in outputs if output not in result]
    return result
