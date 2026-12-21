"""Compare converged molecular active spaces during explicit result analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..study_state import checkpoint_artifact
from .policies import scan_path_continuity_policy


ACTIVE_SPACE_RISK = 'active_space_continuity_risk'
_WEIGHT_FLOOR = float(scan_path_continuity_policy()['minimum_projected_weight'])


def _artifact(case, kind):
    """Only read the two registered artifacts from the producing run."""
    task = case['task_report']
    root = Path(task['work_dir']).resolve()
    run = (root / task['run_id']).resolve()
    if run.parent != root:
        raise ValueError('Invalid run directory')
    entry = checkpoint_artifact(case, kind)
    if entry:
        path = (root / entry['path']).resolve()
        if path.parent == run and path.is_file():
            return path
    raise ValueError('Missing CASSCF artifact')


def _snapshot(case):
    from pyscf import gto

    task = case['task_report']
    results = task['structured_results']
    cas = results['cas_result']
    if task['execution_status'] != 'succeeded' or not results['converged'] or cas['solver'] != 'fci':
        raise ValueError('No converged FCI-CASSCF result')
    manifest = _artifact(case, 'casscf_orbital_manifest')
    coefficients = _artifact(case, 'casscf_optimized_orbitals')
    context = json.loads(manifest.read_text(encoding='utf-8'))['orbital_context']
    if (not context['source_converged'] or context['orbital_file']['relative_path'] != coefficients.name
            or cas['spin_state']['status'] == 'mismatch'):
        raise ValueError('Inconsistent CASSCF evidence')
    ncore, ncas = int(context['ncore']), int(context['ncas'])
    active = slice(ncore, ncore + ncas)
    # Rebuild the AO metric from the saved coordinates and numerical basis.
    # This needs neither the original scratch directory nor a new SCF run.
    raw = json.loads(context['molecule'])
    signature = context['molecular_basis_signature']
    sector = cas['state_sector']
    mol = gto.M(atom=raw['_atom'], basis=raw['_basis'], unit='Bohr', ecp=raw.get('_ecp') or {},
                charge=int(raw.get('charge', 0)), spin=int(sector['spin_2s']),
                cart=signature['cartesian_gaussians'], parse_arg=False, verbose=0)
    mo = np.load(coefficients, allow_pickle=False, mmap_mode='r')
    nao = mol.nao_nr()
    if (mo.shape != (nao, nao) or ncore < 0 or ncas <= 0 or active.stop > nao
            or ncas != cas['ncas'] or not np.isfinite(mo).all()
            or not np.allclose(np.linalg.multi_dot((mo.T, mol.intor_symmetric('int1e_ovlp'), mo)),
                               np.eye(nao), atol=1.e-7, rtol=0)):
        raise ValueError('Inconsistent orbital basis')
    occupations = np.asarray(cas.get('natural_occupations'), dtype=float)
    if occupations.shape == (nao,):
        occupations = occupations[active]
    if occupations.shape != (ncas,) or not np.isfinite(occupations).all():
        occupations = None
    contract = (signature, ncore, ncas, cas['nelecas'], mol.charge, mol.spin,
                cas['spin_state']['target_total_spin'], cas.get('state_average_weights'),
                context.get('frozen_orbital_indices'))
    return contract, mol, mo, active, occupations


def _projection_weights(projected, active):
    """Separate loss from moving the AO basis from loss inside the active space."""
    # A thin SVD spans the projected orbitals regardless of signs, ordering or
    # rotations within either subspace. Squared singular values measure weight.
    if not np.isfinite(projected).all():
        raise ValueError('Nonfinite cross-geometry projection')
    basis, values, _ = np.linalg.svd(projected, full_matrices=False)
    retained = np.linalg.svd(basis[active, :], compute_uv=False)
    return min(1.0, float(values[-1] ** 2)), min(1.0, float(retained[-1] ** 2))


def compare_active_spaces(left, right):
    """Return evidence only. No point is replaced or recomputed here."""
    try:
        from pyscf import gto

        one, mol_a, a, active, occ_a = _snapshot(left)
        two, mol_b, b, _, occ_b = _snapshot(right)
        if one != two:
            return {'status': 'incompatible'}
        cross = gto.intor_cross('int1e_ovlp', mol_a, mol_b)
        coverage_ab, weight_ab = _projection_weights(np.linalg.multi_dot((b.T, cross.T, a[:, active])), active)
        coverage_ba, weight_ba = _projection_weights(np.linalg.multi_dot((a.T, cross, b[:, active])), active)
    except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError,
            IndexError, RuntimeError, EOFError, np.linalg.LinAlgError):
        return {'status': 'unavailable'}
    coverage = min(coverage_ab, coverage_ba)
    status = 'consistent'
    if coverage < _WEIGHT_FLOOR:
        status = 'insufficient_ao_overlap'
    elif max(weight_ab, weight_ba) < _WEIGHT_FLOOR:
        status = 'review_required'
    elif min(weight_ab, weight_ba) < _WEIGHT_FLOOR:
        status = 'asymmetric_projection'
    return {
        'status': status,
        'minimum_ao_weight': coverage,
        'left_to_right_minimum_active_weight': weight_ab,
        'right_to_left_minimum_active_weight': weight_ba,
        'minimum_projected_weight': _WEIGHT_FLOOR,
        'max_natural_occupation_change': (
            float(np.max(np.abs(np.sort(occ_a) - np.sort(occ_b))))
            if occ_a is not None and occ_b is not None else None
        ),
    }
