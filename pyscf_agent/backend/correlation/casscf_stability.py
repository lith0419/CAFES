"""Leave CASSCF saddle points after the orbital optimization.

The CASSCF optimizer stops where the gradient vanishes. That point can be a
saddle: for example, orbitals of different symmetry do not mix in the gradient,
so the choice of which nearly inactive orbital is active is never tested.
Numerical noise then decides whether a calculation stays there or moves on, and
equivalent geometries can end in different solutions. The lowest eigenvalue of
the coupled orbital-CI Hessian tells the two cases apart.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .casscf_space import run_casscf_kernel

# Same bound as the PySCF internal SCF stability analysis.
UNSTABLE_EIGENVALUE = -1.0e-5
MINIMUM_ENERGY_DECREASE = 1.0e-8
MAX_FOLLOWED_INSTABILITIES = 5
# Largest orbital rotation of a trial step, in radians.
_TRIAL_ROTATIONS = (0.4, 0.2, 0.1, 0.05)


def lowest_casscf_curvature(mc: Any) -> Tuple[float, Any]:
    """Return the lowest orbital-CI Hessian eigenvalue and its orbital rotation."""
    import numpy as np
    from pyscf import lib
    from pyscf.mcscf import newton_casscf

    mo = mc.mo_coeff
    _, _, h_op, hdiag = newton_casscf.gen_g_hop(mc, mo, mc.ci, mc.ao2mo(mo))
    ngorb = int(np.count_nonzero(mc.uniq_var_indices(mo.shape[1], mc.ncore, mc.ncas, mc.frozen)))
    if ngorb == 0:
        return 0.0, np.zeros(0)
    ci = np.asarray(mc.ci).ravel()
    ci = ci / np.linalg.norm(ci)

    def without_state(vector):
        # Scaling the CI vector is not a change of the state; it would only
        # add an eigenvalue of zero.
        projected = np.array(vector, dtype=float)
        projected[ngorb:] -= ci * ci.dot(projected[ngorb:])
        return projected

    def apply_hessian(vectors):
        products = []
        for vector in vectors:
            product = without_state(h_op(without_state(vector)))
            product[ngorb:] += ci * ci.dot(vector[ngorb:])
            products.append(product)
        return products

    def precondition(residual, eigenvalue, *_):
        denominator = hdiag - eigenvalue
        denominator[abs(denominator) < 1.0e-8] = 1.0e-8
        return residual / denominator

    # The softest single rotations find the usual instabilities quickly. A
    # fixed generic vector also reaches every symmetry block.
    guesses = []
    for index in np.argsort(hdiag[:ngorb], kind='stable')[:3]:
        guess = np.zeros(hdiag.size)
        guess[index] = 1.0
        guesses.append(guess)
    generic = np.random.default_rng(0).standard_normal(hdiag.size) / np.maximum(abs(hdiag), 0.1)
    guesses.append(without_state(generic / np.linalg.norm(generic)))
    _, values, vectors = lib.davidson1(
        apply_hessian, guesses, precondition, tol=1.0e-8, max_cycle=60, max_space=30, nroots=1, verbose=0,
    )
    rotation = np.asarray(vectors[0])[:ngorb]
    largest = int(np.argmax(abs(rotation)))
    return float(values[0]), rotation * (np.sign(rotation[largest]) or 1.0)


def _lower_energy_orbitals(mc: Any, rotation: Any) -> Optional[Any]:
    """Return orbitals displaced along the negative curvature, if the energy drops."""
    import numpy as np

    size = float(np.max(np.abs(rotation), initial=0.0))
    if size < 1.0e-12:
        return None
    reference = float(mc.e_tot)
    for angle in _TRIAL_ROTATIONS:
        trial = mc.mo_coeff @ mc.update_rotate_matrix(rotation * (angle / size))
        if float(mc.casci(trial, mc.ci, mc.ao2mo(trial))[0]) < reference - MINIMUM_ENERGY_DECREASE:
            return trial
    return None


def follow_casscf_instabilities(mc: Any) -> Dict[str, Any]:
    """Reoptimize a state-specific FCI-CASSCF result until it is a local minimum.

    The optimizer object keeps the final solution. Only the energy decides: no
    orbital type is preferred, and a stable result is left unchanged.
    """
    followed = []
    while True:
        eigenvalue, rotation = lowest_casscf_curvature(mc)
        stable = eigenvalue >= UNSTABLE_EIGENVALUE
        if stable or len(followed) == MAX_FOLLOWED_INSTABILITIES:
            break
        start = _lower_energy_orbitals(mc, rotation)
        if start is None:
            break
        step = {'energy': float(mc.e_tot), 'converged': bool(mc.converged), 'lowest_eigenvalue': eigenvalue}
        run_casscf_kernel(mc, start)
        followed.append(step)
        if not mc.converged:
            return {
                'status': 'not_converged', 'followed_saddle_points': followed,
                'reason': 'The optimization that left the saddle point did not converge.',
            }
    return {
        'status': 'minimum' if stable else 'saddle_point',
        'lowest_eigenvalue': eigenvalue,
        'instability_threshold': UNSTABLE_EIGENVALUE,
        'followed_saddle_points': followed,
    }
