"""Density-density interactions in libDMET's relative-cell representation."""

import numpy as np


def nearest_veff(lattice, eri, density_k, *, restricted=False):
    """Physical HF potential; density_k is spin-summed for restricted runs."""
    from libdmet.routine.pbc_helper import get_jk_from_eri_nearest

    vj, vk = get_jk_from_eri_nearest(eri, density_k, lattice)
    return vj - 0.5 * vk if restricted else vj.sum(axis=0)[None] - vk


def transform_density_density(lattice, basis):
    """Project U+V without ever allocating a full-lattice four-index tensor.

    The interaction is W[I,J] = (II|JJ). Pair products of embedding orbitals
    contract with this sparse matrix, giving aa, bb, ab in libDMET order.
    """
    from scipy.sparse import csr_matrix

    eri = lattice.getH2(compact=False, kspace=False)
    ncell, nlo = lattice.ncells, lattice.nscsites
    idx = np.arange(nlo)
    stripe = eri[:, idx[:, None], idx[:, None], idx, idx]
    if np.count_nonzero(eri) != np.count_nonzero(stripe):
        raise ValueError(
            'Translated U+V projection requires density-density interactions'
        )
    interaction = csr_matrix(lattice.expand(stripe))
    spin, _, _, neo = basis.shape
    flat = basis.reshape(spin, ncell * nlo, neo)
    if np.max(np.abs(flat.imag)) > 1e-10:
        raise ValueError('Translated U+V projection requires real real-space orbitals')
    flat = flat.real
    pairs = [np.einsum('xi,xj->xij', c, c).reshape(ncell * nlo, neo**2) for c in flat]
    channels = [(0, 0)] if spin == 1 else [(0, 0), (1, 1), (0, 1)]
    return np.asarray(
        [
            (pairs[a].T @ (interaction @ pairs[b])).reshape((neo,) * 4)
            for a, b in channels
        ]
    )
