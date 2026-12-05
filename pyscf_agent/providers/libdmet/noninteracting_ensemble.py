"""Restricted fixed-particle ground-state ensemble for a one-body impurity."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import eigh


class RestrictedNoninteractingEnsemble:
    """Average determinants over exactly degenerate Fermi-shell occupations."""

    def __init__(self, impurity_orbital_count: int):
        self.impurity_orbital_count = impurity_orbital_count
        self.onepdm: Any = None
        self.twopdm: Any = None
        self.energy: float | None = None
        self.shell_size = 0
        self.shell_electrons_per_spin = 0

    def run(self, hamiltonian: Any, nelec: int, **_solver_args: Any) -> tuple[Any, float]:
        if nelec % 2 or not 0 <= nelec <= 2 * hamiltonian.norb:
            raise ValueError('Restricted ensemble needs an even electron count within the embedding capacity')
        energies, coefficients = eigh(hamiltonian.H1['cd'][0], hamiltonian.ovlp)
        occupied_per_spin = nelec // 2
        occupied = np.arange(energies.size) < occupied_per_spin
        frontier = np.zeros_like(occupied)
        if 0 < occupied_per_spin < energies.size:
            # Roundoff in the bath projection can split an exactly degenerate shell.
            tolerance = np.finfo(energies.dtype).eps * energies.size * max(1.0, np.max(np.abs(energies)))
            fermi_energy = energies[occupied_per_spin - 1]
            frontier = np.abs(energies - fermi_energy) <= tolerance
        self.shell_size = int(np.count_nonzero(frontier))
        self.shell_electrons_per_spin = int(np.count_nonzero(occupied & frontier))
        occupation = occupied.astype(float)
        if self.shell_size:
            occupation[frontier] = self.shell_electrons_per_spin / self.shell_size
        density = (coefficients * occupation) @ coefficients.conj().T
        self.onepdm = density[None]

        local = slice(self.impurity_orbital_count)
        local_density = density[local, local]
        opposite_spin = np.einsum('qp,sr->pqrs', local_density, local_density)
        same_spin = opposite_spin - np.einsum('sp,qr->pqrs', local_density, local_density)
        if 0 < self.shell_electrons_per_spin < self.shell_size:
            count, width = self.shell_electrons_per_spin, self.shell_size
            # Each spin independently occupies exactly count of width orbitals.
            pair_covariance = count * (count - 1) / (width * (width - 1)) - (count / width) ** 2
            local_frontier = coefficients[local, frontier]
            projector = local_frontier @ local_frontier.conj().T
            same_spin += pair_covariance * (
                np.einsum('qp,sr->pqrs', projector, projector)
                - np.einsum('sp,qr->pqrs', projector, projector)
            )
        self.twopdm = np.stack((same_spin, same_spin, opposite_spin))
        self.energy = self.run_dmet_ham(hamiltonian)
        return self.onepdm, self.energy

    def run_dmet_ham(self, hamiltonian: Any, **_kwargs: Any) -> float:
        if not hamiltonian.restricted or np.any(hamiltonian.H2['ccdd']):
            raise ValueError('Restricted ensemble requires a noninteracting impurity Hamiltonian')
        energy = 2 * np.einsum('pq,qp', hamiltonian.H1['cd'][0], self.onepdm[0])
        return float(np.real(hamiltonian.H0 + energy))

    def summary(self) -> dict[str, Any]:
        return {
            'solver': 'fci',
            'implementation': 'exact_noninteracting_ground_state_ensemble',
            'converged': self.energy is not None,
            'energy': self.energy,
            'shell_size': self.shell_size,
            'shell_electrons_per_spin': self.shell_electrons_per_spin,
        }
