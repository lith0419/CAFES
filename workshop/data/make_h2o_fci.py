"""Calculate the exact (FCI/6-31G, all electrons) H2O surface used in notebook 03.

    OMP_NUM_THREADS=1 python make_h2o_fci.py --workers 8

Writes h2o_fci_631g.csv: singlet ground state, H-O-H angle 104.5 degrees, both
O-H distances in angstrom, energy in hartree. The surface is symmetric, so only
r1 <= r2 is calculated. Rows with kind=test lie off the grid; they measure the
interpolation error and must not be used to build the interpolation. Rows with
kind=beyond stretch one bond further than the grid. One point
takes 5-20 s and about 1 GB of memory.
"""

from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

GRID = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40, 1.50,
        1.60, 1.70, 1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40]
TEST = [(0.87, 0.87), (0.97, 0.97), (0.98, 1.25), (0.92, 1.55), (1.25, 1.25), (1.03, 2.05),
        (1.35, 1.75), (1.45, 2.25), (1.65, 1.65), (1.85, 2.15), (0.83, 2.35), (2.25, 2.35)]
BEYOND = [(1.0, 3.0), (1.0, 3.5)]


def exact_energy(job: tuple[str, float, float]) -> tuple:
    import numpy as np
    from pyscf import ao2mo, fci, gto, mcscf, scf

    kind, r1, r2 = job
    mol = gto.M(atom=f'O 0 0 0; H 0 {0.7907*r1} {0.6122*r1}; H 0 {-0.7907*r2} {0.6122*r2}', basis='6-31g', verbose=0)
    n, size = mol.nao, fci.cistring.num_strings(mol.nao, 5)
    # FCI does not depend on the orbitals, but its iterations do. Start from the
    # natural orbitals and the wavefunction of FCI with a frozen O 1s core.
    frozen = mcscf.CASCI(scf.RHF(mol).run(), n - 1, 8)
    frozen.natorb = True
    frozen.fix_spin_(ss=0)
    frozen.fcisolver.conv_tol, frozen.fcisolver.max_cycle, frozen.fcisolver.max_space = 1e-10, 300, 30
    frozen.kernel()
    with_core = fci.cistring.strs2addr(n, 5, (fci.cistring.make_strings(range(n - 1), 4) << 1) | 1)
    guess = np.zeros((size, size))
    guess[np.ix_(with_core, with_core)] = frozen.ci

    orbitals = frozen.mo_coeff
    h1 = orbitals.T @ frozen.get_hcore() @ orbitals
    h2 = ao2mo.kernel(mol, orbitals)
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0)
    solver.conv_tol, solver.max_cycle, solver.max_space = 1e-9, 100, 14
    hamiltonian = fci.direct_spin1.absorb_h1e(h1, h2, n, mol.nelec, 0.5)
    vector = guess
    for _ in range(5):  # A small energy change alone does not show convergence; the residual does.
        energy, vector = solver.kernel(h1, h2, n, mol.nelec, ci0=vector, ecore=mol.energy_nuc())
        image = fci.direct_spin1.contract_2e(hamiltonian, vector, n, mol.nelec)
        residual = np.linalg.norm(image - np.vdot(vector, image) * vector)
        spin = abs(fci.spin_square(vector, n, mol.nelec)[0])
        if solver.converged and residual < 1e-4 and spin < 1e-6:
            break
    else:
        raise RuntimeError(f'FCI failed at r1, r2 = {r1}, {r2}: residual {residual:.1e}, S^2 {spin:.1e}')
    return kind, r1, r2, f'{energy:.8f}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    arguments = parser.parse_args()
    jobs = [('grid', a, b) for a in GRID for b in GRID if a <= b] + [('test', a, b) for a, b in TEST]
    jobs += [('beyond', a, b) for a, b in BEYOND]
    rows = []
    with Pool(arguments.workers) as pool:
        for row in pool.imap_unordered(exact_energy, jobs):
            rows.append(row)
            print(f'{len(rows)}/{len(jobs)}', *row, flush=True)
    with (Path(__file__).parent / 'h2o_fci_631g.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('kind', 'r1', 'r2', 'energy'))
        writer.writerows(sorted(rows))


if __name__ == '__main__':
    main()
