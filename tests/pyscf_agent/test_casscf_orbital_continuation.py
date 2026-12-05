"""Orbital-only CASSCF continuation with the PySCF FCI solver.

Symmetric H2O stretching in cc-pVDZ with CAS(6e,5o) has two C2v CASSCF minima
near 2.1 R_e: one with the out-of-plane lone pair 1b1 active, one with O 2s
(2a1) active. Starting from RHF MOs 2-6 gives the 1b1 solution; continuing the
2a1 solution from a neighbouring geometry must stay on it.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pyscf import gto, lib, scf

from pyscf_agent.backend.correlation.cas_execution import run_cas_method
from pyscf_agent.backend.result_artifacts import CASSCF_ORBITAL_RESTART_KIND, _write_casscf_orbital_restart
from pyscf_agent.contracts import ActiveSpaceSpec

R0 = 0.9572
ANGLE = np.radians(104.52)


def _water(factor):
    r = factor * R0
    y, z = r * np.sin(ANGLE / 2), r * np.cos(ANGLE / 2)
    return gto.M(atom=f'O 0 0 0; H 0 {y:.8f} {z:.8f}; H 0 {-y:.8f} {z:.8f}',
                 basis='cc-pvdz', verbose=0)


def _cas(mol, indices, solver_options=None):
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    return run_cas_method(mf, mol, 'casscf', ActiveSpaceSpec(ncas=5, nelecas=6, orbital_indices=list(indices)),
                          max_cycle=200, solver_options=solver_options)


class CasscfOrbitalContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib.num_threads(1)
        cls.source = _cas(_water(2.0), [1, 3, 4, 5, 6])  # 2a1 active, 1b1 inactive
        cls.default_target = _cas(_water(2.1), [2, 3, 4, 5, 6])  # RHF MOs 2-6: 1b1 active

    def _manifest(self, root):
        state = {'work_dir': root, 'run_id': 'source-run'}
        _write_casscf_orbital_restart(state, self.source['_transient_casscf_orbitals'])
        refs = [item for item in state.get('artifacts') or [] if item.get('kind') == CASSCF_ORBITAL_RESTART_KIND]
        self.assertEqual(len(refs), 1)
        return refs[0]['path']

    def test_fci_casscf_exposes_converged_orbitals(self):
        orbitals = self.source['_transient_casscf_orbitals']
        self.assertTrue(orbitals['converged'])
        self.assertEqual((orbitals['ncore'], orbitals['ncas']), (2, 5))
        self.assertEqual(np.asarray(orbitals['mo_coeff']).shape, (24, 24))

    def test_neighbour_orbitals_keep_the_scan_on_one_solution(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = self._manifest(root)
            self.assertTrue(Path(manifest).is_file())
            continued = _cas(_water(2.1), [2, 3, 4, 5, 6], {
                'orbital_restart_manifest': manifest,
                'orbital_restart_provenance': {'source_case_id': 'case-0013'},
            })
        self.assertTrue(continued['converged'])
        self.assertEqual(continued['initial_orbital_guess'], 'orbital_restart_manifest')
        self.assertFalse(continued['orbital_restart']['same_geometry'])
        self.assertEqual(continued['orbital_restart_provenance'], {'source_case_id': 'case-0013'})
        # The continued 2a1 solution lies about 0.8 mEh below the RHF-started 1b1 one.
        self.assertLess(continued['energy'], self.default_target['energy'] - 5e-4)
        self.assertEqual(self.default_target['initial_orbital_guess'], 'canonical_orbitals')

    def test_fci_orbital_restart_requires_restricted_casscf(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = self._manifest(root)
            mol = _water(2.1)
            mf = scf.RHF(mol).run(conv_tol=1e-11)
            with self.assertRaisesRegex(ValueError, 'restricted/ROHF CASSCF'):
                run_cas_method(mf, mol, 'casci', ActiveSpaceSpec(ncas=5, nelecas=6), max_cycle=50,
                               solver_options={'orbital_restart_manifest': manifest})


if __name__ == '__main__':
    unittest.main()
