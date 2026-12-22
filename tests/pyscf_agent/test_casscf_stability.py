"""CASSCF results must be local minima, not saddle points of the orbital optimization."""
import unittest

import numpy as np
from pyscf import gto, lib, mcscf, scf
from pyscf.mcscf import newton_casscf

from pyscf_agent.backend.correlation.active_space import _chemical_valence_candidate
from pyscf_agent.backend.correlation.cas_execution import run_cas_method
from pyscf_agent.backend.correlation.casscf_stability import follow_casscf_instabilities, lowest_casscf_curvature
from pyscf_agent.contracts import ActiveSpaceSpec


def _water(left, right):
    return gto.M(atom=f'O 0 0 0; H 0 {.7907 * left} {.6122 * left}; H 0 {-.7907 * right} {.6122 * right}',
                 basis='6-31g', verbose=0)


class CasscfStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib.num_threads(1)

    def _saddle(self):
        # The RHF orbitals 2-6 contain the out-of-plane lone pair. Keeping the
        # two symmetry blocks apart holds the optimization on the saddle point.
        mf = scf.RHF(_water(1.5, 1.9)).run(conv_tol=1e-11)
        out_of_plane = [i for i, label in enumerate(mf.mol.ao_labels()) if 'px' in label]
        mc = mcscf.CASSCF(mf, 5, 6)
        mc.extrasym = (np.linalg.norm(mf.mo_coeff[out_of_plane], axis=0) > 0.1).astype(int)
        mc.kernel()
        mc.extrasym = None
        self.assertTrue(mc.converged)
        return mc

    def test_saddle_point_is_detected_and_left(self):
        mc = self._saddle()
        saddle_energy = mc.e_tot
        _, _, h_op, hdiag = newton_casscf.gen_g_hop(mc, mc.mo_coeff, mc.ci, mc.ao2mo(mc.mo_coeff))
        hessian = np.array([h_op(vector) for vector in np.eye(hdiag.size)])
        exact = np.linalg.eigvalsh((hessian + hessian.T) / 2)[0]
        self.assertLess(exact, -1e-3)
        self.assertAlmostEqual(lowest_casscf_curvature(mc)[0], exact, places=6)

        summary = follow_casscf_instabilities(mc)

        self.assertEqual(summary['status'], 'minimum')
        self.assertAlmostEqual(summary['followed_saddle_points'][0]['energy'], saddle_energy, places=10)
        self.assertLess(mc.e_tot, saddle_energy - 1e-3)

    def test_mirror_equivalent_geometries_give_the_same_solution(self):
        energies = []
        for left, right in ((1.5, 1.9), (1.9, 1.5)):
            mf = scf.RHF(_water(left, right)).run()
            result = run_cas_method(mf, mf.mol, 'casscf', ActiveSpaceSpec(
                ncas=5, nelecas=6, orbital_indices=[2, 3, 4, 5, 6]), 100)
            self.assertTrue(result['converged'])
            self.assertEqual(result['orbital_optimization']['stability']['status'], 'minimum')
            energies.append(result['energy'])
        self.assertAlmostEqual(*energies, places=6)

    def test_compaction_keeps_the_bonding_sigma_orbital_of_stretched_n2(self):
        mol = gto.M(atom='N 0 0 0; N 0 0 1.5', basis='6-31g', verbose=0)
        mf = scf.UHF(mol).run()
        mf.run(mf.make_rdm1(mf.stability()[0], mf.mo_occ))
        candidate = _chemical_valence_candidate(mf, mol, ActiveSpaceSpec(), {})
        self.assertEqual((candidate['ncas'], candidate['estimated_nelecas']), (6, 6))
        self.assertEqual(candidate['projection_compaction']['status'], 'applied')
        start = candidate['avas_parameters']['active_column_start']
        active = np.asarray(candidate['initial_mo_coeff'])[:, start:start + 6]
        n_2s = mol.search_ao_label('N 2s')
        share = np.einsum('pi,pi->i', active[n_2s], (mf.get_ovlp() @ active)[n_2s])
        self.assertLess(share.max(), 0.2)


if __name__ == '__main__':
    unittest.main()
