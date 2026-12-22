"""Orbital-only CASSCF continuation with the PySCF FCI solver.

Symmetric H2O stretching in cc-pVDZ with CAS(6e,5o) has two stationary CASSCF
points near 2.1 R_e: a minimum with O 2s (2a1) active and a saddle point with
the out-of-plane lone pair 1b1 active. RHF MOs 2-6 lead to the saddle point
first; orbitals continued from a neighbouring geometry start at the minimum.
"""
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from pyscf import gto, lib, scf

from computational_study_agent.adaptive.path_diagnostics import analyze_scan_path
from pyscf_agent.backend.correlation.cas_execution import check_continued_orbital_guess, run_cas_method
from pyscf_agent.backend.result_artifacts import CASSCF_ORBITAL_RESTART_KIND, _write_casscf_orbital_restart
from pyscf_agent.contracts import ActiveSpaceSpec
from pyscf_agent.providers import close_temporary_scf_checkpoint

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
        with unittest.mock.patch(
                'pyscf_agent.backend.correlation.casscf_stability.follow_casscf_instabilities',
                return_value={'status': 'not_evaluated'}):
            cls.other_space = _cas(_water(2.1), [2, 3, 4, 5, 6])  # stays at the 1b1 saddle point

    def _case(self, root, case_id, factor, result, *, retried=False):
        state = {'work_dir': root, 'run_id': case_id, 'execution_status': 'succeeded',
                 'structured_results': {'converged': result['converged'], 'cas_result': result}}
        orbitals = result['_transient_casscf_orbitals']
        if retried:
            _write_casscf_orbital_restart(state, dict(orbitals, converged=False), spin_state=result['spin_state'])
            state['retry_count'] = 1
        _write_casscf_orbital_restart(state, orbitals, spin_state=result['spin_state'])
        return {'case_id': case_id, 'variables': {'stretch': factor}, 'task_report': state}

    def _manifest(self, root):
        state = self._case(root, 'source-run', 2.0, self.source)['task_report']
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
        self.assertEqual(continued['orbital_optimization']['stability']['followed_saddle_points'], [])
        self.assertAlmostEqual(continued['energy'], self.default_target['energy'], places=6)
        # The 1b1 saddle point lies about 0.8 mEh higher.
        self.assertLess(continued['energy'], self.other_space['energy'] - 5e-4)
        self.assertEqual(self.default_target['initial_orbital_guess'], 'canonical_orbitals')

    def test_short_path_detects_a_different_active_space_despite_matching_spin(self):
        with tempfile.TemporaryDirectory() as root:
            # The second attempt converged. Its manifest and coefficients must be read together.
            cases = [self._case(root, 'left', 2.0, self.source, retried=True),
                     self._case(root, 'right', 2.1, self.other_space)]
            rows = [{'case_id': case['case_id'], **case['variables'], 'method': 'casscf',
                     'status': 'succeeded', 'energy': case['task_report']['structured_results']['cas_result']['energy']}
                    for case in cases]
            report = {'cases': cases, 'comparison_table': rows}
            result = analyze_scan_path(report)
            self.assertEqual(result['status'], 'review_required')
            self.assertEqual(result['anomalies'][0]['kind'], 'active_space_continuity_risk')
            self.assertEqual(result['anomalies'][0]['target_case_ids'], ['left', 'right'])
            # A missing orbital file cannot justify either a jump or a clean bill of health.
            cases[1]['task_report']['artifacts'] = []
            self.assertEqual(analyze_scan_path(report)['status'], 'not_applicable')

    def test_fci_orbital_restart_requires_restricted_casscf(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = self._manifest(root)
            mol = _water(2.1)
            mf = scf.RHF(mol).run(conv_tol=1e-11)
            with self.assertRaisesRegex(ValueError, 'restricted/ROHF CASSCF'):
                run_cas_method(mf, mol, 'casci', ActiveSpaceSpec(ncas=5, nelecas=6), max_cycle=50,
                               solver_options={'orbital_restart_manifest': manifest})


def _nitrogen(distance):
    return gto.M(atom=f'N 0 0 0; N 0 0 {distance}', basis='6-31g', verbose=0)


def _n2_cas(mol, solver_options=None):
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    return mf, run_cas_method(mf, mol, 'casscf', ActiveSpaceSpec(ncas=6, nelecas=6, orbital_indices=list(range(4, 10))),
                              max_cycle=200, solver_options=solver_options)


class StretchedN2ContinuationTests(unittest.TestCase):
    """N2 6-31G CAS(6e,6o), 2.2 -> 2.4 Angstrom.

    Projecting the converged 2.2 A orbitals in real space onto the displaced
    AO basis destroys the 1s core of the moved atom (CASCI guess ~13 Eh too
    high) and CASSCF then stops in a local solution ~0.14 Eh above the true
    one while reporting convergence. Carrying the AO coefficients with the
    nuclei reproduces the cold-start CASSCF energy.
    """

    @classmethod
    def setUpClass(cls):
        lib.num_threads(1)
        cls.source_mol = _nitrogen(2.2)
        cls.target_mol = _nitrogen(2.4)
        _, cls.source = _n2_cas(cls.source_mol)
        cls.target_mf, cls.cold = _n2_cas(cls.target_mol)
        # The class keeps this SCF until exit; close its PySCF scratch file with the class.
        cls.addClassCleanup(close_temporary_scf_checkpoint, cls.target_mf)

    def test_continued_orbitals_reach_the_cold_start_solution(self):
        with tempfile.TemporaryDirectory() as root:
            state = {'work_dir': root, 'run_id': 'n2-2.2', 'execution_status': 'succeeded',
                     'structured_results': {'converged': True, 'cas_result': self.source}}
            _write_casscf_orbital_restart(state, self.source['_transient_casscf_orbitals'],
                                          spin_state=self.source['spin_state'])
            manifest = next(item['path'] for item in state['artifacts']
                            if item.get('kind') == CASSCF_ORBITAL_RESTART_KIND)
            _, continued = _n2_cas(self.target_mol, {'orbital_restart_manifest': manifest})
        self.assertTrue(continued['converged'] and self.cold['converged'])
        self.assertEqual(continued['initial_orbital_guess'], 'orbital_restart_manifest')
        projection = continued['orbital_restart']['orbital_projection']
        self.assertEqual(projection['geometry_transfer'], 'ao_coefficients_follow_nuclei')
        check = continued['orbital_restart']['initial_guess_check']
        self.assertTrue(check['passed'])
        self.assertLess(check['guess_minus_reference'], -0.5)
        self.assertAlmostEqual(continued['energy'], self.cold['energy'], places=6)

    def test_real_space_projected_guess_is_rejected(self):
        source = np.asarray(self.source['_transient_casscf_orbitals']['mo_coeff'])
        projected = scf.addons.project_mo_nr2nr(self.source_mol, source, self.target_mol)
        overlap = self.target_mol.intor_symmetric('int1e_ovlp')
        guess, previous = projected.copy(), np.empty((projected.shape[0], 0))
        for columns in (range(4), range(4, 10), range(10, projected.shape[1])):
            block = projected[:, list(columns)]
            block = block - previous @ (previous.T @ overlap @ block)
            values, vectors = np.linalg.eigh(block.T @ overlap @ block)
            block = block @ ((vectors * values**-.5) @ vectors.T)
            guess[:, list(columns)] = block
            previous = np.column_stack((previous, block))
        with self.assertRaisesRegex(ValueError, 'above the target SCF'):
            check_continued_orbital_guess(self.target_mf, guess, 6, 6)


if __name__ == '__main__':
    unittest.main()
