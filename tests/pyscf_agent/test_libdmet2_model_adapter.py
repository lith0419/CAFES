from __future__ import annotations

import copy
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
from pyscf_agent.providers.libdmet2.model_adapter import (
    _AuditedModelFCI, _AuditedModelSolver, _audit_basis, _embedding_sector, _iteration_records, _max_spin_bath,
    _mix_parameters, _spin_density, run_model_dmet,
    create_model_impurity_solver, get_beta_policy,
)
from pyscf_agent.providers.libdmet2.model_contracts import validate_model_dmet_request
from pyscf_agent.result_quality import evaluate_quality_checks
from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec, _ring_spec


def _case(shape=(2, 2), *, u=2., v=.4, seed='af', max_iterations=3):
    spec = _periodic_honeycomb_spec(*shape)
    for site in spec['sites']:
        site['U'] = u
    for bond in spec['bonds']:
        bond['V'] = bond['effective_V'] = v
    options = {'impurity_solver': 'fci', 'reference': 'unrestricted',
               'execution_mode': 'translational', 'impurity_shape': [1, 2],
               'interacting_bath': False, 'bath_spin_dimension_policy': 'max',
               'impurity_solver_options': {'beta': 1000., 'smearing': True},
               'reference_density_guess': seed, 'reference_density_bias': .2,
               'max_iterations': max_iterations, 'correlation_potential_mixing': .2,
               'diis_enabled': True, 'diis_start': 4, 'diis_space': 4,
               'solver_max_memory_mb': 1000, 'solver_max_cycle': 200}
    errors, configuration = validate_model_dmet_request(spec, options)
    if errors:
        raise AssertionError(errors)
    return spec, configuration


class ModelDriverEvidenceTests(unittest.TestCase):
    def test_solver_beta_policies_preserve_legacy_zero_temperature_defaults(self):
        self.assertEqual(get_beta_policy({'impurity_solver': 'fci', 'impurity_solver_options': {}}),
                         {'lattice': math.inf, 'fit': 1000., 'impurity': math.inf})
        self.assertEqual(get_beta_policy({'impurity_solver': 'ccsd', 'impurity_solver_options': {}}),
                         {'lattice': 1000., 'fit': 1000., 'impurity': 1000.})
        self.assertEqual(get_beta_policy({'impurity_solver': 'ccsd', 'impurity_solver_options': {'smearing': False}}),
                         {'lattice': math.inf, 'fit': math.inf, 'impurity': math.inf})

    def test_impurity_scratch_identifier_cannot_escape_attempt_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for identifier in ('../outside', '/absolute', 'nested/file', ''):
                with self.subTest(identifier=identifier), self.assertRaisesRegex(ValueError, 'identifier'):
                    create_model_impurity_solver({}, output=io.StringIO(),
                        scratch_directory=directory, fragment_id=identifier)
    def test_unrestricted_trace_is_not_spin_traced_or_doubled(self):
        rho = np.array([np.diag([.9, .1]), np.diag([.25, .75])])
        evidence = _spin_density(rho, populations=[1, 1])
        self.assertEqual(evidence['spin_electron_counts'], [1., 1.])
        self.assertEqual(evidence['electron_count'], 2.)
        with self.assertRaisesRegex(ValueError, 'sector'):
            _spin_density(rho, populations=[2, 2])
        with self.assertRaisesRegex(ValueError, 'shape'):
            _spin_density(rho.sum(axis=0))

    def test_outer_mixing_applies_after_diis(self):
        configuration = {'diis_enabled': True, 'diis_start': 4, 'correlation_potential_mixing': .2}
        diis = SimpleNamespace(update=mock.Mock(return_value=np.array([10., 20.])),
                               get_num_vec=lambda: 2)
        result, evidence = _mix_parameters(np.array([1., 2.]), np.array([3., 4.]), configuration, 4, diis)
        np.testing.assert_allclose(result, [2.8, 5.6])
        self.assertTrue(evidence['correlation_potential_diis_applied'])
        earlier, _ = _mix_parameters(np.array([1., 2.]), np.array([3., 4.]), configuration, 3, diis)
        np.testing.assert_allclose(earlier, [1.4, 2.4])
        self.assertEqual(diis.update.call_count, 1)

    def test_energy_stopping_measure_is_native_cell_energy(self):
        native = SimpleNamespace(iter_history=[(0, -4., -.02, .5, .0002, .01)])
        records = _iteration_records(native, nimp=4, fit_records=[])
        self.assertEqual(records[0]['energy_change'], -.02)
        self.assertEqual(records[0]['energy_per_cell'], -4.)
        self.assertEqual(records[0]['energy_per_site'], -1.)
        self.assertEqual(records[0]['density_fit_error'], math.sqrt(.5)/2)
        self.assertEqual(records[0]['density_fit_native_objective'], .5)
        restricted = _iteration_records(native, nimp=4, fit_records=[], restricted=True)
        self.assertEqual(restricted[0]['mean_field_rdm1_change_max_abs'], .0001)

    def test_fractional_sector_is_explicit_campaign_policy_without_density_rescaling(self):
        projected = np.array([np.eye(6)*.5, np.eye(6)*.5])
        original = projected.copy()
        number, evidence = _embedding_sector(projected, nimp=2, fractional_count=4)
        self.assertEqual(number, 4)
        self.assertEqual(evidence['projected_electron_count'], 6)
        self.assertEqual(evidence['selection'], 'valence_sector_for_fractional_mean_field')
        np.testing.assert_array_equal(projected, original)
        number, evidence = _embedding_sector(projected, nimp=2, fractional_count=0)
        self.assertEqual(number, 6)
        with self.assertRaisesRegex(ValueError, 'noninteger'):
            _embedding_sector(projected*.99, nimp=2, fractional_count=0)

    def test_max_spin_bath_preserves_fractional_modes_and_completes_other_spin(self):
        full = np.array([np.diag([.5, .5, .2, .8, 0., 1.]),
                         np.diag([.5, .5, .3, 0., 0., 1.])])
        lattice = SimpleNamespace(nlo=2, ncells=3, imp_idx=[0, 1], val_idx=[0, 1],
                                  expand=lambda rho: full)
        basis, evidence = _max_spin_bath(lattice, np.zeros((2, 3, 2, 2)))
        self.assertEqual(evidence['original_bath_counts'], [2, 1])
        self.assertEqual(evidence['common_bath_count'], 2)
        self.assertEqual(basis.shape, (2, 3, 2, 4))
        self.assertLess(_audit_basis(basis, lattice)['orthogonality_max_abs'], 1e-12)
        bad = basis.copy()
        bad[..., -1] = bad[..., -2]
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            _audit_basis(bad, lattice)

    def fake_solver(self, *, scf=True, fci=True, rho=None):
        density = np.array([np.diag([1., 0.]), np.diag([0., 1.])]) if rho is None else rho
        native = SimpleNamespace(scfsolver=SimpleNamespace(mol=SimpleNamespace(stdout=io.StringIO()),
                                 _scf=SimpleNamespace(converged=scf, mo_coeff=np.array([np.eye(2)]*2),
                                                      get_ovlp=lambda: np.eye(2))),
                                 cisolver=SimpleNamespace(converged=fci),
                                 run_dmet_ham=lambda *a, **k: -1.25)
        native.scfsolver.UHF = lambda *a, **k: (-1., density)

        def run(*args, **kwargs):
            native.scfsolver.UHF(*args, **kwargs)
            return density, -1.2

        native.run = run
        return _AuditedModelFCI(native), density

    def test_fci_must_converge_even_when_preliminary_scf_does_not(self):
        for scf, fci, message in [(False, False, 'FCI'), (True, False, 'FCI')]:
            with self.subTest(scf=scf, fci=fci):
                solver, rho = self.fake_solver(scf=scf, fci=fci)
                with self.assertRaisesRegex(RuntimeError, message):
                    solver.run(SimpleNamespace(norb=2, ovlp=np.eye(2)), nelec=2, spin=0, dm0=rho)
                self.assertFalse(solver.calls[-1]['converged'])
                self.assertIn('error', solver.calls[-1])

    def test_fci_accepts_valid_unconverged_scf_orbitals_and_records_warning(self):
        solver, rho = self.fake_solver(scf=False)
        solver.run(SimpleNamespace(norb=2, ovlp=np.eye(2)), nelec=2, spin=0, dm0=rho)
        record = solver.calls[-1]
        self.assertTrue(record['converged'])
        self.assertFalse(record['scf_converged'])
        self.assertFalse(record['scf_required'])
        self.assertIn('continuing full FCI', record['preliminary_scf'][0]['warning'])
        self.assertEqual(solver.run_dmet_ham(None), -1.25)

    def test_fci_rejects_invalid_unconverged_scf_orbitals(self):
        for value in (float('nan'), 2.):
            solver, rho = self.fake_solver(scf=False)
            solver.native.scfsolver._scf.mo_coeff[0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, 'orthonormal'):
                solver.run(SimpleNamespace(norb=2, ovlp=np.eye(2)), nelec=2, spin=0, dm0=rho)

    def test_spin_sector_capacity_and_physical_energy_are_audited(self):
        solver, rho = self.fake_solver()
        with self.assertRaisesRegex(RuntimeError, 'converged FCI'):
            solver.run_dmet_ham(None)
        with self.assertRaisesRegex(ValueError, 'integer spin sector'):
            solver.run(SimpleNamespace(norb=2), nelec=3, spin=0, dm0=rho)
        solver.run(SimpleNamespace(norb=2, ovlp=np.array([np.eye(2), np.eye(2)])), nelec=2, spin=0, dm0=rho)
        self.assertEqual(solver.run_dmet_ham(None), -1.25)
        self.assertTrue(solver.calls[-1]['converged'])
        self.assertEqual(solver.energy_evaluations[-1]['solver_call'], 2)

    def test_ccsd_unshifted_gradient_and_lambda_are_required(self):
        rho = np.array([np.diag([1., 0.]), np.diag([0., 1.])])
        for gradient, lambda_ok, message in ((1., True, 'UHF'), (0., False, 'CCSD')):
            with self.subTest(gradient=gradient, lambda_ok=lambda_ok):
                mf = SimpleNamespace(converged=True, conv_tol=1e-10, conv_tol_grad=1e-5,
                    mo_coeff=np.array([np.eye(2)]*2), mo_occ=np.array([[1, 0]]*2),
                    make_rdm1=lambda: rho, get_grad=lambda *args: np.array([gradient]),
                    get_fock=mock.Mock(return_value=np.zeros((2, 2, 2))))
                native = SimpleNamespace(scfsolver=SimpleNamespace(_scf=mf),
                    cisolver=SimpleNamespace(converged=True, converged_lambda=lambda_ok))
                native.scfsolver.UHF = lambda *args, **kwargs: (-1., rho)

                def run(*args, **kwargs):
                    native.scfsolver.UHF()
                    return rho, -1.

                native.run = run
                solver = _AuditedModelSolver(native, solver_name='ccsd')
                with self.assertRaisesRegex(RuntimeError, message):
                    solver.run(SimpleNamespace(norb=2, ovlp=np.eye(2)), nelec=2, spin=0, dm0=rho)
                self.assertFalse(solver.calls[-1]['converged'])
                self.assertEqual(mf.get_fock.call_args.kwargs['level_shift_factor'], 0)
                self.assertIsNone(mf.get_fock.call_args.kwargs['diis'])


class BathConstructionContractTests(unittest.TestCase):
    def test_default_is_native_and_fixed_svd_is_translational_only(self):
        spec, configuration = _case()
        self.assertEqual(configuration['bath_construction'], 'native')
        options = {'impurity_solver': 'fci', 'execution_mode': 'translational', 'impurity_shape': [1, 2],
                   'interacting_bath': False, 'bath_construction': 'fixed_svd'}
        errors, fixed = validate_model_dmet_request(spec, options)
        self.assertEqual(errors, [])
        self.assertEqual(fixed['bath_construction'], 'fixed_svd')
        errors, _ = validate_model_dmet_request(spec, {**options, 'bath_construction': 'eig'})
        self.assertTrue(any('bath_construction must be native or fixed_svd' in e for e in errors))
        errors, _ = validate_model_dmet_request(spec, {**options, 'interacting_bath': True})
        self.assertTrue(any('Fixed SVD bath requires interacting_bath=false' in e for e in errors))
        finite = {**options, 'execution_mode': 'finite_graph'}
        finite.pop('impurity_shape')
        errors, _ = validate_model_dmet_request(spec, finite)
        self.assertTrue(errors)

    def test_libdmet_provider_rejects_fixed_svd(self):
        from pyscf_agent.providers.libdmet import module
        spec, _ = _case()
        state = {'task_spec': {'model_hamiltonian': {'spec': spec},
                               'solver': {'name': 'dmet', 'options': {'bath_construction': 'fixed_svd'}}}}
        with mock.patch.object(module, 'libdmet_availability', return_value={'available': True}), \
                self.assertRaisesRegex(ValueError, 'libDMET2 translational'):
            module.prepare_dmet_provider(state, SimpleNamespace(configuration=None))

    def test_task_validation_respects_the_selected_bath_provider(self):
        from pyscf_agent.application import CalculationApplicationService

        spec = _ring_spec(6)
        options = {'impurity_shape': [2], 'execution_mode': 'translational',
                   'interacting_bath': False, 'bath_construction': 'fixed_svd'}
        task = {'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
                'solver': {'name': 'dmet', 'options': options}}
        service = CalculationApplicationService()
        validation = service.validate_task_spec({**task, 'embedding': {'provider': 'libdmet'}})
        self.assertFalse(validation['valid'])
        self.assertTrue(any('libDMET2 translational' in item['message'] for item in validation['errors']))
        validation = service.validate_task_spec({**task, 'embedding': {'provider': 'libdmet2'}})
        self.assertTrue(validation['valid'], validation['errors'])

    def test_generated_legacy_dmet_input_rejects_fixed_svd_before_execution(self):
        from pyscf_agent.backend.model_hamiltonian.solver import generate_model_hamiltonian_input_script

        script = generate_model_hamiltonian_input_script(
            _ring_spec(6), solver_name='dmet', embedding_provider='libdmet',
            solver_options={'impurity_shape': [2], 'execution_mode': 'translational',
                            'interacting_bath': False, 'bath_construction': 'fixed_svd'},
        )
        env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2])}
        with tempfile.TemporaryDirectory() as scratch:
            completed = subprocess.run([sys.executable, '-c', script], cwd=scratch, env=env,
                                       capture_output=True, text=True, timeout=30)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn('libDMET2 translational', completed.stderr)
            self.assertFalse((Path(scratch) / 'libdmet-scratch').exists())


@unittest.skipUnless(libdmet2_availability().get('model_dmet_available'), 'requires native libDMET2 model API')
class NativeModelDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyscf import lib
        cls.previous_threads = lib.num_threads()
        lib.num_threads(1)

    @classmethod
    def tearDownClass(cls):
        from pyscf import lib
        lib.num_threads(cls.previous_threads)

    def test_full_impurity_uv_energy_and_rdms_match_independent_fci(self):
        from pyscf import fci
        from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices
        # Internal full-space identity fixture: the public campaign contract
        # deliberately requires an environment, so resolve the option defaults
        # on a translated model first and reduce only this test's lattice.
        spec, configuration = _case(shape=(2, 2))
        spec = _periodic_honeycomb_spec(1, 2)
        for site in spec['sites']:
            site['U'] = 2.
        for bond in spec['bonds']:
            bond['V'] = bond['effective_V'] = .4
        configuration.update(site_count=4, nalpha=2, nbeta=2, lattice_shape=[1, 2])
        configuration['fragments'][0].update(site_ids=[0, 1, 2, 3], orbital_indices=[0, 1, 2, 3])
        h1, h2, _ = build_model_hamiltonian_matrices(spec)
        exact = fci.direct_spin1.FCI()
        expected, vector = exact.kernel(h1, h2, 4, (2, 2))
        expected_rho = np.asarray(exact.make_rdm1s(vector, 4, (2, 2)))
        with tempfile.TemporaryDirectory() as directory:
            raw, arrays, log, files = run_model_dmet(spec, configuration, scratch_directory=directory)
            self.assertAlmostEqual(raw['energy_per_cell'], expected, places=8)
            np.testing.assert_allclose(arrays['mean_field_density_matrix'].shape, (2, 4, 4))
            np.testing.assert_allclose(arrays['global_embedding_density_matrix_full'], expected_rho, atol=1e-7)
            np.testing.assert_allclose(np.trace(arrays['fragment_density_matrix'], axis1=-2, axis2=-1), [2, 2], atol=1e-7)
            self.assertEqual(arrays['fragment_spin_rdm2'].shape, (3, 4, 4, 4, 4))
            self.assertTrue(Path(log['path']).is_file())
            self.assertTrue(files)
            self.assertTrue(all(call['converged'] for call in raw['impurity_calls']))
            quality = evaluate_quality_checks(raw['scientific_checks'])
            self.assertEqual(quality['publication_eligible'], raw['converged'])

    def test_fixed_svd_bath_has_one_bath_orbital_per_impurity_orbital(self):
        spec, configuration = _case(shape=(2, 2), max_iterations=2)
        configuration['bath_construction'] = 'fixed_svd'
        with tempfile.TemporaryDirectory() as directory:
            raw, _, _, _ = run_model_dmet(spec, configuration, scratch_directory=directory)
        self.assertTrue(raw['bath_evidence'])
        for record in raw['bath_evidence']:
            self.assertEqual(record['policy'], 'fixed_svd')
            self.assertEqual(record['kind'], 'svd')
            self.assertEqual(record['bath_orbital_count'], 4)
            self.assertEqual(record['embedding_orbital_count'], 8)
        self.assertEqual(raw['bath']['construction'], 'fixed_svd')

    def test_one_iteration_retains_candidate_and_failed_convergence_evidence(self):
        import h5py
        from libdmet2.dmet.udmet import UDMET
        native_kernel = UDMET.kernel
        spec, configuration = _case(shape=(2, 2), max_iterations=1)
        def checked_kernel(driver):
            self.assertEqual(driver.tol_energy, configuration['energy_tolerance'])
            return native_kernel(driver)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(UDMET, 'kernel', checked_kernel):
            raw, arrays, _, files = run_model_dmet(spec, configuration, scratch_directory=directory)
            self.assertFalse(raw['converged'])
            self.assertFalse(evaluate_quality_checks(raw['scientific_checks'])['publication_eligible'])
            self.assertEqual(len(raw['iteration_records']), 1)
            self.assertTrue(np.isfinite(raw['energy_per_cell']))
            # The first native change is relative to zero, so a lattice-size
            # multiplier or per-site division would both fail this check.
            self.assertAlmostEqual(raw['iteration_records'][0]['energy_change'], raw['energy_per_cell'])
            self.assertEqual(raw['energy_convergence_measure'], 'energy_per_cell')
            self.assertEqual(arrays['mean_field_density_matrix'].shape, (2, 8, 8))
            self.assertTrue(any(Path(item['path']).name == 'scientific-evidence.json' for item in files))
            checkpoint = next(item['path'] for item in files if Path(item['path']).name == 'native-udmet.h5')
            with h5py.File(checkpoint) as saved:
                evaluated = np.asarray(saved['results_iter_0/rdm1_mf_R'])
                extra_for_restart = np.asarray(saved['mf/rdm1_mf_R'])
            np.testing.assert_allclose(arrays['mean_field_density_R'], evaluated, atol=1e-12)
            self.assertGreater(float(np.max(np.abs(evaluated-extra_for_restart))), 1e-5)
            from libdmet2.system.integral import load
            from libdmet2.solver.ao2mo import restore_ham
            saved_ham = next(item['path'] for item in files if Path(item['path']).name == 'ham_imp_0.h5')
            saved_ham = restore_ham(load(saved_ham), 1, in_place=False)
            np.testing.assert_array_equal(arrays['impurity_h1_cd'], saved_ham.h1)
            np.testing.assert_array_equal(arrays['impurity_h2_ccdd'], saved_ham.h2)
            self.assertEqual(raw['numerical_array_metadata']['impurity_h1_cd']['chemical_potential_shift'], 'not_applied')
            from pyscf.scf.hf import dot_eri_dm
            from pyscf_agent.backend.model_hamiltonian.solver import build_model_hamiltonian_matrices
            h1, h2, _ = build_model_hamiltonian_matrices(spec)
            rho = arrays['mean_field_density_matrix']
            vj, vk = dot_eri_dm(h2, rho, hermi=1)
            physical_mf = np.sum((h1 + .5*(vj.sum(axis=0)-vk))*rho.swapaxes(-1, -2))
            self.assertAlmostEqual(raw['mean_field_energy_per_site'], physical_mf/8, places=10)

    def test_nonconverged_impurity_scf_preserves_failure_log(self):
        from pyscf_agent.providers.libdmet2.runtime import LibDMET2ExecutionError
        spec, configuration = _case(shape=(2, 2), max_iterations=1)
        configuration = copy.deepcopy(configuration)
        configuration['solver_max_cycle'] = 1
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(LibDMET2ExecutionError) as caught:
                run_model_dmet(spec, configuration, scratch_directory=directory)
            self.assertEqual(caught.exception.stage, 'native_model_dmet')
            self.assertTrue(Path(caught.exception.provider_log['path']).is_file())
            self.assertTrue(any(Path(item['path']).name == 'failure-evidence.json'
                                for item in caught.exception.provider_files))

    def test_positive_convergence_and_density_continuation_use_evaluated_mf(self):
        from libdmet2.solver.scf import UIHF
        original_eig = UIHF.eig
        spec, configuration = _case(u=0, v=0, max_iterations=4)
        with tempfile.TemporaryDirectory() as directory:
            raw, arrays, _, _ = run_model_dmet(spec, configuration, scratch_directory=directory)
            self.assertTrue(raw['converged'])
            self.assertTrue(evaluate_quality_checks(raw['scientific_checks'])['publication_eligible'])
            self.assertEqual(len(raw['iteration_records']), 2)
            self.assertAlmostEqual(raw['energy_per_site'], -1.5, places=10)
            target, target_configuration = _case(u=2, v=.4, max_iterations=1)
            target_raw, target_arrays, _, _ = run_model_dmet(target, target_configuration,
                scratch_directory=directory, reference_density=arrays['mean_field_density_matrix'])
            self.assertEqual(target_raw['reference_density_initialization']['strategy'], 'provided_density')
            np.testing.assert_allclose(target_arrays['reference_density_seed'], arrays['mean_field_density_k'], atol=1e-10)
            self.assertFalse(target_raw['converged'])
            self.assertIs(UIHF.eig, original_eig)

    def test_restricted_and_unrestricted_fci_interacting_bath_agree(self):
        energies = []
        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as directory:
                spec = _ring_spec(6, onsite_u=2.)
                errors, configuration = validate_model_dmet_request(spec, {
                    'reference': reference, 'impurity_solver': 'fci', 'impurity_shape': [2],
                    'execution_mode': 'translational', 'max_iterations': 1, 'interacting_bath': True})
                self.assertEqual(errors, [])
                raw, arrays, _, _ = run_model_dmet(spec, configuration, scratch_directory=directory)
                energies.append(raw['energy_per_site'])
                self.assertEqual(arrays['mean_field_density_matrix'].shape, (2, 6, 6))
                self.assertEqual(arrays['fragment_density_matrix'].shape, (1 if reference == 'restricted' else 2, 2, 2))
                neo = arrays['embedding_basis'].shape[-1]
                self.assertEqual(arrays['impurity_h1_cd'].shape, (1 if reference == 'restricted' else 2, neo, neo))
                self.assertEqual(arrays['impurity_h2_ccdd'].shape, (1 if reference == 'restricted' else 3, neo, neo, neo, neo))
                self.assertTrue(all(call['converged'] for call in raw['impurity_calls']))
        self.assertAlmostEqual(*energies, places=10)

    def test_ccsd_checks_hybrid_scf_gradient_and_lambda_in_both_references(self):
        energies = []
        for reference in ('restricted', 'unrestricted'):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as directory:
                spec = _ring_spec(6, onsite_u=2.)
                errors, configuration = validate_model_dmet_request(spec, {
                    'reference': reference, 'impurity_solver': 'ccsd', 'impurity_shape': [2],
                    'execution_mode': 'translational', 'max_iterations': 1, 'interacting_bath': False})
                self.assertEqual(errors, [])
                raw, arrays, _, _ = run_model_dmet(spec, configuration, scratch_directory=directory)
                energies.append(raw['energy_per_site'])
                self.assertEqual(arrays['fragment_spin_rdm2'].shape, (1 if reference == 'restricted' else 3, 2, 2, 2, 2))
                for call in raw['impurity_calls']:
                    self.assertTrue(call['lambda_converged'])
                    for scf in call['preliminary_scf']:
                        self.assertEqual(scf['beta'], 1000.)
                        self.assertEqual(scf['diis'], 'adiis_cdiis')
                        self.assertLess(scf['gradient_norm'], scf['gradient_tolerance'])
        self.assertAlmostEqual(*energies, places=6)

    def test_variable_filling_and_fixed_nonzero_spin_match_free_lattice(self):
        for sites, impurity, reference, nelec in ((6, 2, 'restricted', [1, 1]),
                                                  (8, 4, 'unrestricted', [3, 1])):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as directory:
                spec = _ring_spec(sites, onsite_u=0.)
                spec['nelec'] = nelec
                errors, configuration = validate_model_dmet_request(spec, {
                    'reference': reference, 'impurity_shape': [impurity], 'execution_mode': 'translational',
                    'max_iterations': 3, 'interacting_bath': True})
                self.assertEqual(errors, [])
                raw, arrays, _, _ = run_model_dmet(spec, configuration, scratch_directory=directory)
                levels = np.sort(-2*np.cos(2*np.pi*np.arange(sites)/sites))
                expected = sum(levels[:count].sum() for count in nelec)/sites
                self.assertAlmostEqual(raw['energy_per_site'], expected, places=10)
                self.assertTrue(raw['converged'])
                np.testing.assert_allclose(np.trace(arrays['mean_field_density_matrix'], axis1=-2, axis2=-1), nelec, atol=1e-10)
                self.assertTrue(evaluate_quality_checks(raw['scientific_checks'])['publication_eligible'])

    def test_public_empty_and_full_fci_sectors_converge_without_global_patches(self):
        from libdmet2.mean_field import mfd
        from pyscf_agent.providers.libdmet2.model import run_hubbard_dmet
        original_get_occ = mfd.get_occ
        for reference in ('restricted', 'unrestricted'):
            for electrons in (0, 4):
                with self.subTest(reference=reference, electrons=electrons), tempfile.TemporaryDirectory() as directory:
                    spec = _ring_spec(4, onsite_u=2.)
                    spec['nelec'] = [electrons, electrons]
                    result = run_hubbard_dmet(spec, {'reference': reference, 'impurity_solver': 'fci',
                        'execution_mode': 'translational', 'impurity_shape': [2], 'max_iterations': 3},
                        scratch_directory=directory, collect_local_rdms=True)
                    self.assertTrue(result['converged'])
                    self.assertTrue(evaluate_quality_checks(result['quality_checks'])['publication_eligible'])
                    self.assertAlmostEqual(result['energy'], 0 if electrons == 0 else 8, places=10)
                    rho = result['_transient_dmet_arrays']['mean_field_density_matrix']
                    np.testing.assert_allclose(np.trace(rho, axis1=-2, axis2=-1), [electrons]*2, atol=1e-10)
                    self.assertEqual(result['native_evidence']['chemical_potential'],
                                     None if reference == 'restricted' else [None, None])
                    self.assertIs(mfd.get_occ, original_get_occ)

    def test_block2_bridge_spin_order_rdms_options_restart_and_quality_without_legacy_native(self):
        from libdmet2.system.integral import Integral
        import sys
        before = {name for name in sys.modules if name == 'libdmet' or name.startswith('libdmet.')}
        for restricted in (True, False):
            with self.subTest(restricted=restricted), tempfile.TemporaryDirectory() as directory:
                _, configuration = _case()
                configuration.update(reference='restricted' if restricted else 'unrestricted',
                                     impurity_solver='block2_dmrg', impurity_solver_options={'bond_dim': 16})
                solver, arguments = create_model_impurity_solver(configuration, output=io.StringIO(),
                    scratch_directory=directory, fragment_id='block2-test')
                self.assertEqual(arguments, [])
                rho = np.diag([1., 0.])
                gamma = np.zeros((2, 2, 2, 2))
                gamma[0, 0, 0, 0] = 1
                h1 = np.diag([-1., 1.])
                h2 = gamma * .3
                ham = Integral(0., h1 if restricted else np.array([h1, h1]),
                               h2 if restricted else np.array([gamma*.2, gamma*.4, h2]))
                seen = []

                def runner(electronic, options, **kwargs):
                    seen.append(copy.deepcopy(options))
                    self.assertEqual(electronic.n_electrons, (1, 1))
                    self.assertEqual(options['symmetry'], 'su2' if restricted else 'sz')
                    if restricted:
                        np.testing.assert_allclose(electronic.g2e, h2)
                    else:
                        np.testing.assert_allclose(electronic.g2e, [gamma*.2, h2, gamma*.4])
                    arrays = ({'rdm1': 2*rho, 'rdm2': 2*gamma} if restricted else
                              {'rdm1_alpha': rho, 'rdm1_beta': rho,
                               'rdm2_alpha_alpha': gamma*0, 'rdm2_alpha_beta': gamma,
                               'rdm2_beta_beta': gamma*0})
                    return {'energy': -1.7, 'converged': True,
                            'convergence': {'energy_converged': True, 'discarded_weight_converged': True},
                            'checkpoint_manifest': {'files': [{'path': 'fake-mps'}]},
                            '_transient_dmrg_arrays': arrays}

                solver.native.driver._runner = runner
                for _ in range(2):
                    density, energy = solver.run(ham, nelec=2, spin=0, dm0=2*rho if restricted else np.array([rho, rho]))
                    self.assertAlmostEqual(energy, -1.7)
                    self.assertAlmostEqual(solver.run_dmet_ham(ham), -1.7)
                    np.testing.assert_allclose(density, 2*rho if restricted else [rho, rho])
                self.assertEqual(solver.make_spin_rdm2().shape, (1 if restricted else 3, 2, 2, 2, 2))
                self.assertEqual(seen[0]['bond_dim'], 16)
                self.assertTrue(seen[1]['restart_required'])
                self.assertFalse(solver.calls[-1]['scf_required'])
                self.assertTrue(solver.calls[-1]['block2_details']['convergence']['discarded_weight_converged'])

                def bad_runner(*args, **kwargs):
                    result = runner(*args, **kwargs)
                    result['convergence']['discarded_weight_converged'] = False
                    return result

                solver.native.driver._runner = bad_runner
                with self.assertRaisesRegex(RuntimeError, 'discarded weight'):
                    solver.run(ham, nelec=2, spin=0, dm0=2*rho if restricted else np.array([rho, rho]))
        after = {name for name in sys.modules if name == 'libdmet' or name.startswith('libdmet.')}
        self.assertEqual(after, before)
