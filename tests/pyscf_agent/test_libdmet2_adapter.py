from __future__ import annotations

import importlib.machinery
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
from pyscf_agent.providers.libdmet2.contracts import (
    normalize_periodic_dmet_options, validate_periodic_dmet_request,
)
from pyscf_agent.providers.libdmet2.runtime import LibDMET2ExecutionError
from pyscf_agent.providers.libdmet2.evidence import audit_restricted_density
from pyscf_agent.providers.libdmet2.adapter import (
    _AuditedImpuritySolver, _iteration_records,
    _embedding_basis_audit, _fragment_results,
    _validated_orbitals, _copy_reference, run_periodic_dmet,
)


def _task():
    return {'task_type': 'periodic', 'method': {'name': 'hf', 'restricted': True},
            'system': {'spin': 0}, 'solver': {'name': 'dmet', 'options': {}},
            'periodic': {'kmesh': [1, 1, 1], 'density_fitting_method': 'gdf', 'exxdiv': 'none'},
            'embedding': {'enabled': True, 'provider': 'libdmet2', 'localization_method': 'iao_pao'}}


class LibDmet2ContractTests(unittest.TestCase):
    def test_registry_defaults_and_options_round_trip(self):
        defaults = normalize_periodic_dmet_options()
        self.assertEqual(defaults, normalize_periodic_dmet_options(defaults))
        self.assertEqual(defaults['impurity_solver'], 'fci')
        self.assertEqual(normalize_periodic_dmet_options({'impurity_solver': 'ccsd'})['impurity_solver'], 'ccsd')
        for supplied in ({'restart': True}, {'native_kwargs': {}}, {'max_iterations': True},
                         {'max_iterations': 2.0}, {'beta': float('nan')}, {'beta': float('inf')},
                         {'solver_tolerance': 0}, {'impurity_solver': 'block2_dmrg'}):
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                normalize_periodic_dmet_options(supplied)

    def test_request_validation_does_not_require_approval_artifacts(self):
        validated = validate_periodic_dmet_request(_task())
        self.assertEqual(validated['kmesh'], [1, 1, 1])
        self.assertEqual(validated['energy_normalization'], 'per_unit_cell')

    def test_reject_unsupported_physical_boundaries(self):
        changes = [
            ('method', 'name', 'dft'), ('method', 'restricted', False), ('system', 'spin', 2),
            ('periodic', 'kmesh', [1, True, 2]), ('periodic', 'dimension', 2),
            ('periodic', 'kpoint_scheme', 'monkhorst_pack'), ('periodic', 'kpoint_shift', [0, 0, .5]),
            ('periodic', 'density_fitting_method', 'fft'), ('periodic', 'exxdiv', 'ewald'),
            ('periodic', 'smearing_method', 'fermi'), ('periodic', 'smearing_sigma', .01),
            ('embedding', 'provider', 'libdmet'), ('embedding', 'localization_method', 'manual'),
            ('embedding', 'enabled', False), ('solver', 'name', 'fci'),
            ('embedding', 'include_pao', False), ('embedding', 'interaction', {'U': 2}),
            ('active_space', 'enabled', True), ('orbital_processing', 'frozen_orbital_indices', [0]),
            ('initial_state', 'mode', 'project_all'), ('job', 'name', 'optimization'),
        ]
        for section, field, value in changes:
            task = _task()
            task.setdefault(section, {})[field] = value
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                validate_periodic_dmet_request(task)


class LibDmet2AvailabilityTests(unittest.TestCase):
    def _source(self, root, *, preview=False):
        root.mkdir()
        (root / '__init__.py').write_text('__version__ = "0.5"\n')
        files = (['dmet/Hubbard.py'] if preview else
                 ['dmet/rdmet.py', 'basis/trans_1e.py', 'lo/make_lo.py',
                  'solver/fci_solver.py', 'solver/cc_solver.py'])
        for relative in files:
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text('# synthetic API marker\n')
        return importlib.machinery.ModuleSpec('libdmet2', None, origin=str(root / '__init__.py'))

    def test_preview_renamed_to_new_namespace_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = self._source(Path(temp) / 'libdmet2', preview=True)
            with mock.patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=spec):
                status = libdmet2_availability()
            self.assertFalse(status['available'])
            self.assertEqual(status['api_family'], 'libdmet_preview')

    def test_new_source_identity_is_portable_and_changes_with_source(self):
        with tempfile.TemporaryDirectory() as temp:
            one = Path(temp) / 'one'
            two = Path(temp) / 'tests' / 'two'
            two.parent.mkdir()
            first = self._source(one)
            second = self._source(two)
            with mock.patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=first), \
                    mock.patch.dict(sys.modules, clear=False):
                for name in list(sys.modules):
                    if name == 'libdmet2' or name.startswith('libdmet2.'):
                        del sys.modules[name]
                a = libdmet2_availability()
                self.assertEqual(a['import_namespace'], 'libdmet2')
                with mock.patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=second):
                    b = libdmet2_availability()
                self.assertTrue(a['available'])
                self.assertEqual(a['source_sha256'], b['source_sha256'])
                (one / 'dmet' / 'rdmet.py').write_text('# changed numerical behavior\n')
                self.assertNotEqual(a['source_sha256'], libdmet2_availability()['source_sha256'])
                sys.modules['libdmet2.routine.slater'] = SimpleNamespace(__file__=str(two / 'routine/slater.py'))
                self.assertFalse(libdmet2_availability()['available'])

    def test_legacy_modules_can_coexist_without_affecting_new_namespace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            spec = self._source(root / 'libdmet2')
            with mock.patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=spec), \
                    mock.patch.dict(sys.modules, clear=False):
                for name in list(sys.modules):
                    if name == 'libdmet2' or name.startswith('libdmet2.'):
                        del sys.modules[name]
                legacy = SimpleNamespace(__file__=str(root / 'legacy/libdmet/__init__.py'))
                sys.modules['libdmet'] = legacy
                sys.modules['libdmet.routine.slater'] = SimpleNamespace(__file__=str(root / 'legacy/libdmet/routine/slater.py'))
                status = libdmet2_availability()
                self.assertTrue(status['available'])
                self.assertEqual(status['mixed_modules'], [])
                self.assertIs(sys.modules['libdmet'], legacy)

    def test_missing_new_namespace_never_falls_back_to_libdmet(self):
        with mock.patch('pyscf_agent.providers.libdmet2.availability._spec') as find:
            find.side_effect = lambda name: None if name == 'libdmet2' else object()
            status = libdmet2_availability()
        self.assertFalse(status['available'])
        self.assertIn('namespaced wheel', status['reason'])
        self.assertNotIn(mock.call('libdmet'), find.call_args_list)


class LibDmet2EvidenceTests(unittest.TestCase):
    def _solver(self, *, scf_converged=True, ci_converged=True, lambda_converged=True, factor=1):
        native = SimpleNamespace()
        native.scfsolver = SimpleNamespace(_scf=SimpleNamespace(converged=scf_converged))
        native.scfsolver.RHF = lambda *args, **kwargs: (-1., np.eye(2))
        native.cisolver = SimpleNamespace(converged=ci_converged, converged_lambda=lambda_converged)

        def run(ham, *, nelec, spin=0, **kwargs):
            native.scfsolver.RHF(ham, nelec, spin)
            return np.eye(2) * factor, -1.1

        native.run = run
        return native

    def test_restricted_density_rejects_legacy_per_spin_factor_and_axis(self):
        audit_restricted_density(np.eye(2), nelec=2, name='test')
        for density in (np.eye(2) * .5, np.eye(2)[None], np.array([[1, .2], [0, 1]])):
            with self.subTest(shape=density.shape), self.assertRaises(ValueError):
                audit_restricted_density(density, nelec=2, name='test')

    def test_every_impurity_call_is_audited_and_failed_lambda_rejected(self):
        wrapper = _AuditedImpuritySolver(self._solver(), 'ccsd')
        wrapper.run(SimpleNamespace(norb=2), nelec=2, dm0=np.eye(2))
        wrapper.run(SimpleNamespace(norb=2), nelec=2, dm0=np.eye(2))
        self.assertEqual(len(wrapper.calls), 2)
        self.assertTrue(all(call['converged'] for call in wrapper.calls))
        for kwargs in ({'scf_converged': False}, {'ci_converged': False},
                       {'lambda_converged': False}, {'factor': .5}):
            wrapper = _AuditedImpuritySolver(self._solver(**kwargs), 'ccsd')
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, RuntimeError)):
                wrapper.run(SimpleNamespace(norb=2), nelec=2, dm0=np.eye(2))
            self.assertFalse(wrapper.calls[0]['converged'])
            self.assertIn('error', wrapper.calls[0])

    def test_preliminary_scf_failure_stops_before_correlated_solver(self):
        native = self._solver(scf_converged=False)
        correlated = mock.Mock()

        def run(ham, **kwargs):
            native.scfsolver.RHF(ham)
            correlated()

        native.run = run
        wrapper = _AuditedImpuritySolver(native, 'fci')
        with self.assertRaisesRegex(RuntimeError, 'SCF did not converge'):
            wrapper.run(SimpleNamespace(norb=2), nelec=2, dm0=np.eye(2))
        correlated.assert_not_called()

    def test_final_native_history_is_read_without_callback(self):
        native = SimpleNamespace(iter_history=[(0, -1, -1, .1, .1, .01),
                                              (1, -1, 1e-9, .5, 1e-7, .1)])
        records = _iteration_records(native)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1]['density_fit_error'], .5)
        self.assertEqual(records[-1]['energy_change'], 1e-9)
        self.assertEqual(records[-1]['density_fit_error_scope'], 'unit_cell')
        multi = _iteration_records(native, fragments=[{'fragment_id': 'left'}, {'fragment_id': 'right'}])
        self.assertEqual(multi[-1]['density_fit_error_scope'], 'last_fragment')
        self.assertEqual(multi[-1]['density_fit_error_fragment_id'], 'right')

    def test_embedding_electron_guard_rejects_odd_invalid_and_nonfinite_projection_before_solver(self):
        cases = [{'nelec': 3}, {'nelec': -2}, {'nelec': 6}, {'nelec': 2.5},
                 {'nelec': 2, 'spin': .5}, {'nelec': 2, 'dm0': np.full((2, 2), np.nan)}]
        for supplied in cases:
            native = self._solver()
            native.run = mock.Mock(wraps=native.run)
            wrapper = _AuditedImpuritySolver(native, 'fci', fragment={'fragment_id': 'left'})
            kwargs = {'dm0': np.eye(2), **supplied}
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                wrapper.run(SimpleNamespace(norb=2), **kwargs)
            native.run.assert_not_called()
            self.assertFalse(wrapper.calls[0]['converged'])
            self.assertEqual(wrapper.calls[0]['fragment_id'], 'left')

    def test_energy_evaluations_require_and_identify_a_converged_solver_state(self):
        native = self._solver()
        native.run_dmet_ham = mock.Mock(return_value=-1.25)
        wrapper = _AuditedImpuritySolver(native, 'fci', fragment={'fragment_id': 'left'})
        with self.assertRaisesRegex(RuntimeError, 'converged'):
            wrapper.run_dmet_ham(None)
        native.run_dmet_ham.assert_not_called()
        wrapper.run(SimpleNamespace(norb=2), nelec=2, dm0=np.eye(2))
        self.assertEqual(wrapper.run_dmet_ham(None), -1.25)
        self.assertEqual(wrapper.energy_evaluations[-1]['solver_call'], 1)
        self.assertEqual(wrapper.energy_evaluations[-1]['fragment_id'], 'left')

    def test_bath_basis_must_preserve_impurity_columns_and_be_full_rank(self):
        fragment = {'fragment_id': 'right', 'orbital_indices': [2, 3]}
        basis = np.eye(4)[:, [2, 3, 0, 1]][None, None]
        audit = _embedding_basis_audit(basis, fragment=fragment, nkpts=1, nlo=4)
        self.assertEqual(audit['bath_orbital_count'], 2)
        self.assertEqual(audit['rank'], 4)
        rank_deficient = basis.copy()
        rank_deficient[..., 3] = rank_deficient[..., 2]
        invalids = [rank_deficient, basis * 2, np.ones((1, 1, 4, 5)),
                    np.eye(4)[None, None], np.full((1, 1, 4, 4), np.nan)]
        for invalid in invalids:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                _embedding_basis_audit(invalid, fragment=fragment, nkpts=1, nlo=4)

    def test_fragment_results_preserve_fractional_populations_and_independent_energy_states(self):
        fragments = [{'fragment_id': 'left', 'label': 'Left', 'orbital_indices': [0, 1]},
                     {'fragment_id': 'right', 'label': 'Right', 'orbital_indices': [2, 3]}]
        native = SimpleNamespace(
            C_lo_eos=[np.eye(4)[None, None], np.eye(4)[:, [2, 3, 0, 1]][None, None]],
            rdm1_embs=[np.diag([.75, .75, 1.25, 1.25]), np.diag([1.25, 1.25, .75, .75])],
            nelec_embs=[4, 4])
        solvers = [SimpleNamespace(calls=[{}], energy_evaluations=[{'valid': True, 'solver_call': 1, 'energy': e}])
                   for e in (-1.2, -1.8)]
        results = _fragment_results(native, fragments, solvers, valence=[0, 2], virtual=[1, 3], nkpts=1, nlo=4)
        self.assertEqual([item['impurity_electron_population'] for item in results], [1.5, 2.5])
        self.assertEqual([item['energy_contribution'] for item in results], [-1.2, -1.8])
        self.assertEqual(results[1]['valence_orbital_indices'], [2])
        self.assertEqual(results[0]['virtual_orbital_indices'], [1])
        solvers[1].calls.append({})
        with self.assertRaisesRegex(ValueError, 'last impurity solver state'):
            _fragment_results(native, fragments, solvers, valence=[0, 2], virtual=[1, 3], nkpts=1, nlo=4)

    def test_orbital_boundary_rejects_partial_fragments_and_frozen_core(self):
        mf = SimpleNamespace(cell=SimpleNamespace(nao_nr=lambda: 2), get_ovlp=lambda: np.eye(2)[None])
        coeff = np.eye(2)[None]
        fragment = [{'orbital_indices': [0, 1]}]
        partition = {'core': [], 'valence': [0, 1], 'virtual': []}
        _validated_orbitals(coeff, fragment, partition, mf, [1, 1, 1])
        _validated_orbitals(coeff, [{'orbital_indices': [0]}, {'orbital_indices': [1]}],
                            partition, mf, [1, 1, 1])
        for fragments, part in (([{'orbital_indices': [0]}], partition),
                                (fragment, {'core': [0], 'valence': [1], 'virtual': []})):
            with self.assertRaises(ValueError):
                _validated_orbitals(coeff, fragments, part, mf, [1, 1, 1])

    def test_failed_execution_preserves_log_and_stage(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch(
            'pyscf_agent.providers.libdmet2.adapter.libdmet2_availability',
            return_value={'available': False, 'reason': 'wrong API family'},
        ):
            with self.assertRaises(LibDMET2ExecutionError) as caught:
                run_periodic_dmet(None, _task(), scratch_directory=temp, coefficients=None,
                                  fragments=[], orbital_partition={})
            error = caught.exception
            self.assertEqual(error.stage, 'validation')
            self.assertEqual(error.provider_log['kind'], 'periodic_dmet_output_log')
            self.assertIn('wrong API family', Path(error.provider_log['path']).read_text())

    def test_reference_copy_preserves_live_gdf_and_isolates_new_integrals(self):
        from pyscf.pbc import gto, scf, dft
        cell = gto.Cell()
        cell.a = np.eye(3) * 5
        cell.atom = 'H 0 0 0; H 0 0 1'
        cell.basis = 'sto-3g'
        cell.verbose = 0
        cell.build()
        mf = scf.KRHF(cell, np.zeros((1, 3)), exxdiv=None).density_fit()
        mf.with_df._cderi = '/tmp/test-libdmet2-existing-integrals.h5'
        mf._eri = np.arange(6.)
        target = Path('/tmp/test-libdmet2-native-copy')
        result = _copy_reference(mf, target)
        self.assertIsNot(result, mf)
        self.assertIsNot(result.with_df, mf.with_df)
        self.assertEqual(result.with_df._cderi, mf.with_df._cderi)
        self.assertEqual(result.with_df._cderi_to_save, str(target / 'reference-gdf.h5'))
        self.assertNotEqual(mf.with_df._cderi_to_save, result.with_df._cderi_to_save)
        self.assertIsNone(result._eri)
        np.testing.assert_array_equal(mf._eri, np.arange(6.))
        for invalid in (scf.KUHF(cell, np.zeros((1, 3))).density_fit(),
                        dft.KRKS(cell, np.zeros((1, 3))).density_fit(),
                        scf.KRHF(cell, np.zeros((1, 3)))):
            with self.assertRaises(ValueError):
                _copy_reference(invalid, target)

    def test_gamma_reference_copy_converts_current_pyscf_without_mutating_reference(self):
        from pyscf.pbc import gto, scf
        from pyscf.pbc.scf.khf import KRHF

        cell = gto.Cell()
        cell.a = np.eye(3) * 5
        cell.atom = 'H 0 0 0; H 0 0 1'
        cell.basis, cell.verbose = 'sto-3g', 0
        cell.build()
        reference = scf.RHF(cell, exxdiv=None).density_fit()
        reference.converged = True
        reference.mo_coeff, reference.mo_occ = np.eye(2), np.array([2., 0.])
        reference.mo_energy, reference.e_tot = np.array([-.5, .2]), -1.
        cached_eri = np.arange(6.)
        reference._eri = cached_eri
        reference.with_df._cderi = '/tmp/test-gamma-libdmet2-existing-gdf.h5'
        original_destination = reference.with_df._cderi_to_save
        original_memory = reference.with_df.max_memory
        self.assertTrue(hasattr(reference, 'kpts'))
        copied = _copy_reference(reference, Path('/tmp/test-gamma-libdmet2-copy'))
        self.assertIsInstance(copied, KRHF)
        self.assertIsNot(copied, reference)
        self.assertIsNot(copied.cell, cell)
        self.assertIsNot(copied.with_df, reference.with_df)
        self.assertIs(copied.with_df.cell, copied.cell)
        self.assertEqual(copied.kpts.shape, (1, 3))
        np.testing.assert_array_equal(np.asarray(copied.mo_coeff), np.eye(2)[None])
        np.testing.assert_array_equal(np.asarray(copied.mo_occ), [[2., 0.]])
        self.assertTrue(copied.converged)
        self.assertIsNone(copied._eri)
        self.assertIs(reference._eri, cached_eri)
        self.assertEqual(copied.with_df._cderi, reference.with_df._cderi)
        self.assertIs(reference.with_df._cderi_to_save, original_destination)
        copied.cell.verbose = 2
        copied.with_df.max_memory = original_memory + 100
        self.assertEqual(reference.cell.verbose, 0)
        self.assertEqual(reference.with_df.max_memory, original_memory)
        np.testing.assert_array_equal(reference.mo_coeff, np.eye(2))
        np.testing.assert_array_equal(reference.mo_occ, [2., 0.])

    def test_execution_partitions_independent_solvers_and_blocks_inconsistent_candidates(self):
        from pyscf_agent.result_quality import evaluate_quality_checks

        for nfragment, solver_name, outer_delta, energy_offset in (
            (1, 'fci', 0., 0.), (2, 'ccsd', 0., 0.),
            (2, 'fci', .1, 0.), (2, 'fci', 0., .25),
        ):
            with self.subTest(nfragment=nfragment, solver=solver_name, delta=outer_delta, offset=energy_offset):
                native_instances, solver_instances = [], []
                fragments = ([{'fragment_id': 'cell', 'orbital_indices': [0, 1, 2, 3]}]
                             if nfragment == 1 else
                             [{'fragment_id': 'left', 'orbital_indices': [0, 1]},
                              {'fragment_id': 'right', 'orbital_indices': [2, 3]}])

                class Lattice:
                    def __init__(self, cell, mesh):
                        self.kpts = np.zeros((1, 3))

                    def build(self, *, idx_val, idx_virt, labels):
                        self.imp_idx = sorted(idx_val + idx_virt)
                        self.nlo = len(labels)

                class Solver:
                    def __init__(self, **kwargs):
                        self.index = len(solver_instances)
                        solver_instances.append(self)
                        self.scfsolver = SimpleNamespace(
                            _scf=SimpleNamespace(converged=True), RHF=lambda *a, **kw: (-2., np.eye(4)))
                        self.cisolver = SimpleNamespace(converged=True, converged_lambda=True)

                    def run(self, ham, **kwargs):
                        self.scfsolver.RHF(ham)
                        self.solved = True
                        density = (np.eye(4) if nfragment == 1 else
                                   np.diag([.75, .75, 1.25, 1.25]) if self.index == 0 else
                                   np.diag([1.25, 1.25, .75, .75]))
                        return density, -2.

                    def run_dmet_ham(self, ham):
                        assert self.solved
                        return -3. if nfragment == 1 else (-1.2 if self.index == 0 else -1.8)

                class Native:
                    def __init__(self, latts, kmf, solvers, coeff, **kwargs):
                        native_instances.append(self)
                        self.latts, self.solvers, self.arguments = latts, solvers, kwargs
                        self.mu_solver_args, self.nbath = {}, None
                        self.cycle, self.h0 = 1, .2
                        self.vcor = SimpleNamespace(get=lambda: np.zeros((1, 4, 4)))

                    def get_bath(self, imp_id):
                        indices = self.latts[imp_id].imp_idx
                        order = indices + [i for i in range(4) if i not in indices]
                        return np.eye(4)[:, order][None, None]

                    def solve_mf(self):
                        self.rdm1_mf, self.e_mf = np.eye(4)[None], -2.

                    def kernel(self):
                        self.solve_mf()
                        self.C_lo_eos, self.rdm1_embs, self.nelec_embs = [], [], []
                        for i, solver in enumerate(self.solvers):
                            self.C_lo_eos.append(self.get_bath(i))
                            density, _ = solver.run(SimpleNamespace(norb=4), nelec=4, dm0=np.eye(4))
                            self.rdm1_embs.append(density)
                            self.nelec_embs.append(4)
                        self.e_tot = self.h0 + sum(solver.run_dmet_ham(None) for solver in self.solvers) + energy_offset
                        self.rdm1_glob = (np.eye(4) if nfragment == 1 else
                                          np.diag([.75, .75, 1.25, 1.25]))[None, None]
                        self.iter_history = [(0, self.e_tot, self.e_tot, .1, .2, .1),
                                             (1, self.e_tot, outer_delta, .01, 1e-8, .001)]

                modules = (SimpleNamespace(RDMET=Native), SimpleNamespace(Lattice=Lattice),
                           SimpleNamespace(FCI=Solver), SimpleNamespace(CCSolver=Solver),
                           SimpleNamespace(RVcor=lambda **kwargs: SimpleNamespace(**kwargs)))
                cell = SimpleNamespace(spin=0, nelectron=4, nao_nr=lambda: 4,
                                       ao_labels=lambda: ['0 H 1s', '1 H 1s', '2 H 1s', '3 H 1s'], stdout=None)
                mean_field = SimpleNamespace(cell=cell, kpts=np.zeros((1, 3)), converged=True,
                                             exxdiv=None, verbose=0, stdout=None, with_df=None,
                                             get_ovlp=lambda: np.eye(4)[None])
                task = _task()
                task['solver']['options']['impurity_solver'] = solver_name
                with tempfile.TemporaryDirectory() as temp, \
                        mock.patch('pyscf_agent.providers.libdmet2.adapter._native_modules', return_value=modules), \
                        mock.patch('pyscf_agent.providers.libdmet2.adapter._copy_reference', return_value=mean_field), \
                        mock.patch('pyscf_agent.providers.libdmet2.adapter.libdmet2_availability', return_value={'available': True}):
                    result, arrays, _, _ = run_periodic_dmet(
                        mean_field, task, scratch_directory=temp, coefficients=np.eye(4)[None], fragments=fragments,
                        orbital_partition={'core': [], 'valence': [0, 1, 2, 3], 'virtual': []})
                native = native_instances[0]
                self.assertEqual(len(set(map(id, solver_instances))), nfragment)
                self.assertEqual(len(set(solver.scfsolver.chkfile for solver in solver_instances)), nfragment)
                self.assertEqual([latt.imp_idx for latt in native.latts], [f['orbital_indices'] for f in fragments])
                self.assertTrue(all(latt.nlo == 4 for latt in native.latts))
                if nfragment == 1:
                    self.assertEqual(native.nbath, 0)
                    self.assertNotIn('vcor_frags', native.arguments)
                else:
                    self.assertIsNone(native.nbath)
                    self.assertEqual([v.imp_idx for v in native.arguments['vcor_frags']], [[0, 1], [2, 3]])
                    self.assertEqual([v.nao for v in native.arguments['vcor_frags']], [4, 4])
                    self.assertEqual([f['impurity_electron_population'] for f in result['fragment_results']], [1.5, 2.5])
                    self.assertIn('fragment_1_embedding_basis', arrays)
                eligible = outer_delta == 0 and energy_offset == 0
                self.assertEqual(result['converged'], eligible)
                self.assertEqual(evaluate_quality_checks(result['quality_checks'])['publication_eligible'], eligible)
                self.assertAlmostEqual(result['energy'], -2.8 + energy_offset)
                self.assertEqual(result['fragment_population_sum'], 4.)
                self.assertAlmostEqual(result['energy_decomposition']['residual'], energy_offset)


if __name__ == '__main__':
    unittest.main()
