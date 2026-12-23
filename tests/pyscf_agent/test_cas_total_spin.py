"""CAS roots must have the requested total spin, and spin targets must live in the TaskSpec.

O2 has a triplet ground state. In the M_s = 0 sector (system.spin = 0) the
lowest determinant-basis CAS root is therefore the M_s = 0 component of the
triplet, with <S^2> = 2, although the request asks for spin 0.
"""
import functools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyscf import gto, mcscf, scf

from pyscf_agent.providers import close_temporary_scf_checkpoint
from pyscf_agent.application.calculation_service import CalculationApplicationService
from pyscf_agent.backend.correlation.cas_execution import (
    CAS_SPIN_SQUARE_TOLERANCE,
    cas_spin_state,
    normalize_total_spin_options,
    run_cas_method,
)
from pyscf_agent.backend.runtime_integrity import pyscf_entry_point_replacements, runtime_integrity_report
from pyscf_agent.contracts import ActiveSpaceSpec
from pyscf_agent.executors import LocalExecutor

O2 = 'O 0 0 0; O 0 0 1.21'


def o2_request(method='casci', **solver_options):
    request = {
        'atom': O2, 'basis': 'sto-3g', 'spin': 0,
        'method': {'name': method, 'restricted': True},
        'active_space': {'enabled': True, 'ncas': 6, 'nelecas': 8, 'approved': True},
    }
    if solver_options:
        request['solver'] = {'name': 'fci', 'options': solver_options}
    return request


class TotalSpinOptionTests(unittest.TestCase):
    def test_missing_or_nonfinite_root_measurement_cannot_match(self):
        for roots in ([], [object()]):
            mc = mock.Mock(ci=roots, nelecas=(1, 1))
            with mock.patch('pyscf.fci.spin_op.spin_square0', return_value=(float('nan'), 1)):
                result = cas_spin_state(mc, ncas=2, nelecas=2, spin_2s=0, spin_penalty=None, unrestricted=False)
            self.assertEqual(result['status'], 'unavailable')

    def test_normalizes_reachable_targets(self):
        self.assertIsNone(normalize_total_spin_options({}, 0))
        self.assertEqual(normalize_total_spin_options({'total_spin': 0}, 0)['spin_square'], 0.0)
        self.assertEqual(normalize_total_spin_options({'total_spin': 1}, 0)['spin_square'], 2.0)
        self.assertEqual(normalize_total_spin_options({'total_spin': 1.5}, 1)['spin_square'], 3.75)
        self.assertEqual(normalize_total_spin_options({'total_spin': 0}, 0)['shift'], 0.2)
        self.assertEqual(normalize_total_spin_options({'total_spin': 0, 'spin_penalty_shift': 0.5}, 0)['shift'], 0.5)

    def test_rejects_unreachable_or_malformed_targets(self):
        for options, spin_2s in (
            ({'total_spin': 0.5}, 0),   # half-integer S with an even electron count
            ({'total_spin': 0}, 2),     # S below |M_s|
            ({'total_spin': -1}, 0),
            ({'total_spin': 0.3}, 0),
            ({'total_spin': True}, 0),
            ({'total_spin': '0'}, 0),
            ({'total_spin': 0, 'spin_penalty_shift': 0}, 0),
            ({'spin_penalty_shift': 0.2}, 0),
        ):
            with self.subTest(options=options, spin_2s=spin_2s), self.assertRaises(ValueError):
                normalize_total_spin_options(options, spin_2s)

    def test_validation_limits_targets_to_restricted_fci_cas(self):
        service = CalculationApplicationService()
        valid = service.validate_task_spec(o2_request(total_spin=0))
        self.assertTrue(valid['valid'], valid['errors'])
        for request, code in (
            (o2_request(total_spin=0.5), 'invalid_total_spin'),
            (dict(o2_request(), solver={'name': 'block2_dmrg', 'options': {'total_spin': 0}}),
             'total_spin_requires_restricted_fci_cas'),
            (dict(o2_request(), method={'name': 'casci', 'restricted': False},
                  solver={'name': 'fci', 'options': {'total_spin': 0}}), 'total_spin_requires_restricted_fci_cas'),
        ):
            with self.subTest(code=code):
                result = service.validate_task_spec(request)
                self.assertFalse(result['valid'])
                self.assertIn(code, [error['code'] for error in result['errors']])


class CasSpinStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom=O2, basis='sto-3g', spin=0, verbose=0)
        cls.mf = scf.RHF(cls.mol).run(conv_tol=1e-10)
        cls.addClassCleanup(close_temporary_scf_checkpoint, cls.mf)

    def run_cas(self, method='casci', **options):
        return run_cas_method(self.mf, self.mol, method, ActiveSpaceSpec(ncas=6, nelecas=8), 100,
                              solver_options=options)

    def test_unconstrained_root_reports_spin_mismatch(self):
        result = self.run_cas()
        state = result['spin_state']
        self.assertEqual(state['status'], 'mismatch')
        self.assertEqual(state['target_source'], 'system.spin')
        self.assertEqual(state['target_total_spin'], 0.0)
        self.assertAlmostEqual(state['root_spin_square'][0], 2.0, places=6)
        self.assertEqual(state['mismatched_roots'], [0])
        self.assertIsNone(state['spin_penalty'])

    def test_total_spin_target_selects_singlet(self):
        triplet = self.run_cas()
        for method in ('casci', 'casscf'):
            with self.subTest(method=method):
                result = self.run_cas(method, total_spin=0)
                state = result['spin_state']
                self.assertTrue(result['converged'])
                self.assertEqual(state['status'], 'matched')
                self.assertEqual(state['target_source'], 'solver.options.total_spin')
                self.assertLess(abs(state['root_spin_square'][0]), CAS_SPIN_SQUARE_TOLERANCE)
                self.assertEqual(state['spin_penalty']['implementation'], 'pyscf.fci.addons.fix_spin_')
                self.assertEqual(result['state_sector']['scope'], 'fixed_particle_total_spin_penalty')
                if method == 'casci':
                    # Same orbitals: the singlet lies above the triplet ground state.
                    self.assertGreater(result['energy'], triplet['energy'])

    def test_explicit_target_checks_every_root(self):
        result = self.run_cas(total_spin=0, nroots=2)
        state = result['spin_state']
        self.assertEqual(state['checked_roots'], [0, 1])
        self.assertEqual(state['status'], 'matched')


class PublicWorkflowSpinTests(unittest.TestCase):
    def execute(self, request, run_id):
        with tempfile.TemporaryDirectory() as root:
            report = CalculationApplicationService(task_executor=LocalExecutor()).execute_request(
                json.dumps(request), work_dir=root, run_id=run_id, include_llm_feedback=False,
            )
            script = Path(root, run_id, 'input-generated-pyscf.py')
            return report, script.read_text() if script.exists() else ''

    def test_spin_mismatch_is_not_reported_as_success(self):
        request = o2_request('casscf')
        request['post_cas'] = {'sc_nevpt2': {'enabled': True}}
        report, _ = self.execute(request, 'spin-mismatch')
        self.assertEqual(report['execution_status'], 'unconverged')
        self.assertEqual(report['retry_count'], 0)
        self.assertEqual(len(report['attempts']), 1)
        self.assertIn('SC-NEVPT2 skipped', report['analysis_summary'])
        self.assertIn('solver.options.total_spin=0', report['analysis_summary'])
        self.assertNotIn('SCF did not converge', report['analysis_summary'])
        error = next(e for e in report['errors'] if e['code'] == 'spin_state_mismatch')
        recovery = error['details']['recovery_recommendation']
        self.assertEqual(recovery['recommended_action'], 'retry_total_spin')
        self.assertEqual(recovery['solver_options_patch'], {'total_spin': 0.0})
        self.assertEqual(report['structured_results']['spin_state']['status'], 'mismatch')

    def test_total_spin_target_is_recorded_in_the_generated_input(self):
        report, script = self.execute(o2_request(total_spin=0), 'spin-target')
        self.assertEqual(report['execution_status'], 'succeeded', report.get('errors'))
        self.assertEqual(report['structured_results']['spin_state']['status'], 'matched')
        self.assertIn("'total_spin': 0", script)
        self.assertEqual(report['structured_results']['runtime_integrity']['status'], 'unmodified')


class RuntimeIntegrityTests(unittest.TestCase):
    def test_unmodified_pyscf_has_no_replacements(self):
        self.assertEqual(pyscf_entry_point_replacements(), [])

    def test_wrapped_casscf_is_refused(self):
        original = mcscf.CASSCF

        @functools.wraps(original)
        def singlet_casscf(*args, **kwargs):
            casscf = original(*args, **kwargs)
            casscf.fix_spin_(ss=0, shift=0.2)
            return casscf

        with mock.patch.object(mcscf, 'CASSCF', singlet_casscf):
            report = runtime_integrity_report()
            self.assertEqual(report['status'], 'modified')
            self.assertEqual([item['entry_point'] for item in report['pyscf_entry_point_replacements']],
                             ['pyscf.mcscf.CASSCF'])
            with tempfile.TemporaryDirectory() as root:
                task = CalculationApplicationService(task_executor=LocalExecutor()).execute_request(
                    json.dumps(o2_request('casscf')), work_dir=root, run_id='patched',
                    include_llm_feedback=False,
                )
        self.assertEqual(task['execution_status'], 'failed')
        self.assertIn('pyscf_runtime_modified', [error['code'] for error in task['errors']])


if __name__ == '__main__':
    unittest.main()
