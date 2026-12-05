import unittest

from pyscf_agent.providers.libdmet.recovery import dmet_task_recovery
from pyscf_agent.providers.libdmet2.recovery import dmet_scf_recovery


TRACE = '''Traceback (most recent call last):
  File "/env/libdmet2/solver/fci_solver.py", line 122, in run
  File "/env/libdmet2/solver/scf_solver.py", line 1003, in UHF
  File "/env/pyscf/lib/diis.py", line 254, in extrapolate
numpy.linalg.LinAlgError: Internal Error.

The above exception was the direct cause of the following exception:
LibDMET2ExecutionError: Internal Error.
'''


class LibDMET2RecoveryTests(unittest.TestCase):
    def test_wrapped_impurity_failure_yields_same_reviewable_action(self):
        for solver, file in (('fci', 'fci_solver.py'), ('ccsd', 'cc_solver.py')):
            report = {'execution_status': 'failed', 'task_spec': {
                'embedding': {'provider': 'libdmet2'}, 'solver': {'name': 'dmet', 'options': {'impurity_solver': solver}}},
                'errors': [{'stage': 'execution', 'exception_type': 'LibDMET2ExecutionError',
                            'details': {'traceback': TRACE.replace('fci_solver.py', file)}}]}
            action = dmet_task_recovery(report)
            self.assertEqual(action['provider'], 'libdmet2')
            self.assertEqual(action['solver_options_patch'], {'impurity_scf_diis': False})
            self.assertFalse(action['automatic_retry_safe'])

    def test_unrelated_or_already_disabled_failure_is_not_reclassified(self):
        for trace in (TRACE.replace('in extrapolate', 'in eig'),
                      TRACE.replace('scf_solver.py', 'fit.py'),
                      TRACE.replace('fci_solver.py', 'cc_solver.py'),
                      TRACE.replace('LinAlgError:', 'ValueError:'),
                      TRACE.replace('libdmet2/', 'libdmet/')):
            self.assertIsNone(dmet_scf_recovery({}, exception_type='LibDMET2ExecutionError', traceback_text=trace))
        self.assertIsNone(dmet_scf_recovery({'impurity_scf_diis': False}, exception_type='LibDMET2ExecutionError', traceback_text=TRACE))


if __name__ == '__main__':
    unittest.main()
