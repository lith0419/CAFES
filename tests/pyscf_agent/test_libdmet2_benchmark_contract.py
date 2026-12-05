"""Isolation and failure evidence for the opt-in numerical benchmark harness."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools.verify_libdmet2 import (
    CASES, coexistence_benchmark, main, namespace_isolation, run_worker,
    select_namespace, source_identity, verify_multifragment_evidence, verify_rank_rejection,
    worker_environment,
)


class Libdmet2BenchmarkContractTests(unittest.TestCase):
    def _multifragment_evidence(self):
        requested = [{'fragment_id': 'a', 'label': 'A', 'orbital_indices': [0, 1]},
                     {'fragment_id': 'b', 'label': 'B', 'orbital_indices': [2, 3]}]
        reviewed = [{**fragment, 'valence_orbital_indices': fragment['orbital_indices'],
                     'virtual_orbital_indices': []} for fragment in requested]
        preparation = {'audit': {'fragment_partition': {'sha256': 'reviewed', 'fragments': reviewed}}}
        result = {
            'fragment_partition_sha256': 'reviewed', 'energy': -1.8,
            'electron_count_per_cell': 4., 'correlation_potential_fit': 'fragment_embedding',
            'bath_policy': 'native_valence_svd',
            'energy_decomposition': {'constant_energy': 0.2},
            'fragment_results': [{**reviewed[0], 'impurity_electron_population': 1.7,
                                  'energy_contribution': -1.2},
                                 {**reviewed[1], 'impurity_electron_population': 2.3,
                                  'energy_contribution': -0.8}],
            'impurity_solver_details': [{'fragment_id': fragment['fragment_id'],
                                          'calls': [{'converged': True}], 'energy_evaluations': [-1.]}
                                         for fragment in requested],
        }
        return requested, preparation, result

    def test_multifragment_evidence_accepts_fractional_fragment_charges(self):
        evidence = verify_multifragment_evidence(*self._multifragment_evidence())
        self.assertTrue(evidence['passed'])
        self.assertEqual(evidence['population_sum'], 4.)
        self.assertLess(evidence['energy_residual'], 1e-12)

    def test_multifragment_evidence_rejects_missing_or_failed_fragment_solves(self):
        requested, preparation, original = self._multifragment_evidence()
        for failure in ('missing_solver', 'empty_calls', 'unconverged', 'missing_energy_evaluations'):
            result = copy.deepcopy(original)
            with self.subTest(failure=failure):
                if failure == 'missing_solver':
                    result['impurity_solver_details'].pop()
                elif failure == 'empty_calls':
                    result['impurity_solver_details'][1]['calls'] = []
                elif failure == 'unconverged':
                    result['impurity_solver_details'][1]['calls'][0]['converged'] = False
                else:
                    result['impurity_solver_details'][1]['energy_evaluations'] = []
                with self.assertRaises(AssertionError):
                    verify_multifragment_evidence(requested, preparation, result)

    def test_multifragment_evidence_recomputes_partition_and_cell_sums(self):
        requested, preparation, original = self._multifragment_evidence()
        for failure in ('membership', 'fingerprint', 'energy_sum', 'population_sum', 'orbital_roles', 'bath'):
            result = copy.deepcopy(original)
            with self.subTest(failure=failure):
                if failure == 'membership':
                    result['fragment_results'][1]['orbital_indices'] = [0, 3]
                elif failure == 'fingerprint':
                    result['fragment_partition_sha256'] = 'different'
                elif failure == 'energy_sum':
                    result['fragment_results'][1]['energy_contribution'] += 0.5
                elif failure == 'population_sum':
                    result['fragment_results'][1]['impurity_electron_population'] += 0.5
                elif failure == 'orbital_roles':
                    result['fragment_results'][1]['virtual_orbital_indices'] = [2]
                else:
                    result['bath_policy'] = 'gamma_full_cell_no_environment'
                with self.assertRaises(AssertionError):
                    verify_multifragment_evidence(requested, preparation, result)

    def test_rank_rejection_requires_known_failure_and_unavailable_final_energy(self):
        report = {'execution_status': 'failed', 'structured_results': {
            'energy': None, 'final_energy': None,
            'periodic_dmet': {'failure_stage': 'native_dmet', 'converged': False,
                             'energy_available': False, 'energy': None,
                             'message': 'Fragment embedding dimension exceeds its environment'},
            'quality_checks': [{'id': 'execution', 'observed': False, 'operator': 'equal',
                                'expected': True, 'required': True}],
        }}
        evidence = verify_rank_rejection(report)
        self.assertTrue(evidence['passed'])
        self.assertFalse(evidence['scientific_success'])
        with self.subTest('failed calculation must not expose a final energy'):
            unsafe = copy.deepcopy(report)
            unsafe['structured_results']['final_energy'] = -1.8
            with self.assertRaises(AssertionError):
                verify_rank_rejection(unsafe)
        with self.subTest('unrelated failures cannot satisfy the expected rank rejection'):
            unrelated = copy.deepcopy(report)
            unrelated['structured_results']['periodic_dmet']['message'] = 'Some other error'
            with self.assertRaises(AssertionError):
                verify_rank_rejection(unrelated)

    def test_worker_environment_excludes_ambient_preview(self):
        with patch.dict('os.environ', {'PYTHONPATH': '/legacy/libdmet_preview',
                                      'OMP_NUM_THREADS': '32'}):
            environment = worker_environment(Path('/new/libdmet2'), Path('/scratch'))
        self.assertEqual(environment['PYTHONPATH'], '/new/libdmet2')
        self.assertEqual(environment['OMP_NUM_THREADS'], '1')
        self.assertEqual(environment['OPENBLAS_NUM_THREADS'], '1')
        self.assertEqual(environment['MKL_NUM_THREADS'], '1')
        self.assertEqual(environment['PYTHONDONTWRITEBYTECODE'], '1')

    def test_source_identity_detects_content_changes_and_ignores_bytecode(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            package = source / 'libdmet'
            package.mkdir()
            module = package / '__init__.py'
            module.write_text('version = 1\n')
            first = source_identity(source)
            (package / 'cache.pyc').write_bytes(b'bytecode')
            self.assertEqual(first, source_identity(source))
            module.write_text('version = 2\n')
            self.assertNotEqual(first['python_source_sha256'],
                                source_identity(source)['python_source_sha256'])

    def test_renamed_source_identity_excludes_legacy_package(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            for namespace in ('libdmet', 'libdmet2'):
                (source / namespace).mkdir()
                (source / namespace / '__init__.py').write_text('version = 1\n')
            identity = source_identity(source, 'libdmet2')
            self.assertEqual(identity['namespace'], 'libdmet2')
            self.assertEqual(identity['python_file_count'], 1)
            (source / 'libdmet' / '__init__.py').write_text('legacy changed\n')
            self.assertEqual(identity, source_identity(source, 'libdmet2'))
            self.assertNotEqual(identity['python_source_sha256'],
                                source_identity(source, 'libdmet')['python_source_sha256'])

    def test_namespace_selection_preserves_upstream_and_requires_new_provider(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            upstream = ['hubbard_1d_rhf']
            self.assertEqual(select_namespace(source, upstream), 'libdmet')
            (source / 'libdmet2').mkdir()
            self.assertEqual(select_namespace(source, upstream), 'libdmet2')
            (source / 'libdmet').mkdir()
            self.assertEqual(select_namespace(source, upstream), 'libdmet')
            self.assertEqual(select_namespace(source, upstream, 'libdmet2'), 'libdmet2')
            for kind in ('adapter_gamma_h2_fci', 'workflow_h2_fci', 'workflow_h2_ccsd',
                         'coexistence_legacy_first', 'coexistence_libdmet2_first'):
                self.assertEqual(select_namespace(source, upstream + [kind]), 'libdmet2')
                with self.assertRaisesRegex(ValueError, 'require --namespace libdmet2'):
                    select_namespace(source, [kind], 'libdmet')

    def test_namespace_audit_rejects_shared_objects_and_wrong_origins(self):
        roots = {'libdmet': Path('/old/libdmet'), 'libdmet2': Path('/new/libdmet2')}
        modules = {name: SimpleNamespace(__file__=str(root / '__init__.py'))
                   for name, root in roots.items()}
        audit = namespace_isolation(modules, roots)
        self.assertEqual(audit['cross_namespace_aliases'], [])
        self.assertEqual(audit['packages']['libdmet']['module_count'], 1)
        with self.subTest('alias across differently named submodules'):
            shared = SimpleNamespace()
            modules['libdmet.utility'] = shared
            modules['libdmet2.other_utility'] = shared
            with self.assertRaisesRegex(AssertionError, 'share a module object'):
                namespace_isolation(modules, roots)
            del modules['libdmet.utility'], modules['libdmet2.other_utility']
        with self.subTest('wrong source file'):
            modules['libdmet2.solver'] = SimpleNamespace(__file__='/old/libdmet/solver.py')
            with self.assertRaisesRegex(AssertionError, 'outside'):
                namespace_isolation(modules, roots)

    def test_coexistence_requires_legacy_instead_of_silently_skipping(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('pyscf_agent.providers.libdmet.availability.libdmet_availability',
                       return_value={'available': False, 'reason': 'legacy missing'}), \
                 patch('pyscf_agent.providers.libdmet2.availability.libdmet2_availability',
                       return_value={'available': True}), \
                 patch('tools.verify_libdmet2.importlib.import_module') as imports:
                with self.assertRaisesRegex(RuntimeError, 'legacy missing'):
                    coexistence_benchmark(CASES['coexistence_legacy_first'], Path(root) / 'out.json',
                                          namespace='libdmet2', source=Path(root))
            imports.assert_not_called()

    def test_coexistence_worker_does_not_preimport_either_namespace(self):
        with tempfile.TemporaryDirectory() as root:
            for case in ('coexistence_legacy_first', 'coexistence_libdmet2_first'):
                output = Path(root) / (case + '.json')
                with patch('tools.verify_libdmet2.coexistence_benchmark',
                           return_value={'passed': True}) as benchmark, \
                     patch('tools.verify_libdmet2.importlib.import_module') as imports:
                    self.assertEqual(run_worker(case, output, namespace='libdmet2', source=Path(root)), 0)
                imports.assert_not_called()
                benchmark.assert_called_once_with(CASES[case], output,
                                                  namespace='libdmet2', source=Path(root))

    def test_worker_rejects_a_different_installed_source(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'requested'
            output = Path(root) / 'worker.json'
            other = SimpleNamespace(__version__='0.5',
                                    __file__=str(Path(root) / 'other/libdmet2/__init__.py'))
            with patch('tools.verify_libdmet2.importlib.import_module', return_value=other) as imports:
                code = run_worker('hubbard_1d_rhf', output,
                                  namespace='libdmet2', source=source)
            self.assertEqual(code, 1)
            imports.assert_called_once_with('libdmet2')
            evidence = json.loads(output.read_text())
            self.assertFalse(evidence['passed'])
            self.assertEqual(evidence['namespace'], 'libdmet2')
            self.assertEqual(evidence['reference']['module'], 'libdmet2.dmet.test.test_rdmet')
            self.assertIn('--source-root selects', evidence['error'])

    def test_namespaced_provider_request_is_forwarded_to_worker(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'source'
            module = source / 'libdmet2' / 'dmet' / 'rdmet.py'
            module.parent.mkdir(parents=True)
            module.write_text('# namespaced fixture\n')
            report = Path(root) / 'report'
            with patch('tools.verify_libdmet2.subprocess.run',
                       side_effect=subprocess.TimeoutExpired('benchmark', 0.1)) as run:
                main(['--source-root', str(source), '--output', str(report),
                      '--case', 'workflow_h2_fci', '--timeout', '0.1'])
            command = run.call_args.args[0]
            self.assertEqual(command[command.index('--namespace') + 1], 'libdmet2')
            self.assertEqual(command[command.index('--source-root') + 1], str(source.resolve()))
            data = json.loads((report / 'summary.json').read_text())
            self.assertEqual(data['namespace'], 'libdmet2')
            self.assertEqual(data['source']['namespace'], 'libdmet2')
            self.assertEqual(data['cases'][0]['namespace'], 'libdmet2')

    def test_timeout_persists_failure_and_removes_scratch(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'source'
            module = source / 'libdmet' / 'dmet' / 'rdmet.py'
            module.parent.mkdir(parents=True)
            module.write_text('# test fixture\n')
            report = Path(root) / 'report'
            with patch('tools.verify_libdmet2.subprocess.run',
                       side_effect=subprocess.TimeoutExpired('benchmark', 0.1)) as run:
                code = main(['--source-root', str(source), '--output', str(report),
                             '--case', 'hubbard_1d_rhf', '--timeout', '0.1'])
            self.assertEqual(code, 1)
            data = json.loads((report / 'summary.json').read_text())
            self.assertFalse(data['passed'])
            self.assertEqual(data['cases'][0]['status'], 'timed_out')
            self.assertFalse(Path(data['cases'][0]['work_dir']).exists())
            self.assertEqual(run.call_args.kwargs['timeout'], 0.1)
            self.assertNotEqual(run.call_args.kwargs['cwd'], source)
            self.assertEqual(data['namespace'], 'libdmet')

    def test_existing_evidence_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'source'
            module = source / 'libdmet' / 'dmet' / 'rdmet.py'
            module.parent.mkdir(parents=True)
            module.write_text('# test fixture\n')
            report = Path(root) / 'report'
            report.mkdir()
            summary = report / 'summary.json'
            summary.write_text('{"original": true}\n')
            with self.assertRaises(SystemExit):
                main(['--source-root', str(source), '--output', str(report)])
            self.assertEqual(json.loads(summary.read_text()), {'original': True})


if __name__ == '__main__':
    unittest.main()
