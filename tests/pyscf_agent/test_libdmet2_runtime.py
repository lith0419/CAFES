from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from pyscf_agent.providers.libdmet2 import LibDMET2ExecutionError
from pyscf_agent.providers.libdmet2 import adapter, model_adapter, model_finite_graph, runtime


class LibDMET2RuntimeTests(unittest.TestCase):
    def test_routes_share_process_lock_and_public_error_type(self):
        # Separate route locks would allow one native cwd/stdout context to
        # overwrite another. Keep the process-wide synchronization contract.
        for driver in (adapter, model_adapter, model_finite_graph):
            with self.subTest(driver=driver.__name__):
                self.assertIs(driver.NATIVE_EXECUTION_LOCK, runtime.NATIVE_EXECUTION_LOCK)
                self.assertIs(driver.LibDMET2ExecutionError, LibDMET2ExecutionError)
        self.assertIs(LibDMET2ExecutionError, runtime.LibDMET2ExecutionError)

    def test_nested_context_failure_restores_process_streams_and_relative_integrals(self):
        old_cwd, old_stdout, old_stderr = Path.cwd(), sys.stdout, sys.stderr
        streams = [io.StringIO() for _ in range(3)]
        mean_field = SimpleNamespace(stdout=streams[0], cell=SimpleNamespace(stdout=streams[1]),
            with_df=SimpleNamespace(stdout=streams[2], _cderi=Path('integrals.h5')))
        outer_output, inner_output = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as directory, runtime.NATIVE_EXECUTION_LOCK:
            outer, inner = Path(directory) / 'outer', Path(directory) / 'inner'
            outer.mkdir()
            inner.mkdir()
            with self.assertRaisesRegex(RuntimeError, 'outer failure'):
                with runtime.native_context(outer, mean_field, outer_output):
                    print('outer stdout')
                    self.assertEqual(mean_field.with_df._cderi, str(old_cwd / 'integrals.h5'))
                    with self.assertRaisesRegex(RuntimeError, 'inner failure'):
                        with runtime.native_context(inner, mean_field, inner_output):
                            self.assertEqual(Path.cwd(), inner.resolve())
                            for item in (mean_field, mean_field.cell, mean_field.with_df):
                                self.assertIs(item.stdout, inner_output)
                            print('inner stderr', file=sys.stderr)
                            raise RuntimeError('inner failure')
                    self.assertEqual(Path.cwd(), outer.resolve())
                    self.assertIs(sys.stdout, outer_output)
                    self.assertIs(sys.stderr, outer_output)
                    self.assertIs(mean_field.with_df.stdout, outer_output)
                    self.assertEqual(mean_field.with_df._cderi, str(old_cwd / 'integrals.h5'))
                    raise RuntimeError('outer failure')
        self.assertEqual(Path.cwd(), old_cwd)
        self.assertIs(sys.stdout, old_stdout)
        self.assertIs(sys.stderr, old_stderr)
        for item, original in zip((mean_field, mean_field.cell, mean_field.with_df), streams):
            self.assertIs(item.stdout, original)
        self.assertEqual(mean_field.with_df._cderi, Path('integrals.h5'))
        self.assertIn('outer stdout', outer_output.getvalue())
        self.assertIn('inner stderr', inner_output.getvalue())

    def test_model_context_without_density_fitting_restores_on_success(self):
        old_cwd = Path.cwd()
        stream, output = io.StringIO(), io.StringIO()
        mean_field = SimpleNamespace(stdout=stream, cell=SimpleNamespace(stdout=stream))
        with tempfile.TemporaryDirectory() as directory, runtime.NATIVE_EXECUTION_LOCK:
            with runtime.native_context(directory, mean_field, output):
                self.assertIs(mean_field.stdout, output)
                self.assertEqual(Path.cwd(), Path(directory).resolve())
        self.assertEqual(Path.cwd(), old_cwd)
        self.assertIs(mean_field.stdout, stream)
        self.assertIs(mean_field.cell.stdout, stream)

    def test_checkpoint_collection_keeps_route_kinds_and_diagnostic_only_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'nested').mkdir()
            for name in ('b.h5', 'a.hdf5', 'nested/failure-evidence.json', 'output.log', 'array.npy'):
                (root / name).write_text('fixture')
            expected = sorted(str(root / name) for name in ('b.h5', 'a.hdf5', 'nested/failure-evidence.json'))
            for kind in ('periodic_dmet_checkpoint', 'dmet_checkpoint'):
                with self.subTest(kind=kind):
                    items = runtime.checkpoint_files(root, kind=kind)
                    self.assertEqual([item['path'] for item in items], expected)
                    self.assertEqual(items, [{'kind': kind, 'provider': 'libdmet2', 'path': path,
                                              'restart_supported': False} for path in expected])


if __name__ == '__main__':
    unittest.main()
