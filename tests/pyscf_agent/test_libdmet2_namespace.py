from __future__ import annotations

import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from tools.package_libdmet2_namespace import REWRITER_VERSION, build_namespace_wheel


ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / 'tools/package_libdmet2_namespace.py'


def _source(root):
    files = {
        'LICENSE': 'GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n',
        'README.md': 'Upstream libdmet documentation stays unchanged.\n',
        'libdmet/__init__.py': '__version__ = "0.5"\n',
        'libdmet/dmet/__init__.py': '',
        'libdmet/dmet/rdmet.py': (
            'from libdmet.solver.fci_solver import FCI\n'
            'class RDMET:\n'
            '    solver = FCI\n'
            '    def nested(self):\n'
            '        from libdmet.lo.make_lo import get_iao\n'
            '        return get_iao()\n'),
        'libdmet/basis/__init__.py': '',
        'libdmet/basis/trans_1e.py': (
            '# SPDX-License-Identifier: Apache-2.0\n'
            '# libdmet comments are preserved\n'),
        'libdmet/lo/__init__.py': '',
        'libdmet/lo/make_lo.py': (
            '"""Example: from libdmet.lo.make_lo import get_iao"""\n'
            'import libdmet.mean_field.helper as helper\n'
            'def get_iao():\n'
            '    return helper.answer\n'),
        'libdmet/mean_field/__init__.py': '',
        'libdmet/mean_field/helper.py': 'answer = 42\n',
        'libdmet/solver/__init__.py': '',
        'libdmet/solver/fci_solver.py': '# SPDX-License-Identifier: BSD-3-Clause\nclass FCI:\n    pass\n',
        'libdmet/solver/cc_solver.py': 'class CCSolver:\n    pass\n',
        'libdmet/lo/test/source_test.py': 'from libdmet.lo.make_lo import get_iao\n',
        'libdmet/lo/test/reference.pos': '0 1 2\nlibdmet generated structure\n',
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode('utf-8'))
    return root


def _snapshot(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob('*') if path.is_file()}


class LibDmet2NamespaceTests(unittest.TestCase):
    def test_reproducible_wheel_resources_license_and_unchanged_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'one')
            cache = source / 'libdmet/__pycache__/ignored.pyc'
            cache.parent.mkdir()
            cache.write_bytes(b'cache')
            before = _snapshot(source)
            relocated = root / 'different-location/two'
            shutil.copytree(source, relocated)
            first = build_namespace_wheel(source, root / 'wheel-one')
            second = build_namespace_wheel(relocated, root / 'wheel-two')
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(before, _snapshot(source))
            self.assertEqual(first, build_namespace_wheel(source, root / 'wheel-one'))
            with zipfile.ZipFile(first) as wheel:
                names = wheel.namelist()
                self.assertFalse(any(name.startswith('libdmet/') for name in names))
                self.assertFalse(any('__pycache__' in name for name in names))
                self.assertEqual(wheel.read('libdmet2/lo/test/reference.pos'),
                                 before['libdmet/lo/test/reference.pos'])
                self.assertIn(b'from libdmet2.lo', wheel.read('libdmet2/lo/test/source_test.py'))
                manifest = json.loads(wheel.read('libdmet2/_namespace_manifest.json'))
                self.assertEqual(manifest['namespace'], 'libdmet2')
                self.assertEqual(manifest['upstream_version'], '0.5')
                self.assertEqual(manifest['rewriter_version'], '2')
                self.assertEqual(manifest['distribution_version'],
                                 '0.5+namespace.2.' + manifest['source_sha256'][:12])
                dist = 'cafes_libdmet2-' + manifest['distribution_version'] + '.dist-info/'
                self.assertEqual(wheel.read(dist + 'licenses/LICENSE'), before['LICENSE'])
                self.assertEqual(wheel.read(dist + 'UPSTREAM_README.md'), before['README.md'])
                self.assertEqual(wheel.read(dist + 'top_level.txt'), b'libdmet2\n')
                metadata = BytesParser().parsebytes(wheel.read(dist + 'METADATA'))
                self.assertEqual(metadata['Metadata-Version'], '2.4')
                self.assertEqual(metadata.get_all('License-Expression'), ['GPL-3.0-only'])
                self.assertEqual(metadata.get_all('License-File'), ['LICENSE'])
                for relative in ('basis/trans_1e.py', 'solver/fci_solver.py'):
                    self.assertEqual(wheel.read('libdmet2/' + relative), before['libdmet/' + relative])
                self.assertIn(('Generator: pyscf-agent-libdmet2-namespace-' + REWRITER_VERSION + '\n').encode(),
                              wheel.read(dist + 'WHEEL'))
                rows = list(csv.reader(io.StringIO(wheel.read(dist + 'RECORD').decode())))
                self.assertEqual({row[0] for row in rows}, set(names))
                for name, checksum, size in rows:
                    if name.endswith('/RECORD'):
                        self.assertEqual((checksum, size), ('', ''))
                        continue
                    payload = wheel.read(name)
                    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b'=').decode()
                    self.assertEqual(checksum, 'sha256=' + digest)
                    self.assertEqual(size, str(len(payload)))

    def test_standalone_cli_uses_only_standard_library_and_does_not_import_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'source')
            init = source / 'libdmet/__init__.py'
            init.write_text(init.read_text() + 'raise RuntimeError("source must not be imported")\n')
            before = _snapshot(source)
            command = [sys.executable, '-I', '-S', '-B', str(BUILDER),
                       '--source-root', str(source), '--output', str(root / 'cli-wheel')]
            completed = subprocess.run(command, cwd=root, text=True, capture_output=True, timeout=20)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            wheel = Path(completed.stdout.strip())
            self.assertTrue(wheel.is_file())
            self.assertEqual(before, _snapshot(source))
            expected = build_namespace_wheel(source, root / 'api-wheel')
            self.assertEqual(wheel.read_bytes(), expected.read_bytes())
            repeated = subprocess.run(command, cwd=root, text=True, capture_output=True, timeout=20)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertEqual(completed.stdout, repeated.stdout)
            self.assertFalse((ROOT / 'pyscf_agent/providers/libdmet2/package_namespace.py').exists())

    def test_missing_namespace_hint_points_to_checkout_tool(self):
        from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
        with patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=None):
            result = libdmet2_availability()
        self.assertFalse(result['available'])
        self.assertIn('CAFES source checkout', result['reason'])
        self.assertIn('python tools/package_libdmet2_namespace.py --source-root PATH --output DIR', result['reason'])
        self.assertNotIn('python -m pyscf_agent', result['reason'])

    def test_runtime_discovery_retains_old_and_new_rewriter_manifest_versions(self):
        from pyscf_agent.providers.libdmet2.availability import libdmet2_availability
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheel_path = build_namespace_wheel(_source(root / 'source'), root / 'output')
            with zipfile.ZipFile(wheel_path) as wheel:
                wheel.extractall(root / 'installed')
            package = root / 'installed/libdmet2'
            manifest_path = package / '_namespace_manifest.json'
            manifest = json.loads(manifest_path.read_text())
            spec = SimpleNamespace(origin=str(package / '__init__.py'))
            for version in ('1', '2'):
                with self.subTest(rewriter_version=version):
                    manifest['rewriter_version'] = version
                    manifest['distribution_version'] = '0.5+namespace.' + version + '.' + manifest['source_sha256'][:12]
                    manifest_path.write_text(json.dumps(manifest))
                    with patch('pyscf_agent.providers.libdmet2.availability._spec', return_value=spec), \
                            patch('pyscf_agent.providers.libdmet2.availability.sys', SimpleNamespace(modules={})):
                        result = libdmet2_availability()
                    self.assertTrue(result['available'], result['reason'])
                    self.assertEqual(result['namespace_manifest']['rewriter_version'], version)
                    self.assertEqual(result['namespace_manifest']['distribution_version'], manifest['distribution_version'])

    def test_exact_token_rewrite_preserves_comments_strings_encoding_and_crlf(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'source')
            original = (
                b'# coding: latin-1\r\n'
                b'"""libdmet.lo documentation caf\xe9"""\r\n'
                b'import libdmet.mean_field.helper as helper  # libdmet stays\r\n'
                b'\x0cfrom libdmet.lo import make_lo\r\n'
                b'message = "POSCAR generated from libdmet \\n"\r\n'
                b'libdmet = 1.234\r\n')
            (source / 'libdmet/token_sample.py').write_bytes(original)
            wheel_path = build_namespace_wheel(source, root / 'output')
            with zipfile.ZipFile(wheel_path) as wheel:
                result = wheel.read('libdmet2/token_sample.py')
            expected = original.replace(b'import libdmet.', b'import libdmet2.').replace(
                b'from libdmet.', b'from libdmet2.').replace(b'\r\nlibdmet =', b'\r\nlibdmet2 =')
            self.assertEqual(result, expected)

    def test_legacy_and_renamed_modules_coexist_in_both_import_orders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'source')
            wheel = build_namespace_wheel(source, root / 'output')
            legacy = root / 'legacy/libdmet'
            legacy.mkdir(parents=True)
            (legacy / '__init__.py').write_text('identity = "legacy"\n')
            (legacy / 'unrelated.py').write_text('answer = -1\n')
            code = '''
import importlib, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
for name in sys.argv[3].split(','):
    importlib.import_module(name)
import libdmet, libdmet.unrelated, libdmet2
from libdmet2.dmet.rdmet import RDMET
assert libdmet.identity == 'legacy'
assert libdmet.unrelated.answer == -1
assert libdmet is not libdmet2
assert RDMET().nested() == 42
assert RDMET.__module__ == 'libdmet2.dmet.rdmet'
assert RDMET.solver.__module__ == 'libdmet2.solver.fci_solver'
assert 'libdmet.mean_field.helper' not in sys.modules
assert sys.modules['libdmet2.mean_field.helper'].answer == 42
'''
            for order in ('libdmet,libdmet2.dmet.rdmet', 'libdmet2.dmet.rdmet,libdmet'):
                completed = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(wheel),
                                            str(legacy.parent), order], text=True, capture_output=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_rejects_preview_wrong_api_and_dynamic_namespace_patterns(self):
        mutations = {
            'preview': ('libdmet/dmet/Hubbard.py', b'# old API\n'),
            'wrong_api': ('libdmet/dmet/rdmet.py', b'class NotRDMET: pass\n'),
            'module_string': ('libdmet/dynamic.py', b'name = "libdmet.solver.fci_solver"\n'),
            'bare_module_string': ('libdmet/dynamic.py', b'name = "libdmet"\n'),
            'dynamic_import': ('libdmet/dynamic.py', b'__import__("lib" + "dmet")\n'),
            'importlib': ('libdmet/dynamic.py', b'import importlib as loader\n'),
            'importer_alias': ('libdmet/dynamic.py', b'from builtins import __import__ as loader\n'),
            'compiled': ('libdmet/unsupported.so', b'not actually an extension'),
            'existing_manifest': ('libdmet/_namespace_manifest.json', b'{}'),
        }
        for name, (relative, content) in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                source = _source(root / 'source')
                (source / relative).write_bytes(content)
                with self.assertRaises(ValueError):
                    build_namespace_wheel(source, root / 'output')
                self.assertFalse((root / 'output').exists())

    def test_output_cannot_change_source_or_overwrite_different_wheel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'source')
            with self.assertRaisesRegex(ValueError, 'outside'):
                build_namespace_wheel(source, source / 'generated')
            wheel = build_namespace_wheel(source, root / 'output')
            wheel.write_bytes(b'existing unrelated file')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                build_namespace_wheel(source, root / 'output')
            self.assertEqual(wheel.read_bytes(), b'existing unrelated file')

    def test_rejects_symlink_and_missing_license(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = _source(root / 'source')
            link = source / 'libdmet/link.py'
            link.symlink_to(source / 'libdmet/__init__.py')
            with self.assertRaisesRegex(ValueError, 'Symlinks'):
                build_namespace_wheel(source, root / 'output')
            link.unlink()
            (source / 'LICENSE').unlink()
            with self.assertRaisesRegex(ValueError, 'LICENSE'):
                build_namespace_wheel(source, root / 'output')


if __name__ == '__main__':
    unittest.main()
