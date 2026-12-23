from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyscf_agent.runtime_identity import (
    RuntimeIdentity,
    RuntimeIdentityError,
    build_runtime_identity,
    load_runtime_identity,
    source_files,
)


class RuntimeIdentityTests(unittest.TestCase):
    def test_archive_identity_without_git(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch('pyscf_agent.runtime_identity.subprocess.run', side_effect=FileNotFoundError('git')):
                identity = build_runtime_identity(root, environment_id='archive', release_id='test')
            self.assertEqual(identity.source_revision, 'source-snapshot')

    def test_source_files_skip_run_data_and_identity_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'pyproject.toml').write_text('[project]\nname="demo"\n', encoding='utf-8')
            package = root / 'demo'
            package.mkdir()
            (package / '__init__.py').write_text('VALUE = 1\n', encoding='utf-8')
            ignored = root / 'runs'
            ignored.mkdir()
            (ignored / 'output.log').write_text('ignored\n', encoding='utf-8')
            self.assertEqual(source_files(root), (Path('demo/__init__.py'), Path('pyproject.toml')))
            identity = build_runtime_identity(
                root,
                environment_id='worktree-5872',
                release_id='release-001',
            )
            private = root / '.pyscf-agent'
            private.mkdir()
            path = private / 'identity.json'
            path.write_text(json.dumps(identity.to_dict()), encoding='utf-8')

            loaded = load_runtime_identity(path, required=True)
            self.assertEqual(loaded, identity)
            # Records written before 0.3.1 also carry a source hash.
            self.assertEqual(RuntimeIdentity.from_dict({**identity.to_dict(), 'source_fingerprint': 'old'}), identity)

    def test_rejects_wrong_identity_schema(self):
        with self.assertRaisesRegex(RuntimeIdentityError, 'Unsupported runtime identity'):
            RuntimeIdentity.from_dict({'schema': 'other'})


if __name__ == '__main__':
    unittest.main()
