from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyscf_agent.executors.remote_config import (
    RemoteConfigurationError,
    load_remote_profile,
    resolve_remote_config_path,
)


def _remote_config_text() -> str:
    return '''
[remote:amarel]
host = amarel.example.edu
port = 22
username = scientist
private_key = ~/.ssh/id_ed25519
known_hosts = ~/.ssh/known_hosts
strict_host_key_checking = true
connect_timeout_seconds = 12
remote_python = /cluster/env/bin/python
remote_slurm_config = /cluster/config/server-slurm.ini
remote_slurm_profile = amarel
expected_cluster_id = amarel
runtime_identity_file = runtime-identity.json
require_runtime_match = true
local_source_root = ..
deployment_base_python = /cluster/env/bin/python
deployment_base_slurm_profile = amarel
poll_interval_seconds = 9
wait_timeout_seconds = 0
report_propagation_timeout_seconds = 75
control_persist_seconds = 300
'''


class RemoteConfigurationTests(unittest.TestCase):
    def test_named_remote_profiles_and_missing_selection(self):
        text = _remote_config_text() + '''

[remote:secondary]
host = secondary.example.edu
username = scientist
private_key = ~/.ssh/id_ed25519
remote_python = /secondary/env/bin/python
remote_slurm_config = /secondary/config/server-slurm.ini
remote_slurm_profile = secondary
expected_cluster_id = secondary
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'remote.ini'
            path.write_text(text, encoding='utf-8')
            profile = load_remote_profile('amarel', str(path))
            secondary = load_remote_profile('secondary', str(path))
            with self.assertRaisesRegex(RemoteConfigurationError, 'remote:other'):
                load_remote_profile('other', str(path))
            with patch.dict(os.environ, PYSCF_AGENT_REMOTE_CONFIG=str(path)):
                self.assertEqual(resolve_remote_config_path(), path.resolve())

        self.assertEqual(profile.profile_id, 'amarel')
        self.assertEqual(profile.host, 'amarel.example.edu')
        self.assertEqual(profile.remote_python, '/cluster/env/bin/python')
        self.assertEqual(
            profile.remote_slurm_config,
            '/cluster/config/server-slurm.ini',
        )
        self.assertEqual(profile.remote_slurm_profile, 'amarel')
        self.assertEqual(profile.expected_cluster_id, 'amarel')
        self.assertTrue(profile.require_runtime_match)
        self.assertEqual(
            profile.runtime_identity_file,
            str((path.parent / 'runtime-identity.json').resolve()),
        )
        self.assertEqual(profile.local_source_root, str(path.parent.parent.resolve()))
        self.assertEqual(profile.deployment_base_python, '/cluster/env/bin/python')
        self.assertEqual(profile.deployment_base_slurm_profile, 'amarel')
        self.assertIsNone(profile.wait_timeout_seconds)
        self.assertEqual(profile.report_propagation_timeout_seconds, 75)
        self.assertEqual(profile.control_persist_seconds, 300)
        self.assertEqual(secondary.remote_slurm_profile, 'secondary')
        self.assertEqual(secondary.expected_cluster_id, 'secondary')


class DefaultConfigurationLocationTests(unittest.TestCase):
    """init-config writes under the home directory; the readers must find it."""

    def _isolated(self, home, cwd):
        environment = {key: value for key, value in os.environ.items()
                       if key not in ('PYSCF_AGENT_REMOTE_CONFIG', 'PYSCF_AGENT_SLURM_CONFIG')}
        environment['HOME'] = str(home)
        previous = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, previous)
        patcher = patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_init_config_output_is_the_default_read_location(self):
        from pyscf_agent.configure import main
        from pyscf_agent.executors.slurm_config import resolve_slurm_config_path
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as work:
            home, work = Path(home).resolve(), Path(work).resolve()
            self._isolated(home, work)
            with self.assertRaisesRegex(RemoteConfigurationError, 'init-config remote'):
                load_remote_profile('amarel')
            self.assertEqual(main(['init-config', 'remote']), 0)
            self.assertEqual(main(['init-config', 'server-slurm']), 0)
            self.assertEqual(resolve_remote_config_path(), home / '.pyscf-agent' / 'remote.ini')
            self.assertEqual(resolve_slurm_config_path(), home / '.pyscf-agent' / 'server-slurm.ini')

            (work / '.pyscf-agent').mkdir()
            local = work / '.pyscf-agent' / 'remote.ini'
            local.write_text(_remote_config_text(), encoding='utf-8')
            self.assertEqual(resolve_remote_config_path(), local)
            self.assertEqual(load_remote_profile('amarel').host, 'amarel.example.edu')


if __name__ == '__main__':
    unittest.main()
