from __future__ import annotations

import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyscf_agent import configure


class EnvironmentConfigureTests(unittest.TestCase):
    def test_initializes_private_sourceable_llm_environment_without_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / 'llm.env.template'
            destination = root / 'llm.env'
            template.write_text(
                'export PYSCF_AGENT_LLM_MODEL=""\n',
                encoding='utf-8',
            )

            output, created = configure.initialize_llm_environment(
                destination,
                template_path=template,
            )
            destination.write_text('private-value\n', encoding='utf-8')
            second_output, second_created = configure.initialize_llm_environment(
                destination,
                template_path=template,
            )

            self.assertTrue(created)
            self.assertFalse(second_created)
            self.assertEqual(output, destination.resolve())
            self.assertEqual(second_output, destination.resolve())
            self.assertEqual(destination.read_text(encoding='utf-8'), 'private-value\n')
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)

    def test_detects_conda_from_prefix_metadata(self):
        with tempfile.TemporaryDirectory() as prefix, \
                mock.patch.dict('os.environ', {'CONDA_PREFIX': '/opt/conda'}):
            self.assertFalse(configure.is_conda_environment(prefix=prefix))  # A venv made from Conda.
            (Path(prefix) / 'conda-meta').mkdir()
            self.assertTrue(configure.is_conda_environment(prefix=prefix))

    def test_conda_installs_only_missing_binary_dependencies_before_editable_install(self):
        packages = ('pillow', 'spglib', 'h5py')
        conda = '/opt/conda/bin/conda'
        for missing, one_by_one, count in ((packages, False, 1), ((), False, 0), (packages, True, 3)):
            with self.subTest(missing=missing, one_by_one=one_by_one):
                commands = configure.install_commands(
                    conda_mode=True, conda_command=conda, conda_packages=missing, one_by_one=one_by_one,
                )
                self.assertEqual(len(commands), count + 2)
                self.assertEqual(commands[count][1:4], ('-m', 'pip', 'install'))
                for command in commands[:count]:
                    self.assertEqual(command[:2], (conda, 'install'))
                    for option in ('--freeze-installed', '--strict-channel-priority',
                                   '--override-channels', 'current_repodata.json'):
                        self.assertIn(option, command)
                if one_by_one:
                    self.assertEqual(tuple(cmd[-1] for cmd in commands[:count]), packages)
                elif missing:
                    self.assertLessEqual(set(missing), set(commands[0]))
                for option in ('--no-deps', '--no-build-isolation', '-e'):
                    self.assertIn(option, commands[-1])

    def test_non_conda_install_prefers_binary_dependencies(self):
        commands = configure.install_commands(conda_mode=False)

        self.assertEqual(len(commands), 1)
        self.assertIn('--prefer-binary', commands[0])
        self.assertIn('-e', commands[0])
        self.assertNotIn('--no-deps', commands[0])

    def test_cli_configuration_and_install_options(self):
        parser = configure.build_parser()
        for arguments, expected in (
            (('install',), {'one_by_one': True}),
            (('install', '--batch'), {'one_by_one': False}),
            (('check', '--role', 'local'), {'role': 'local'}),
            (('install', '--role', 'server', '--dry-run'), {'role': 'server'}),
            (('init-llm',), {'command': 'init-llm', 'output': 'llm.env'}),
            (('init-config', 'remote', '--output', 'remote.ini'),
             {'command': 'init-config', 'kind': 'remote', 'output': 'remote.ini'}),
        ):
            with self.subTest(arguments=arguments):
                args = parser.parse_args(arguments)
                for key, value in expected.items():
                    self.assertEqual(getattr(args, key), value)

    def test_packaged_templates_are_available_without_source_config_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            remote_path, _ = configure.initialize_configuration(
                'remote',
                Path(directory) / 'remote.ini',
            )
            server_path, _ = configure.initialize_configuration(
                'server-slurm',
                Path(directory) / 'server-slurm.ini',
            )

            self.assertIn('[remote:mycluster]', remote_path.read_text(encoding='utf-8'))
            self.assertIn('[server:mycluster]', server_path.read_text(encoding='utf-8'))

    @mock.patch('pyscf_agent.configure.shutil.which', return_value='/opt/miniconda/bin/conda')
    def test_configured_conda_wins_over_the_one_on_path(self, which):
        configured = configure.conda_executable(environ={'CONDA_EXE': '/srv/miniconda/bin/conda'})
        self.assertEqual(configured, '/srv/miniconda/bin/conda')
        which.assert_not_called()
        self.assertEqual(configure.conda_executable(environ={}), '/opt/miniconda/bin/conda')
        which.assert_called_once_with('conda')


if __name__ == '__main__':
    unittest.main()
