from __future__ import annotations

import unittest
from unittest import mock

from computational_study_agent.cli import build_parser as build_study_parser

from pyscf_agent.executors import LocalExecutor
from pyscf_agent.executors.factory import create_task_executor
from pyscf_agent.cli import build_parser as build_calculation_parser
from pyscf_agent.web.server import build_parser as build_web_parser


class ExecutorFactoryTests(unittest.TestCase):
    def test_default_local_target_selects_supervision_only_with_a_time_limit(self):
        from pyscf_agent.executors import LocalProcessExecutor

        args = build_calculation_parser().parse_args(('request',))
        self.assertEqual(args.executor, 'local')
        self.assertIsInstance(create_task_executor(args.executor), LocalExecutor)
        executor = create_task_executor(args.executor, local_wall_time_seconds=3)
        self.assertIsInstance(executor, LocalProcessExecutor)
        self.assertEqual(executor.describe()['wall_time_seconds'], 3)

    @mock.patch('pyscf_agent.executors.factory.SshSlurmExecutor.from_config')
    def test_remote_factory_requires_and_forwards_the_web_profile(self, from_config):
        with self.assertRaisesRegex(ValueError, '--remote is required'):
            create_task_executor('remote')
        args = build_web_parser().parse_args(('--executor', 'remote', '--remote', 'amarel'))
        self.assertEqual(args.executor, 'remote')
        self.assertEqual(args.remote, 'amarel')
        result = create_task_executor(
            args.executor, remote_profile=args.remote, remote_config='/client/remote.ini',
        )
        self.assertIs(result, from_config.return_value)
        from_config.assert_called_once_with('amarel', '/client/remote.ini')

    def test_study_parser_accepts_direct_slurm_target(self):
        args = build_study_parser().parse_args((
            'study.json',
            '--executor',
            'slurm',
            '--slurm-config',
            '/cluster/slurm.ini',
            '--slurm-profile',
            'amarel',
        ))

        self.assertEqual(args.executor, 'slurm')
        self.assertEqual(args.slurm_config, '/cluster/slurm.ini')
        self.assertEqual(args.slurm_profile, 'amarel')


if __name__ == '__main__':
    unittest.main()
