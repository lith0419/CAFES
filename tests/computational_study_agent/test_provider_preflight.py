"""Local Studies stop at preparation when a required optional provider is missing."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from computational_study_agent import StudyApplicationService
from computational_study_agent.application.types import StudyApplicationValidationError
from computational_study_agent.planner import build_study_plan
from computational_study_agent.provider_preflight import (
    required_providers, runs_locally, unavailable_provider_issues,
)
from pyscf_agent.executors import LocalExecutor, LocalProcessExecutor
from tests.pyscf_agent.test_libdmet2_model_routing import model_request


def study_spec(provider):
    request = model_request()
    return {'name': 'provider-preflight', 'system_type': 'model_hamiltonian',
            'base_model_spec': request['model_hamiltonian']['spec'],
            'base_task': {'solver': request['solver'], 'embedding': {'provider': provider}},
            'sweep': {'U': [2, 4]}, 'observables': ['energy']}


def missing(provider_id):
    return {'available': False, 'reason': 'Missing optional dependency: fixture.'}


def present(provider_id):
    return {'available': True, 'model_dmet_available': True, 'reason': ''}


class Executor:
    def __init__(self, executor_id):
        self.executor_id = executor_id

    def describe(self):
        return {'executor_id': self.executor_id}


class ProviderPreflightTests(unittest.TestCase):
    def test_required_provider_comes_from_the_compiled_workflow(self):
        for provider, expected in (('libdmet', 'provider.libdmet'), ('libdmet2', 'provider.libdmet2')):
            with self.subTest(provider=provider):
                plan = build_study_plan(study_spec(provider))
                required = required_providers(plan.cases)
                self.assertEqual(set(required), {expected})
                self.assertEqual(len(required[expected]['case_ids']), 2)
                self.assertEqual(required[expected]['task_types'], {'model_hamiltonian'})

    def test_preflight_only_reuses_a_matching_in_memory_compilation(self):
        plan = StudyApplicationService().prepare_plan(study_spec('libdmet')).plan
        with mock.patch('computational_study_agent.task_input.CalculationApplicationService') as service:
            self.assertEqual(set(required_providers(plan.cases)), {'provider.libdmet'})
            service.assert_not_called()
        plan.cases[0].request['embedding']['provider'] = 'libdmet2'
        self.assertEqual(set(required_providers(plan.cases)), {'provider.libdmet', 'provider.libdmet2'})

    def test_missing_provider_gives_one_error_with_install_hint(self):
        plan = build_study_plan(study_spec('libdmet'))
        issues = unavailable_provider_issues(plan.cases, availability=missing)
        self.assertEqual([issue.code for issue in issues], ['provider_unavailable'])
        self.assertIn('libDMET is required by 2 cases', issues[0].message)
        self.assertIn('pip install', issues[0].message)
        self.assertEqual(unavailable_provider_issues(plan.cases, availability=present), [])

    def test_model_dmet_needs_the_libdmet2_model_driver(self):
        plan = build_study_plan(study_spec('libdmet2'))
        partial = lambda _: {'available': True, 'model_dmet_available': False, 'reason': ''}
        issues = unavailable_provider_issues(plan.cases, availability=partial)
        self.assertEqual(len(issues), 1)
        self.assertIn('libDMET2', issues[0].message)

    def test_only_local_targets_are_checked(self):
        self.assertTrue(runs_locally(None))
        self.assertTrue(runs_locally(LocalExecutor()))
        self.assertTrue(runs_locally(LocalProcessExecutor()))
        self.assertFalse(runs_locally(LocalExecutor(request_runner=mock.Mock())))
        self.assertFalse(runs_locally(LocalProcessExecutor(python_executable='/other-venv/bin/python')))
        self.assertTrue(runs_locally(Executor('local-process')))
        self.assertFalse(runs_locally(Executor('slurm')))

    def test_prepare_study_stops_before_saving_a_local_study(self):
        with tempfile.TemporaryDirectory() as root, mock.patch(
            'computational_study_agent.provider_preflight._availability', missing,
        ):
            service = StudyApplicationService(task_executor=Executor('local-process'))
            with self.assertRaises(StudyApplicationValidationError) as raised:
                service.prepare_study(study_spec('libdmet'), work_dir=root)
            self.assertEqual(raised.exception.stage, 'provider_availability')
            self.assertEqual(list(Path(root).iterdir()), [])
            remote = StudyApplicationService(task_executor=Executor('slurm'))
            prepared = remote.prepare_study(study_spec('libdmet'), work_dir=root)
            self.assertTrue((Path(root) / prepared['study_id'] / 'study-plan.json').is_file())


if __name__ == '__main__':
    unittest.main()
