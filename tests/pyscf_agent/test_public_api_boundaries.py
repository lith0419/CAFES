from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import computational_study_agent
import pyscf_agent
import pyscf_agent.contracts as contracts
import pyscf_agent.registry as registry


REPO_ROOT = Path(__file__).resolve().parents[2]


class PublicApiBoundaryTests(unittest.TestCase):
    def test_package_exports_keep_implementation_details_private(self):
        for module, exports, internal in (
            (pyscf_agent, {
                'CalculationApplicationService', 'PlatformRegistry', 'TaskReport', 'TaskSpec', 'default_registry',
            }, (
                'LocalExecutor', 'append_log', 'build_workflow', 'repair_or_retry', 'result_extractor',
                'runner', 'spec_builder',
            )),
            (registry, {
                'ArtifactContract', 'CapabilityContract', 'ObservableContract', 'OptionSet', 'OptionValueContract',
                'ParameterContract', 'PlatformRegistry', 'ProviderBinding', 'ProviderContract', 'RegistryEntry',
                'RegistryIssue', 'WorkflowTemplateContract', 'default_registry',
            }, (
                'SUPPORTED_METHODS', 'DEFAULT_ANALYSIS', 'ENTRY_KIND_MODULE', 'UnifiedRegistryIndex',
                'build_default_provider_contracts', 'public_registry_payload',
            )),
            (computational_study_agent, {
                'StudyApplicationService', 'StudyCase', 'StudyPlan', 'StudyReport', 'StudySpec',
            }, (
                'build_study_plan', 'get_study_application_service', 'run_postprocessing',
                'run_study', 'suggest_plot_specs',
            )),
        ):
            with self.subTest(package=module.__name__):
                self.assertEqual(set(module.__all__), exports)
                for name in internal:
                    self.assertFalse(hasattr(module, name), name)
        self.assertIs(pyscf_agent.TaskSpec, contracts.TaskSpec)
        self.assertIs(pyscf_agent.TaskReport, contracts.TaskReport)

    def test_legacy_backend_facade_has_been_removed(self):
        self.assertIsNone(importlib.util.find_spec('pyscf_agent.pyscf_agent_backend'))

        product_sources = (
            REPO_ROOT / 'pyscf_agent' / 'cli.py',
            REPO_ROOT / 'pyscf_agent' / 'web' / 'server.py',
            REPO_ROOT / 'pyscf_agent' / 'benchmarks' / 'fcdmft_si_g0w0.py',
            REPO_ROOT / 'pyscf_agent' / 'benchmarks' / 'suite.py',
        )
        for source in product_sources:
            self.assertNotIn('pyscf_agent_backend', source.read_text(encoding='utf-8'), str(source))


if __name__ == '__main__':
    unittest.main()
