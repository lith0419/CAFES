from __future__ import annotations

import unittest
from pathlib import Path

from pyscf_agent.registry.audit import (
    REGISTRY_MIGRATION_AUDIT_SCHEMA,
    build_registry_migration_audit,
    registry_migration_markdown,
    scan_legacy_registry_consumers,
)
from pyscf_agent.registry.platform import default_registry


REPO_ROOT = Path(__file__).resolve().parents[2]


class RegistryMigrationAuditTests(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()

    def test_audit_is_read_only_and_finds_no_untyped_contract(self):
        before = self.registry.registry_payload()
        audit = build_registry_migration_audit(self.registry)

        self.assertEqual(self.registry.registry_payload(), before)
        self.assertEqual(audit['schema'], REGISTRY_MIGRATION_AUDIT_SCHEMA)
        self.assertEqual(sum(audit['entry_counts_by_kind'].values()), audit['entry_count'])
        observations = audit['contract_shape_observations']
        self.assertEqual(set(observations['contract_types_by_kind']['artifact']), {'ArtifactContract'})
        for leftover in (
            audit['validation_issues'], audit['legacy_relation_metadata'], audit['legacy_public_payload_keys'],
            observations['artifact_entries_using_catalog_contract'],
            observations['option_values_using_catalog_contract'],
        ):
            self.assertEqual(list(leftover), [])

    def test_source_scan_separates_runtime_and_test_consumers(self):
        consumers = scan_legacy_registry_consumers(REPO_ROOT)
        runtime = [item for item in consumers if item['scope'] == 'runtime']
        compatibility = [item for item in consumers if item['scope'] == 'registry_compatibility']
        self.assertEqual(runtime, [])
        self.assertEqual(compatibility, [])

    def test_markdown_is_a_report_not_a_generated_runtime_contract(self):
        audit = build_registry_migration_audit(self.registry, source_root=REPO_ROOT)
        markdown = registry_migration_markdown(audit)
        self.assertIn('# Registry Migration Audit', markdown)
        self.assertIn('Entries: 348', markdown)
        self.assertIn('Metadata relationships to type:', markdown)
        self.assertIn('Runtime Family Consumers', markdown)


if __name__ == '__main__':
    unittest.main()
