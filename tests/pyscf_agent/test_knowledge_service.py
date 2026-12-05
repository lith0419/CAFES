from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from pyscf_agent.knowledge import (
    KnowledgeConflictError, KnowledgeNotFoundError, KnowledgeService, KnowledgeStore,
    default_knowledge_directory,
)


class KnowledgeServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / 'installed-package'
        self.package.mkdir()
        self.export = self.package / 'curated_wiki.json'
        self.baseline = {'slug': 'support', 'title': 'Supported methods', 'summary': 'Registry is authoritative.',
                         'body': 'Only registered methods may execute.', 'aliases': ['Capabilities'],
                         'links': [], 'path': 'wiki/concepts/support.md'}
        self.write_baseline()
        self.resource = patch('pyscf_agent.knowledge.service.resources.files', return_value=self.package)
        self.resource.start()
        self.addCleanup(self.resource.stop)
        self.store = KnowledgeStore(self.root / 'user-wiki')
        self.service = KnowledgeService(self.store)

    def write_baseline(self, pages=None):
        self.export.write_text(json.dumps({'pages': [self.baseline] if pages is None else pages}))

    def snapshot(self, **changes):
        values = {'source_kind': 'task', 'request': {'method': 'hf'},
                  'report': {'energy': -1.0, 'quality_status': 'passed'}, 'analysis': 'Bounded observation.'}
        values.update(changes)
        return self.service.save_analysis(**values)

    def candidate(self):
        snapshot = self.snapshot()
        return self.service.stage_candidates(snapshot['analysis_id'], [{
            'title': 'Local observation', 'summary': 'For this fixture only.',
            'body': 'The measured energy is -1.0 Ha.', 'scope': {'type': 'observation', 'method': 'hf'},
            'evidence': [{'pointer': '/report/energy', 'value': -1.0}],
        }])[0]

    def publication(self):
        candidate = self.candidate()
        return self.service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])

    def edit(self, candidate, **changes):
        values = {key: candidate[key] for key in ('title', 'summary', 'body', 'scope')}
        values.update(changes)
        return self.service.update_candidate(candidate['candidate_id'], revision=candidate['revision'], **values)

    def test_reads_do_not_create_a_local_directory_or_database(self):
        self.assertEqual(len(self.service.list_pages()), 1)
        self.assertEqual(self.service.effective_pages(), self.service.list_pages())
        self.assertEqual(self.service.get_page('builtin:support')['body'], self.baseline['body'])
        self.assertEqual(self.service.page_history('builtin:support')[0]['revision'], 0)
        self.assertEqual(self.service.list_candidates(), [])
        for operation, identifier in ((self.service.get_page, 'missing'),
                                      (self.service.get_analysis, 'missing'),
                                      (self.service.get_candidate, 'missing')):
            with self.assertRaises(KnowledgeNotFoundError):
                operation(identifier)
        self.assertFalse(self.store.directory.exists())

    def test_default_directory_uses_dedicated_override_not_runs_directory(self):
        with patch.dict(os.environ, {'XDG_DATA_HOME': str(self.root / 'data'),
                                     'PYSCF_AGENT_WIKI_DIR': '', 'PYSCF_AGENT_RUNS_DIR': str(self.root / 'runs')}):
            self.assertEqual(default_knowledge_directory(), self.root / 'data/pyscf-agent/wiki')
            with patch.dict(os.environ, {'PYSCF_AGENT_WIKI_DIR': str(self.root / 'custom')}):
                self.assertEqual(KnowledgeStore().directory, self.root / 'custom')
                self.assertFalse((self.root / 'custom').exists())

    def test_snapshots_are_frozen_persistent_and_deduplicated(self):
        report = {'energy': -1.0, 'nested': {'a': [1, 2]}}
        saved = self.snapshot(report=report)
        again = self.snapshot(report=copy.deepcopy(report))
        self.assertEqual(saved, again)
        self.assertFalse(saved['extraction_completed'])
        report['nested']['a'][0] = 999
        saved['report']['nested']['a'][1] = 888
        reloaded = KnowledgeService(KnowledgeStore(self.store.directory)).get_analysis(saved['analysis_id'])
        self.assertEqual(reloaded['report']['nested']['a'], [1, 2])
        self.assertNotEqual(self.snapshot(report={'energy': -2})['analysis_id'], saved['analysis_id'])

    def test_nonfinite_failure_results_are_normalized_before_fingerprinting(self):
        report = {'energy': float('nan'), 'error': float('inf')}
        first = self.snapshot(report=report)
        second = self.snapshot(report=report)
        self.assertEqual(first['analysis_id'], second['analysis_id'])
        self.assertEqual(first['report'], {'energy': None, 'error': None})
        self.assertEqual({item['value'] for item in first['normalization_warnings']}, {'NaN', 'Infinity'})
        self.assertNotEqual(first['analysis_id'], self.snapshot(report={'energy': None, 'error': None})['analysis_id'])

    def test_nonfinite_study_analysis_package_remains_reviewable(self):
        request = {'comparison_table': [{'energy': float('nan')}]}
        report = {'energy': float('inf')}
        snapshot = self.snapshot(source_kind='study', request=request, report=report)
        self.assertEqual(snapshot['request']['comparison_table'][0]['energy'], None)
        self.assertEqual(snapshot['report']['energy'], None)
        self.assertEqual({warning['path'] for warning in snapshot['normalization_warnings']},
                         {'/request/comparison_table/0/energy', '/report/energy'})
        self.assertEqual(self.snapshot(source_kind='study', request=request, report=report)['analysis_id'],
                         snapshot['analysis_id'])
        staged = self.service.stage_candidates(snapshot['analysis_id'], [{
            'title': 'Failed study observation', 'body': 'No finite energy was available.',
            'scope': {'type': 'failure'},
            'evidence': [{'pointer': '/request/comparison_table/0/energy', 'value': None}],
        }])
        self.assertEqual(len(staged), 1)

    def test_malformed_identifiers_fail_consistently_before_sql_binding(self):
        for database_exists in (False, True):
            if database_exists:
                self.snapshot()
            for operation in (self.service.get_page, self.service.get_analysis, self.service.get_candidate):
                for identifier in (None, [], {}, True, 42, ''):
                    with self.subTest(database_exists=database_exists, method=operation.__name__, identifier=identifier), \
                            self.assertRaises(ValueError):
                        operation(identifier)
            if not database_exists:
                self.assertFalse(self.store.directory.exists())

    def test_candidates_never_enter_effective_pages_and_extraction_is_idempotent(self):
        candidate = self.candidate()
        self.assertEqual([page['page_id'] for page in self.service.effective_pages()], ['builtin:support'])
        self.assertEqual(candidate['status'], 'pending')
        snapshot = self.service.get_analysis(candidate['analysis_id'])
        self.assertTrue(snapshot['extraction_completed'])
        self.assertEqual(candidate['evidence'][0]['snapshot_hash'], snapshot['snapshot_hash'])
        repeated = self.service.stage_candidates(candidate['analysis_id'], [{'invalid': 'ignored retry'}])
        self.assertEqual(repeated, [candidate])
        self.assertEqual(len(self.service.list_candidates()), 1)

    def test_empty_extraction_is_also_completed(self):
        snapshot = self.snapshot()
        self.assertEqual(self.service.stage_candidates(snapshot['analysis_id'], []), [])
        self.assertTrue(self.service.get_analysis(snapshot['analysis_id'])['extraction_completed'])
        self.assertEqual(self.service.stage_candidates(snapshot['analysis_id'], [{'title': 'late'}]), [])

    def test_invalid_batch_rolls_back_all_candidates_and_completion_marker(self):
        snapshot = self.snapshot()
        item = {'title': 'A', 'body': 'Valid draft.', 'scope': {}}
        with self.assertRaises(ValueError):
            self.service.stage_candidates(snapshot['analysis_id'], [item, {'title': 'B', 'body': ''}])
        self.assertEqual(self.service.list_candidates(), [])
        self.assertFalse(self.service.get_analysis(snapshot['analysis_id'])['extraction_completed'])

    def test_evidence_must_resolve_and_match_the_immutable_snapshot(self):
        snapshot = self.snapshot(report={'a/b': [{'~value': -2}]})
        invalid = [
            {'pointer': '/etc/passwd', 'value': 'anything'},
            {'pointer': '/report/missing', 'value': None},
            {'pointer': '/report/a~1b/-1/~0value', 'value': -2},
            {'pointer': '/report/a~1b/0/~0value', 'value': -3},
            {'pointer': '/report/a~1b/0/~2value', 'value': -2},
        ]
        for reference in invalid:
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                self.service.stage_candidates(snapshot['analysis_id'], [
                    {'title': 'A', 'body': 'Draft', 'evidence': [reference]}])
        reference = {'pointer': '/report/a~1b/0/~0value', 'value': -2}
        staged = self.service.stage_candidates(snapshot['analysis_id'], [
            {'title': 'A', 'body': 'Draft', 'evidence': [reference]}])[0]
        self.assertEqual(staged['evidence'][0]['references'], [reference])

    def test_candidate_edits_are_versioned_and_keep_source_evidence(self):
        candidate = self.candidate()
        edited = self.edit(candidate, body='The exact reviewed body.\n')
        self.assertEqual(edited['revision'], candidate['revision'] + 1)
        self.assertEqual(edited['evidence'], candidate['evidence'])
        with self.assertRaises(KnowledgeConflictError):
            self.edit(candidate, body='Stale browser overwrite')
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])
        with self.assertRaises(ValueError):
            self.service.approve_candidate(candidate['candidate_id'], revision=True)
        published = self.service.approve_candidate(edited['candidate_id'], revision=edited['revision'])
        self.assertEqual(published['body'], 'The exact reviewed body.\n')
        self.assertEqual(published['source']['analysis_id'], candidate['analysis_id'])
        self.assertEqual(len(self.service.effective_pages()), 2)

    def test_rejection_is_terminal_and_not_published(self):
        candidate = self.candidate()
        rejected = self.service.reject_candidate(candidate['candidate_id'], revision=candidate['revision'])
        self.assertEqual(rejected['status'], 'rejected')
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(candidate['candidate_id'], revision=rejected['revision'])
        with self.assertRaises(KnowledgeConflictError):
            self.edit(rejected, body='No implicit reopening')
        self.assertEqual(len(self.service.effective_pages()), 1)

    def test_builtin_edit_is_a_local_override_and_never_changes_package(self):
        before = self.export.read_bytes()
        candidate = self.service.create_edit('builtin:support')
        self.assertEqual(self.service.create_edit('builtin:support'), candidate)
        self.assertEqual(candidate['base_body'], self.baseline['body'])
        self.assertEqual(candidate['base_title'], self.baseline['title'])
        self.assertEqual(candidate['base_summary'], self.baseline['summary'])
        self.assertEqual(candidate['base_scope'], {})
        edited = self.edit(candidate, body='Only registered methods; retain local operational notes.')
        published = self.service.approve_candidate(edited['candidate_id'], revision=edited['revision'])
        self.assertEqual(published['page_id'], 'builtin:support')
        self.assertEqual(published['origin'], 'override')
        self.assertEqual(self.export.read_bytes(), before)
        self.assertEqual(KnowledgeService(self.store).get_page('builtin:support')['body'], edited['body'])
        history = self.service.page_history('builtin:support')
        self.assertEqual([page['revision'] for page in history], [1, 0])
        self.assertEqual(history[-1]['body'], self.baseline['body'])

    def test_withdrawn_local_page_stays_in_history_but_not_retrieval(self):
        page = self.publication()
        pending = self.service.create_edit(page['page_id'])
        withdrawn = self.service.withdraw_page(page['page_id'], revision=page['revision'])
        self.assertEqual(withdrawn['status'], 'withdrawn')
        self.assertIn(page['page_id'], [item['page_id'] for item in self.service.list_pages()])
        self.assertNotIn(page['page_id'], [item['page_id'] for item in self.service.effective_pages()])
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(pending['candidate_id'], revision=pending['revision'])
        with self.assertRaises(KnowledgeConflictError):
            self.service.withdraw_page(page['page_id'], revision=page['revision'])
        fresh = self.service.create_edit(page['page_id'])
        restored = self.service.approve_candidate(fresh['candidate_id'], revision=fresh['revision'])
        self.assertEqual(restored['revision'], 3)
        self.assertEqual([item['status'] for item in self.service.page_history(page['page_id'])],
                         ['published', 'withdrawn', 'published'])

    def test_withdrawing_override_restores_baseline_and_cannot_remove_installed_page(self):
        with self.assertRaises(ValueError):
            self.service.withdraw_page('builtin:support', revision=0)
        edit = self.edit(self.service.create_edit('builtin:support'), body='Local revision')
        page = self.service.approve_candidate(edit['candidate_id'], revision=edit['revision'])
        restored = self.service.withdraw_page(page['page_id'], revision=page['revision'])
        self.assertEqual(restored['origin'], 'builtin')
        self.assertEqual(restored['body'], self.baseline['body'])
        self.assertEqual(restored['override_status'], 'withdrawn')
        self.assertEqual(restored['revision'], 2)
        self.assertEqual(len(self.service.effective_pages()), 1)

    def test_package_upgrade_invalidates_override_and_requires_fresh_review(self):
        edit = self.edit(self.service.create_edit('builtin:support'), body='Prior local override')
        page = self.service.approve_candidate(edit['candidate_id'], revision=edit['revision'])
        stale = self.service.create_edit(page['page_id'])
        self.baseline['body'] = 'New packaged support boundary.'
        self.write_baseline()
        effective = self.service.effective_pages()[0]
        self.assertEqual(effective['body'], self.baseline['body'])
        self.assertTrue(effective['needs_review'])
        self.assertEqual(effective['override_status'], 'needs_review')
        self.assertEqual(self.service.page_history(page['page_id'])[0]['body'], 'Prior local override')
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(stale['candidate_id'], revision=stale['revision'])
        fresh = self.service.create_edit(page['page_id'])
        self.assertNotEqual(fresh['candidate_id'], stale['candidate_id'])
        self.assertEqual(fresh['base_body'], self.baseline['body'])
        published = self.service.approve_candidate(fresh['candidate_id'], revision=fresh['revision'])
        self.assertFalse(published['needs_review'])
        self.assertEqual(published['revision'], 2)

    def test_package_upgrade_also_invalidates_an_unpublished_initial_edit(self):
        candidate = self.service.create_edit('builtin:support')
        self.baseline['summary'] = 'New canonical restriction.'
        self.write_baseline()
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])
        self.assertEqual(self.service.get_page('builtin:support')['revision'], 0)

    def test_removed_builtin_does_not_leave_its_override_in_retrieval(self):
        candidate = self.service.create_edit('builtin:support')
        published = self.service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])
        pending = self.service.create_edit(published['page_id'])
        self.write_baseline([])
        self.assertEqual(self.service.effective_pages(), [])
        self.assertTrue(self.service.get_page('builtin:support')['needs_review'])
        with self.assertRaises(KnowledgeConflictError):
            self.service.approve_candidate(pending['candidate_id'], revision=pending['revision'])

    def test_simultaneous_approvals_publish_only_one_page(self):
        candidate = self.candidate()
        barrier = threading.Barrier(2)

        def approve():
            service = KnowledgeService(KnowledgeStore(self.store.directory))
            barrier.wait()
            try:
                return service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])
            except KnowledgeConflictError:
                return 'conflict'

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(lambda _index: approve(), range(2)))
        self.assertEqual(results.count('conflict'), 1)
        self.assertEqual(len([page for page in self.service.effective_pages() if page['origin'] == 'local']), 1)

    def test_failed_publication_rolls_back_candidate_and_page_together(self):
        candidate = self.candidate()
        # A persistence failure after the page INSERT must not leave a published
        # page with a still-pending candidate (or a terminal candidate without a page).
        with self.store.transaction(write=True) as connection:
            connection.execute("CREATE TRIGGER fail_review BEFORE INSERT ON candidate_history "
                               "WHEN NEW.revision = 2 BEGIN SELECT RAISE(ABORT, 'test failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.service.approve_candidate(candidate['candidate_id'], revision=candidate['revision'])
        self.assertEqual(self.service.get_candidate(candidate['candidate_id'])['status'], 'pending')
        self.assertEqual(len(self.service.effective_pages()), 1)
        with self.store.transaction() as connection:
            self.assertEqual(connection.execute('SELECT count(*) FROM page_history').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
