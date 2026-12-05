from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import io
import os
import tempfile
from threading import Event
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pyscf_agent.knowledge.service import KnowledgeService
from pyscf_agent.web.wiki_api import handle_wiki_request
from pyscf_agent.web.api import handle_result_analysis_request
from pyscf_agent.request_builder.wiki_candidates import build_wiki_candidates, validate_candidates
from computational_study_agent.wiki_retriever import build_wiki_evidence_pack, load_wiki_pages


class WikiWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.env = patch.dict(os.environ, {'PYSCF_AGENT_WIKI_DIR': self.folder.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.service = KnowledgeService()
        self.calls = []

    @staticmethod
    def proposal():
        return {'title': 'Zephyr molecular observation', 'summary': 'Evidence from one molecular test case.',
                'body': '## Finding\nZephyr energy was -1.1 Ha in this single case.\n\n## Limitations\nOne case only.',
                'scope': {'type': 'observation', 'system_type': 'molecular', 'conditions': 'One H2 case, HF.'},
                'evidence_paths': ['/report/structured_results/energy']}

    def builder(self, items=None):
        def extract(snapshot, **kwargs):
            self.calls.append(snapshot)
            return [self.proposal()] if items is None else items
        return SimpleNamespace(build_result_analysis=lambda *a, **k: 'One case has energy -1.1 Ha.',
                               build_wiki_candidates=extract)

    def api(self, action, payload=None, *, builder=None):
        status, _, body = handle_wiki_request(json.dumps(payload or {}).encode(), action=action,
                                             llm_request_builder=builder, service=self.service)
        return status.value, json.loads(body)

    def analyze(self, run_id='zephyr-test'):
        report = {'run_id': run_id, 'execution_status': 'succeeded',
                  'structured_results': {'energy': -1.1}}
        status, _, body = handle_result_analysis_request(json.dumps({
            'prepared_request': '{"task_type":"molecular","method":"hf"}',
            'execution_report': report,
        }).encode(), llm_request_builder=self.builder())
        self.assertEqual(status.value, 200, body)
        result = json.loads(body)
        snapshot = self.service.get_analysis(result['analysis_id'])
        self.assertEqual(snapshot['report'], report)
        self.assertEqual(snapshot['analysis'], result['result_analysis'])
        return result['analysis_id']

    def test_analysis_to_review_publish_edit_and_withdraw(self):
        analysis_id = self.analyze()
        status, result = self.api('extract', {'analysis_id': analysis_id}, builder=self.builder())
        self.assertEqual(status, 200, result)
        candidate = result['candidates'][0]
        self.assertEqual(candidate['status'], 'pending')
        self.assertNotIn(candidate['title'], [p.title for p in load_wiki_pages()])
        status, repeated = self.api('extract', {'analysis_id': analysis_id}, builder=self.builder())
        self.assertEqual(status, 200)
        self.assertTrue(repeated['reused'])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(repeated['candidates'][0]['candidate_id'], candidate['candidate_id'])
        status, approved = self.api('approve', {'candidate_id': candidate['candidate_id'], 'revision': candidate['revision']})
        self.assertEqual(status, 200, approved)
        page = approved['page']
        self.assertEqual(page['body'], candidate['body'])
        pack = build_wiki_evidence_pack('zephyr molecular energy')
        self.assertIn(page['title'], [p['title'] for p in pack['pages']])
        _, edit = self.api('edit-page', {'page_id': page['page_id']})
        draft = edit['candidate']
        status, updated = self.api('update-candidate', {
            'candidate_id': draft['candidate_id'], 'revision': draft['revision'],
            'title': draft['title'], 'summary': draft['summary'], 'body': 'Corrected observation; one case only.',
            'scope': draft['scope'],
        })
        self.assertEqual(status, 200, updated)
        self.assertEqual(self.service.get_page(page['page_id'])['body'], page['body'])
        self.assertEqual(self.api('approve', {'candidate_id': draft['candidate_id'], 'revision': draft['revision']})[0], 409)
        edited = updated['candidate']
        _, published = self.api('approve', {'candidate_id': edited['candidate_id'], 'revision': edited['revision']})
        self.assertEqual(published['page']['body'], edited['body'])
        status, _ = self.api('withdraw', {'page_id': page['page_id'], 'revision': published['page']['revision']})
        self.assertEqual(status, 200)
        self.assertNotIn(page['title'], [p.title for p in load_wiki_pages()])
        self.assertGreaterEqual(len(self.api('history', {'page_id': page['page_id']})[1]['history']), 2)

    def test_zero_candidates_are_idempotent_and_rejected_candidates_stay_out(self):
        analysis_id = self.analyze()
        self.assertEqual(self.api('extract', {'analysis_id': analysis_id}, builder=self.builder([]))[1]['candidates'], [])
        self.assertTrue(self.api('extract', {'analysis_id': analysis_id})[1]['reused'])
        self.assertEqual(len(self.calls), 1)

    def test_extraction_blocks_duplicate_analysis_without_blocking_another_analysis(self):
        first_id, second_id = self.analyze(), self.analyze('zephyr-other')
        self.assertNotEqual(first_id, second_id)
        first_started, release_first = Event(), Event()
        calls = []

        def extract(snapshot, **_kwargs):
            analysis_id = snapshot['analysis_id']
            calls.append(analysis_id)
            if analysis_id == first_id:
                first_started.set()
                if not release_first.wait(timeout=10):
                    raise RuntimeError('test did not release first extraction')
            return []

        builder = SimpleNamespace(build_wiki_candidates=extract)
        with ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(self.api, 'extract', {'analysis_id': first_id}, builder=builder)
            try:
                self.assertTrue(first_started.wait(timeout=5))
                repeat = executor.submit(self.api, 'extract', {'analysis_id': first_id}, builder=builder)
                second = executor.submit(self.api, 'extract', {'analysis_id': second_id}, builder=builder)
                self.assertEqual(second.result(timeout=5), (200, {'candidates': [], 'reused': False}))
            finally:
                release_first.set()
            self.assertEqual(first.result(timeout=5), (200, {'candidates': [], 'reused': False}))
            self.assertEqual(repeat.result(timeout=5), (200, {'candidates': [], 'reused': True}))
        self.assertCountEqual(calls, [first_id, second_id])

    def test_invalid_evidence_cannot_be_staged_and_can_be_retried(self):
        analysis_id = self.analyze()
        proposal = self.proposal()
        proposal['evidence_paths'] = ['/report/invented_energy']
        status, _ = self.api('extract', {'analysis_id': analysis_id}, builder=self.builder([proposal]))
        self.assertEqual(status, 400)
        self.assertFalse(self.service.get_analysis(analysis_id)['extraction_completed'])
        self.assertEqual(self.service.list_candidates(), [])
        status, _ = self.api('extract', {'analysis_id': analysis_id}, builder=self.builder())
        self.assertEqual(status, 200)

    def test_old_builtin_knowledge_can_be_edited_without_changing_package(self):
        original = self.service.list_pages()[0]
        status, response = self.api('edit-page', {'page_id': original['page_id']})
        self.assertEqual(status, 200)
        draft = response['candidate']
        _, changed = self.api('update-candidate', dict(
            candidate_id=draft['candidate_id'], revision=draft['revision'], title=draft['title'],
            summary=draft['summary'], body=draft['body'] + '\n\nReviewed local clarification.', scope=draft['scope']))
        draft = changed['candidate']
        status, response = self.api('approve', {'candidate_id': draft['candidate_id'], 'revision': draft['revision']})
        self.assertEqual(status, 200, response)
        self.assertIn('Reviewed local clarification.', next(p.body for p in load_wiki_pages() if p.slug == original['slug']))
        self.assertEqual(response['page']['origin'], 'override')

    def test_study_analysis_records_source_and_returns_snapshot_id(self):
        from computational_study_agent.web_api import handle_study_result_analysis_request
        report = {'study_id': 'one', 'status': 'completed', 'comparison_table': [{'case_id': 'a', 'energy': -1.1}]}
        result = {'report': report, 'analysis_package': {'comparison_table': report['comparison_table']},
                  'result_analysis': 'Scoped Study observation.'}
        service = SimpleNamespace(analyze_study=lambda *a, **k: result)
        with patch('computational_study_agent.web_api.get_study_application_service', return_value=service):
            status, _, body = handle_study_result_analysis_request(b'{"study_id":"one"}', llm_request_builder=self.builder())
        self.assertEqual(status.value, 200, body)
        stored = self.service.get_analysis(json.loads(body)['analysis_id'])
        self.assertEqual(stored['source_kind'], 'study')
        self.assertEqual(stored['report'], report)

    def test_llm_adapter_preserves_evidence_and_does_not_read_artifact_files(self):
        analysis_id = self.analyze()
        snapshot = self.service.get_analysis(analysis_id)
        seen = []
        def post(_url, payload, _headers, _timeout):
            seen.append(payload)
            return {'choices': [{'message': {'content': json.dumps({'candidates': [self.proposal()]})}}]}
        with patch.dict(os.environ, {'PYSCF_AGENT_LLM_BASE_URL': 'https://offline.invalid', 'PYSCF_AGENT_LLM_MODEL': 'fixture'}):
            items = build_wiki_candidates(snapshot, http_post=post)
        candidates = validate_candidates(snapshot, items)
        self.assertEqual(candidates[0]['evidence'][0]['value'], -1.1)
        context = json.loads(seen[0]['messages'][1]['content'])
        self.assertEqual(context['source']['analysis_id'], analysis_id)
        self.assertIn('single case is not a universal rule', seen[0]['messages'][0]['content'])

    def test_invalid_requests_and_missing_source_are_explicit_errors(self):
        self.assertEqual(self.api('get-analysis', {'analysis_id': 'absent'})[0], 404)
        self.assertEqual(self.api('extract', {'analysis_id': self.analyze()})[0], 400)
        self.assertEqual(self.api('unsupported')[0], 404)

    def test_wiki_http_rejects_cross_origin_mutations_before_calling_service(self):
        from pyscf_agent.web.server import AgentWebHandler
        handler = object.__new__(AgentWebHandler)
        handler.path = '/api/wiki/approve'
        handler.headers = {'Content-Length': '2', 'Host': 'localhost:8000', 'Origin': 'https://unrelated.invalid'}
        handler.rfile = io.BytesIO(b'{}')
        responses = []
        handler._write_response = lambda *args: responses.append(args)
        with patch('pyscf_agent.web.server.handle_wiki_request') as api:
            handler.do_POST()
            api.assert_not_called()
        self.assertEqual(responses[0][0].value, 403)
