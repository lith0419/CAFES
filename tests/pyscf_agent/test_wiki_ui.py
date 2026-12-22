"""Exercise the shipped Wiki UI with a small DOM and real Node event handlers."""

from pathlib import Path
import shutil
import subprocess
import unittest

from pyscf_agent.web.wiki_ui import render_wiki_page


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'pyscf_agent/web_assets/wiki.js'
HARNESS = r"""
const assert = require('node:assert/strict');
const {createWikiApp, wikiDiff, wikiMarkdown, wikiScopeText} = require(process.argv[2]);
class Element {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.attributes = {};
    this.listeners = {}; this.value = ''; this.disabled = false; this._text = ''; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  set innerHTML(_) { throw new Error('Untrusted HTML insertion'); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this._text = ''; this.children = nodes; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(name, listener) { (this.listeners[name] ||= []).push(listener); }
  async fire(name, event = {}) { for (const fn of this.listeners[name] || []) await fn(event); }
}
function all(element) { return [element, ...element.children.flatMap(all)]; }
function documentFixture() {
  const body = new Element('body');
  const doc = {body, createElement: tag => new Element(tag),
    createTextNode: text => { const node = new Element('#text'); node.textContent = text; return node; },
    getElementById: id => all(body).find(node => node.id === id)};
  for (const id of ['wiki-message', 'tab-pages', 'tab-candidates', 'pages-count',
    'candidates-count', 'wiki-search', 'wiki-filter', 'list-summary', 'wiki-refresh', 'wiki-list', 'wiki-detail']) {
    const element = new Element('div'); element.id = id; body.append(element);
  }
  return doc;
}
function fixture(query = '') {
  const doc = documentFixture(), calls = [], events = {};
  const page = {page_id: 'builtin:rule', slug: 'rule', title: 'Existing knowledge', summary: 'Method notes',
    body: '# Original rule\n\nCondition A', scope: {type: 'procedure', method: 'DMET'},
    origin: 'builtin', status: 'published', revision: 'base-3'};
  const candidate = {candidate_id: 'candidate-1', status: 'pending', revision: 1,
    target_page_id: page.page_id, base_revision: page.revision, base_body: page.body,
    base_title: page.title, base_summary: page.summary, base_scope: page.scope,
    title: 'Revised knowledge', summary: 'Scope limits', body: '# New rule\n\nCondition B',
    scope: {type: 'failure', method: 'FCI', conditions: ['Only this example', 'Not converged']},
    analysis_id: 'analysis-1', evidence: [{analysis_id: 'analysis-1', snapshot_hash: 'abc',
      source_kind: 'task', references: [{pointer: '/report/errors', value: '<img onerror=alert(1)>'}]}]};
  const win = {location: {href: 'http://localhost/wiki/' + query}, confirm: () => true,
    history: {replaceState: (_, __, url) => {win.location.href = url;}},
    addEventListener: (name, handler) => {events[name] = handler;}};
  const model = {page, candidate, handler: null};
  const fetch = async (url, request) => {
    assert.equal(request.method, 'POST');
    const action = url.split('/').pop(), payload = JSON.parse(request.body);
    calls.push({action, payload});
    if (model.handler) { const custom = await model.handler(action, payload); if (custom) return custom; }
    let result;
    if (action === 'pages') result = {pages: [model.page]};
    else if (action === 'candidates') result = {candidates: [model.candidate]};
    else if (action === 'get-page') result = {page: model.page};
    else if (action === 'get-candidate' || action === 'edit-page') result = {candidate: model.candidate};
    else if (action === 'update-candidate') {
      assert.equal(payload.revision, model.candidate.revision);
      Object.assign(model.candidate, payload, {revision: payload.revision + 1}); result = {candidate: model.candidate};
    } else if (action === 'approve') {
      assert.equal(payload.revision, model.candidate.revision);
      Object.assign(model.page, {body: model.candidate.body, origin: 'override', revision: 'local-4'});
      model.candidate.status = 'approved'; result = {page: model.page};
    } else if (action === 'reject') {
      model.candidate.status = 'rejected'; result = {candidate: model.candidate};
    } else if (action === 'withdraw') {
      model.page.origin = 'builtin'; model.page.revision = 'local-5'; result = {page: model.page};
    } else if (action === 'history') result = {history: [{revision: 2, status: 'published', title: 'History', body: '<script>history</script>'}]};
    else if (action === 'get-analysis') result = {analysis: {analysis_id: payload.analysis_id,
      analysis: '# Analysis\n\nThis case did not converge', stale: true, report: {errors: ['<script>bad()</script>']}}};
    else throw new Error('Unexpected action: ' + action);
    return response(result);
  };
  const app = createWikiApp({document: doc, window: win, fetch});
  const findButton = label => all(doc.body).find(item => item.tagName === 'BUTTON' && item.textContent === label);
  const input = async (id, value) => { const field = doc.getElementById(id); field.value = value; await field.fire('input'); };
  return {app, doc, win, calls, events, model, findButton, input};
}
function response(data, status = 200) { return {ok: status < 400, status,
  json: async () => JSON.parse(JSON.stringify(data))}; }
"""


class WikiPageTests(unittest.TestCase):
    def test_template_loads_packaged_assets_and_has_workspace_navigation(self):
        html = render_wiki_page()
        self.assertIn('lang="en"', html)
        self.assertIn('href="../"', html)
        self.assertIn('href="../computational-study/"', html)
        self.assertRegex(html, r'/assets/wiki\.js\?v=[a-f0-9]{12}')
        self.assertRegex(html, r'/assets/wiki\.css\?v=[a-f0-9]{12}')
        self.assertIn('aria-live="polite"', html)
        self.assertIn('Pending candidates are not part of the published knowledge', html)


@unittest.skipUnless(shutil.which('node'), 'Node is required for Wiki UI tests')
class WikiUiTests(unittest.TestCase):
    def run_js(self, assertions):
        source = HARNESS + '\nasync function check() {\n' + assertions + (
            '\n}\ncheck().catch(error => {console.error(error); process.exitCode = 1;});\n'
        )
        result = subprocess.run(
            ['node', '--input-type=commonjs', '-', str(SCRIPT)], input=source,
            text=True, capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_markdown_tables_links_code_and_html_are_safe(self):
        self.run_js(r"""
const doc = documentFixture(), navigated = [];
const body = '# Scientific knowledge\n\n| Method | Condition |\n| --- | --- |\n| **FCI** | `U=4` |\n\n'
  + '[[known|Related knowledge]] [Source](https://example.org/reference) [Internal](../known.md) [[Known Page Title]] '
  + '[Unsafe](javascript:alert) [[missing]] <img src=x onerror=alert(1)>\n\n```html\n<script>x()</script>\n```';
const rendered = wikiMarkdown(doc, body, {pages: [{page_id: 'builtin:known', slug: 'known', title:'Known Page Title'}], onNavigate: id => navigated.push(id)});
const nodes = all(rendered);
assert.equal(nodes.filter(node => node.tagName === 'TABLE').length, 1);
assert.equal(nodes.filter(node => node.tagName === 'TD').length, 2);
assert.equal(nodes.filter(node => node.tagName === 'STRONG')[0].textContent, 'FCI');
assert.equal(nodes.filter(node => node.tagName === 'CODE')[0].textContent, 'U=4');
const links = nodes.filter(node => node.tagName === 'A'); assert.equal(links.length, 4);
assert.equal(links[0].href, '../wiki/?page=builtin%3Aknown');
await links[0].fire('click', {preventDefault() {}}); assert.deepEqual(navigated, ['builtin:known']);
assert.equal(links[1].rel, 'noopener noreferrer');
assert(!nodes.some(node => ['SCRIPT','IMG','IFRAME'].includes(node.tagName)));
assert.match(rendered.textContent, /\[\[missing\]\]/);
assert.match(rendered.textContent, /javascript:alert/);
assert.match(rendered.textContent, /<script>x\(\)<\/script>/);
assert.match(wikiScopeText({type: 'failure', method: 'FCI', conditions: ['U=4', 'Not converged']}), /Failure experience.*FCI.*U=4.*Not converged/);
""")

    def test_diff_reconstructs_both_versions_and_bounds_large_pages(self):
        self.run_js(r"""
for (const [before, after] of [['a\nb\nc', 'a\nd\nc'], ['', 'new'], ['old', ''],
 ['a\na\nb', 'a\nb\nb'], ['same', 'same'],
 [Array.from({length: 500}, (_, i) => 'old-' + i).join('\n'), Array.from({length: 500}, (_, i) => 'new-' + i).join('\n')]]) {
 const rows = wikiDiff(before, after);
 assert.equal(rows.filter(row => row.type !== 'add').map(row => row.text).join('\n'), before);
 assert.equal(rows.filter(row => row.type !== 'remove').map(row => row.text).join('\n'), after);
}
""")

    def test_deep_link_search_filters_and_published_pending_labels(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
assert.equal(f.app.state.selected.item.candidate_id, 'candidate-1');
assert.match(f.doc.getElementById('wiki-detail').textContent, /Pending review · not published/);
assert.match(f.doc.getElementById('wiki-detail').textContent, /Revision 1/);
assert.match(f.doc.getElementById('wiki-detail').textContent, /Original evidence/);
assert.equal(f.doc.getElementById('candidates-count').textContent, '1');
await f.input('wiki-search', 'no matching content');
assert.match(f.doc.getElementById('wiki-list').textContent, /No matching/);
await f.input('wiki-search', ''); await f.doc.getElementById('tab-pages').fire('click');
assert.match(f.doc.getElementById('wiki-list').textContent, /Published/);
await f.app.openItem('page', 'builtin:rule');
assert.match(f.doc.getElementById('wiki-detail').textContent, /Built-in/);
assert.match(f.win.location.href, /page=builtin%3Arule/);
""")

    def test_save_then_approve_uses_latest_revision_and_scope(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
await f.input('candidate-body', '# Revision\n\nApplies only to this case');
assert.equal(f.app.state.dirty, true); assert.equal(f.findButton('Approve saved version').disabled, true);
assert.equal(await f.app.reviewCandidate('approve'), false);
await f.input('candidate-scope', JSON.stringify({type:'observation', conditions:['This case only']}));
await f.findButton('Update preview and changes').fire('click');
assert.match(f.doc.getElementById('wiki-detail').textContent, /Scope changes/);
assert.match(f.doc.getElementById('wiki-detail').textContent, /This case only/);
assert.equal(await f.app.saveCandidate(), true);
assert.equal(f.app.state.selected.item.revision, 2); assert.equal(f.app.state.dirty, false);
assert.equal(f.findButton('Approve saved version').disabled, false);
await f.app.reviewCandidate('approve');
assert.deepEqual(f.calls.find(call => call.action === 'approve').payload, {candidate_id:'candidate-1', revision:2});
assert.deepEqual(f.model.candidate.scope, {type:'observation', conditions:['This case only']});
assert.match(f.doc.getElementById('wiki-detail').textContent, /Built-in · local revision/);
""")

    def test_conflict_and_invalid_scope_preserve_unsaved_draft(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
await f.input('candidate-body', 'Unsaved draft');
await f.input('candidate-scope', '[]');
assert.equal(await f.app.saveCandidate(), false);
assert(!f.calls.some(call => call.action === 'update-candidate'));
await f.input('candidate-scope', '{}');
f.model.handler = action => action === 'update-candidate' ? response({error:'stale revision'}, 409) : null;
assert.equal(await f.app.saveCandidate(), false);
assert.equal(f.doc.getElementById('candidate-body').value, 'Unsaved draft');
assert.equal(f.app.state.dirty, true); assert.equal(f.findButton('Approve saved version').disabled, true);
assert.match(f.doc.getElementById('wiki-message').textContent, /The version has changed/);
await f.app.refreshLists(); assert.equal(f.doc.getElementById('candidate-body').value, 'Unsaved draft');
""")

    def test_navigation_cancel_and_beforeunload_protect_edits(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
await f.input('candidate-title', 'Unsaved title'); f.win.confirm = () => false;
const count = f.calls.length;
assert.equal(await f.app.openItem('page', 'builtin:rule'), false); assert.equal(f.calls.length, count);
let prevented = false; const event = {preventDefault() {prevented = true;}};
f.events.beforeunload(event); assert.equal(prevented, true); assert.equal(event.returnValue, '');
await f.doc.getElementById('tab-pages').fire('click');
assert.equal(f.doc.getElementById('candidate-title').value, 'Unsaved title');
assert.equal(f.app.state.dirty, true);
""")

    def test_pending_mutation_blocks_double_click_and_late_edits(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
let release; f.model.handler = action => action === 'approve' ? new Promise(resolve => {release = resolve;}) : null;
const approval = f.app.reviewCandidate('approve');
assert.equal(f.app.state.busy, true); assert.equal(f.doc.getElementById('candidate-body').disabled, true);
assert.equal(await f.app.reviewCandidate('approve'), false);
assert.equal(await f.app.openItem('page', 'builtin:rule'), false);
assert.equal(f.calls.filter(call => call.action === 'approve').length, 1);
release(response({page: {...f.model.page, origin:'override'}})); await approval;
assert.equal(f.app.state.busy, false); assert.equal(f.app.state.selected.kind, 'page');
""")

    def test_original_evidence_history_and_withdraw_are_version_bound(self):
        self.run_js(r"""
const f = fixture('?candidate=candidate-1'); await f.app.start();
await f.findButton('View original analysis snapshot').fire('click');
assert.deepEqual(f.calls.find(call => call.action === 'get-analysis').payload, {analysis_id:'analysis-1'});
assert.match(f.doc.getElementById('wiki-detail').textContent, /past observation/);
assert(!all(f.doc.body).some(node => ['IMG','SCRIPT'].includes(node.tagName)));
await f.app.reviewCandidate('approve'); await f.findButton('View history').fire('click');
assert.match(f.doc.getElementById('wiki-detail').textContent, /<script>history<\/script>/);
await f.findButton('Withdraw').fire('click');
assert.deepEqual(f.calls.find(call => call.action === 'withdraw').payload, {page_id:'builtin:rule', revision:'local-4'});
assert.equal(f.app.state.selected.item.origin, 'builtin');
assert(!f.findButton('Withdraw'));
""")

    def test_builtin_edits_make_candidate_and_rejection_uses_saved_revision(self):
        self.run_js(r"""
const f = fixture('?page=builtin%3Arule'); await f.app.start();
await f.findButton('Edit and submit candidate').fire('click');
assert.deepEqual(f.calls.find(call => call.action === 'edit-page').payload, {page_id:'builtin:rule', revision:'base-3'});
assert.equal(f.app.state.selected.kind, 'candidate');
await f.app.reviewCandidate('reject');
assert.deepEqual(f.calls.find(call => call.action === 'reject').payload, {candidate_id:'candidate-1', revision:1});
assert.equal(f.app.state.selected.item.status, 'rejected');
assert(!f.findButton('Approve saved version'));
""")

    def test_partial_directory_failure_preserves_loaded_pages(self):
        self.run_js(r"""
const f = fixture();
f.model.handler = action => action === 'candidates' ? response({error:'Temporarily unavailable'}, 503) : null;
await f.app.start();
assert.match(f.doc.getElementById('wiki-message').textContent, /Some lists could not be loaded.*Temporarily unavailable/);
assert.match(f.doc.getElementById('wiki-list').textContent, /Existing knowledge/);
assert.equal(f.app.state.busy, false);
""")
