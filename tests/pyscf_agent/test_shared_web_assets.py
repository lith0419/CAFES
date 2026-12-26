from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pyscf_agent.resources.web import version_asset_urls


class SharedWebAssetTests(unittest.TestCase):
    def test_asset_versions_follow_content_and_replace_old_manual_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset = root / 'shared.js'
            asset.write_text('first', encoding='utf-8')
            html = '<script src="/assets/shared.js?v=old"></script>'
            with patch('pyscf_agent.resources.web.resources.files', return_value=root):
                first = version_asset_urls(html)
                self.assertIn(hashlib.sha256(b'first').hexdigest()[:12], first)
                self.assertEqual(version_asset_urls(first), first)
                stat = asset.stat()
                asset.write_text('other', encoding='utf-8')  # Same size, same time.
                os.utime(asset, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                second = version_asset_urls(first)
            self.assertNotEqual(first, second)
            self.assertNotIn('?v=old', second)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for UI helper tests')
    def test_application_addresses_follow_the_prefix_the_page_is_served_below(self):
        source = Path(__file__).resolve().parents[2] / 'pyscf_agent/web_assets/shared.js'
        script = r"""
const assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm');
function appUrl(src) {
  const context = {URL, document: {currentScript: {src}}}; vm.createContext(context);
  vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
  return context.AgentUI.appUrl;
}
const local = appUrl('http://127.0.0.1:8000/assets/shared.js?v=1');
assert.equal(local('/api/run'), 'http://127.0.0.1:8000/api/run');
const hub = appUrl('https://hub.example/user/ada/proxy/8123/assets/shared.js?v=1');
assert.equal(hub('/api/run'), 'https://hub.example/user/ada/proxy/8123/api/run');
assert.equal(hub('/wiki/?candidate=a%2Fb'), 'https://hub.example/user/ada/proxy/8123/wiki/?candidate=a%2Fb');
"""
        result = subprocess.run(['node', '-e', script, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for UI helper tests')
    def test_shared_helpers_escape_session_labels_and_isolate_page_state(self):
        source = (
            Path(__file__).resolve().parents[2] / 'pyscf_agent/web_assets/shared.js'
        )
        script = r"""
const assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm');
const context = {}; vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
const ui = context.AgentUI, sessions = [{id: 'a"', status: 'running', label: '<script>'}];
assert(Object.isFrozen(ui));
assert.equal(ui.findSession(sessions, 'a"'), sessions[0]);
assert.equal(ui.findSession(sessions, 'missing'), null);
const html = ui.sessionOptions(sessions, 'a"', s => s.label, s => s);
assert(html.includes('value="a&quot;" selected'));
assert(html.includes('&lt;script&gt;'));
assert(!html.includes('<script>'));
assert.equal(sessions[0].label, '<script>');
assert.match(ui.makeRunId(), /^\d{8}-\d{6}-[0-9a-f]{8}$/);
assert.match(ui.makeSessionId('planner-task'), /^planner-task-/);
const cells = [{summary: 'weak <b>', score: 0}, {value: -1.5, unit: 'Ha'}, {role: 'baseline', converged: false},
  {alpha: {gap: 0.5, unit: 'Ha'}, orbitals: [1, 2]}, null, 0];
const table = ui.tableMarkup([], [cells]);
assert.deepEqual([...table.matchAll(/<td>(.*?)<\/td>/g)].map(match => match[1]), ['weak &lt;b&gt;', '-1.5 Ha',
  'role: baseline; converged: false', 'alpha: (gap: 0.5; unit: Ha); orbitals: 1, 2', '', '0']);
"""
        result = subprocess.run(
            ['node', '-e', script, str(source)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
