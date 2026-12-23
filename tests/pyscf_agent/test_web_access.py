from __future__ import annotations

import http.client
import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from pyscf_agent.web.access import cookie_name, is_loopback, is_same_origin
from pyscf_agent.web.server import AgentWebHandler

ROOT = Path(__file__).resolve().parents[2]


class WebAccessTests(unittest.TestCase):
    def serve(self, **attributes):
        handler = type('Handler', (AgentWebHandler,), {'loopback_only': True, **attributes})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        handler.access_cookie = cookie_name(server.server_port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, path, *, method='GET', body=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, body, {key.replace('_', '-'): value for key, value in headers.items()})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read().decode('utf-8')

    def test_other_sites_cannot_post_to_any_route(self):
        self.serve()
        with tempfile.TemporaryDirectory() as root:
            body = json.dumps({'python_input': 'x = 1', 'work_dir': root})
            for headers in ({'Sec_Fetch_Site': 'cross-site'}, {'Sec_Fetch_Site': 'same-site'},
                            {'Origin': 'http://evil.example'}, {'Origin': 'null'}):
                for path in ('/api/save-model-hamiltonian-input', '/api/run-submit', '/api/wiki/approve'):
                    status, _, text = self.request(path, method='POST', body=body, **headers)
                    self.assertEqual(status, 403, (path, headers))
                    self.assertIn('error', json.loads(text))
            self.assertEqual(os.listdir(root), [])
            for headers in ({}, {'Sec_Fetch_Site': 'same-origin'}, {'Origin': f'http://127.0.0.1:{self.port}'}):
                status, _, text = self.request('/api/save-model-hamiltonian-input', method='POST', body=body, **headers)
                self.assertEqual(status, 200, text)

    def test_same_origin_holds_behind_a_proxy_that_rewrites_host(self):
        self.assertTrue(is_same_origin({'Sec-Fetch-Site': 'same-origin', 'Origin': 'https://hub.example', 'Host': 'inner:80'}))

    def test_local_server_refuses_foreign_host_names(self):
        self.serve()
        status, _, text = self.request('/api/capabilities', Host='evil.example')
        self.assertEqual(status, 403)
        self.assertIn('--require-token', json.loads(text)['error'])
        self.assertEqual(self.request('/api/capabilities', Host='localhost:9')[0], 200)
        for host, expected in (('127.0.0.1:80', True), ('[::1]:80', True), ('localhost', True), ('0.0.0.0', False),
                               ('localhost.evil.example', False), ('', False), (None, False)):
            self.assertEqual(is_loopback(host), expected, host)

    def test_token_admits_only_its_holder_and_moves_into_a_cookie(self):
        self.serve(access_token='secret-token')
        for path in ('/', '/?token=wrong', '/?token=', '/api/capabilities', '/assets/shared.js', '/computational-study/'):
            self.assertEqual(self.request(path)[0], 403, path)
        self.assertEqual(self.request('/api/capabilities', method='POST', body='{}')[0], 403)
        status, headers, _ = self.request('/?token=secret-token', Host='hub.example')
        self.assertEqual((status, headers['Location']), (302, './'))
        cookie, *attributes = headers['Set-Cookie'].split('; ')
        self.assertIn('HttpOnly', attributes)
        # A Path would expose the token to other applications on a shared hub domain.
        self.assertFalse(any(item.lower().startswith(('path', 'domain')) for item in attributes))
        self.assertIn(str(self.port), cookie)
        self.assertEqual(self.request('/', Cookie=cookie, Host='hub.example')[0], 200)
        self.assertEqual(self.request('/api/capabilities', method='POST', body='{}', Cookie=cookie)[0], 200)
        self.assertEqual(self.request('/', Cookie='prefs={"theme": "dark"}; ' + cookie)[0], 200)  # another local program
        self.assertEqual(self.request('/', Cookie=cookie + 'x')[0], 403)
        # The cookie alone does not let another site act for the user.
        self.assertEqual(self.request('/api/capabilities', method='POST', body='{}', Cookie=cookie,
                                      Sec_Fetch_Site='cross-site')[0], 403)

    def test_token_is_not_logged(self):
        self.serve(access_token='secret-token')
        with self.assertLogs('pyscf_agent.web.server', 'INFO') as logs:
            self.request('/?token=secret-token')
        self.assertNotIn('secret-token', ''.join(logs.output))

    def test_pages_and_redirects_stay_below_a_proxy_prefix(self):
        self.serve()
        for page in ('computational-study', 'model-hamiltonian-builder', 'wiki', 'task-monitor'):
            status, headers, _ = self.request(f'/{page}?a=1')
            self.assertEqual((status, headers['Location']), (302, f'{page}/?a=1'))
        for path in ('/', '/computational-study/', '/model-hamiltonian-builder/', '/wiki/', '/task-monitor/'):
            status, _, html = self.request(path)
            self.assertEqual(status, 200, path)
            self.assertEqual(re.findall(r'\b(?:href|src)="/[^"]*"', html), [], path)
            for url in re.findall(r'\b(?:href|src)="([^"#:]+)"', html):
                target = url.split('?')[0]
                resolved = os.path.normpath(os.path.join(path, target)) + ('/' if target.endswith('/') else '')
                self.assertEqual(self.request(resolved.replace('//', '/'))[0], 200, (path, url))


class WebServerCommandTests(unittest.TestCase):
    def start(self, *arguments, **environment):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / 'state.json'
        env = {key: value for key, value in os.environ.items() if key != 'JUPYTERHUB_SERVICE_PREFIX'}
        process = subprocess.Popen(
            [sys.executable, '-m', 'pyscf_agent.web.server', '--no-open-browser', '--work-dir', directory.name,
             '--workbench-state', str(self.state), *arguments],
            cwd=ROOT, env={**env, **environment}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def stop():
            process.kill()
            process.communicate()
        self.addCleanup(stop)
        return process

    def wait_for_state(self, process):
        deadline = time.monotonic() + 30
        while not self.state.is_file():
            self.assertIsNone(process.poll())
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        return json.loads(self.state.read_text())

    def test_jupyterhub_server_uses_a_token_and_prints_its_proxy_path(self):
        process = self.start('--port', '0', JUPYTERHUB_SERVICE_PREFIX='/user/ada/')
        state = self.wait_for_state(process)
        self.assertEqual(stat.S_IMODE(self.state.stat().st_mode), 0o600)
        self.assertGreaterEqual(len(state['token']), 32)
        output = ''.join(process.stdout.readline() for _ in range(3))
        self.assertIn('/user/ada/proxy/{port}/?token={token}'.format(**state), output)

    def test_ordinary_local_server_needs_no_token(self):
        process = self.start('--port', '0')
        self.assertNotIn('token', self.wait_for_state(process))

    def test_used_port_is_reported_without_a_traceback(self):
        with socket.create_server(('127.0.0.1', 0)) as occupied:
            process = self.start('--port', str(occupied.getsockname()[1]))
            output, _ = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 1)
        self.assertIn('--port 0', output)
        self.assertNotIn('Traceback', output)


if __name__ == '__main__':
    unittest.main()
