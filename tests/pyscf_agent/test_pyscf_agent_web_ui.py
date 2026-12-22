"""Check the rendered assistant form and exercise its scripts with offline responses."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

from pyscf_agent.web.ui import build_index_html


ASSETS = Path(__file__).resolve().parents[2] / 'pyscf_agent' / 'web_assets'


class AssistantPage(HTMLParser):
    """Read actual form defaults so tests exercise the Python to JavaScript handoff."""

    def __init__(self, **kwargs):
        super().__init__()
        self.html = build_index_html(**kwargs)
        self.controls = {}
        self.options = {}
        self.outputs = {}
        self.scripts = []
        self.inline_script = ''
        self.select_id = self.output_group = None
        self.in_script = False
        self.feed(self.html)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        key = attrs.get('id')
        if key:
            if key in self.controls:
                raise ValueError(f'Duplicate control ID {key}')
            self.controls[key] = attrs
        if tag == 'select':
            self.select_id = key
            self.options[key] = []
        elif tag == 'option' and self.select_id:
            values = self.options[self.select_id]
            if not values or 'selected' in attrs:
                self.controls[self.select_id]['value'] = attrs['value']
            values.append(attrs['value'])
        elif 'data-output-family' in attrs:
            self.output_group = key
            self.outputs[key] = []
        elif attrs.get('name') == 'outputs':
            self.outputs[self.output_group].append(attrs)
        elif tag == 'script':
            if 'src' in attrs:
                self.scripts.append(attrs['src'].split('?')[0].split('/')[-1])
            else:
                self.in_script = True

    def handle_endtag(self, tag):
        if tag == 'select':
            self.select_id = None
        elif tag == 'script':
            self.in_script = False
        elif tag == 'div':
            self.output_group = None

    def handle_data(self, data):
        if self.in_script:
            self.inline_script += data


class WebUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = AssistantPage()

    def test_page_loads_versioned_assets_in_dependency_order(self):
        self.assertIn('<title>Calculation Assistant</title>', self.page.html)
        self.assertIn('<h1 id="hero-title">Calculation Assistant</h1>', self.page.html)
        self.assertRegex(self.page.html, r'\"assets/assistant\.css\?v=[0-9a-f]{12}')
        self.assertRegex(self.page.html, r'\"assets/assistant-core\.js\?v=[0-9a-f]{12}')
        scripts = self.page.scripts
        self.assertLess(scripts.index('shared.js'), scripts.index('assistant-core.js'))
        self.assertLess(scripts.index('execution-targets.js'), scripts.index('assistant-init.js'))
        self.assertLess(scripts.index('assistant-actions.js'), scripts.index('assistant-init.js'))

    def test_prepare_cache_scope_uses_configured_builder_or_fallback(self):
        builder = SimpleNamespace(get_llm_cache_scope=lambda: 'llm:test:supported')
        configured = AssistantPage(llm_request_builder_module=builder)
        self.assertIn('currentPrepareCacheScope = "llm:unknown"', self.page.inline_script)
        self.assertIn('currentPrepareCacheScope = "llm:test:supported"', configured.inline_script)

    def test_initial_task_and_execution_controls(self):
        fields = self.page.controls
        self.assertEqual(fields['task-family']['value'], 'molecular')
        self.assertCountEqual(
            self.page.options['task-family'], ['molecular', 'model_hamiltonian', 'periodic']
        )
        for key in (
            'task-session-select',
            'new-task',
            'work-dir',
            'execution-target',
            'resource-profile',
        ):
            self.assertIn(key, fields)
        self.assertNotIn('disabled', fields['run'])
        self.assertIn('disabled', fields['confirm-compute'])
        self.assertIn('disabled', fields['refresh-status'])

    def test_molecular_solver_and_root_constraints(self):
        fields = self.page.controls
        self.assertEqual(fields['restricted']['value'], 'auto')
        self.assertEqual(fields['active-space-solver']['value'], 'fci')
        self.assertIn('block2_dmrg', self.page.options['active-space-solver'])
        self.assertEqual(fields['active-space-solver-hint']['data-optional-dependency'], 'block2')
        self.assertEqual(fields['state-target-nroots']['min'], '1')
        self.assertEqual(fields['sc-nevpt2-root']['min'], '0')
        self.assertEqual(fields['sc-nevpt2-root']['max'], '0')
        self.assertTrue(
            {'__off__', '', 'def2-svp-jkfit'}.issubset(self.page.options['density-fitting-auxbasis'])
        )

    def test_model_builder_and_solver_choices(self):
        fields = self.page.controls
        self.assertIn('open-model-builder', fields)
        self.assertEqual(fields['model-hamiltonian-input-file']['type'], 'hidden')
        self.assertEqual(fields['model-solver']['value'], 'fci')
        self.assertEqual(fields['model-nroots']['min'], '1')
        self.assertTrue(
            {'mp2', 'ccsd', 'ccsd_t', 'block2_dmrg', 'dmet'}.issubset(self.page.options['model-solver'])
        )
        self.assertIn('block2_dmrg', self.page.options['model-dmet-impurity-solver'])
        self.assertIn('primitive_cell', self.page.options['model-dmet-fragment-mode'])
        self.assertEqual(fields['model-dmet-reference-density']['value'], 'pm')
        self.assertIn(
            'strong_correlation_diagnostics',
            [item['value'] for item in self.page.outputs['model-output-group']],
        )

    def test_periodic_import_and_band_structure_options(self):
        upload = self.page.controls['periodic-file']
        self.assertEqual(upload['type'], 'file')
        self.assertNotIn('accept', upload)
        self.assertCountEqual(
            self.page.options['periodic-band-path-mode'], ['auto', 'seekpath', 'custom', 'explicit']
        )
        self.assertTrue(
            {'gw', 'hf_dmft', 'gw_dmft'}.issubset(self.page.options['periodic-correlation-treatment'])
        )


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class AssistantBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = AssistantPage()
        # Load the same inline state and assistant scripts as the page. Skip browser startup.
        scripts = [
            (ASSETS / name).read_text(encoding='utf-8')
            for name in page.scripts
            if name.startswith('assistant-') and name != 'assistant-init.js'
        ]
        cls.source = '\n'.join(
            [
                'const controls = ' + json.dumps(page.controls) + ';',
                'const outputs = ' + json.dumps(page.outputs) + ';',
                r"""
            const assert = require('node:assert/strict');
            const noop = () => {};
            const selectedExecutionTarget = () => 'local';
            const selectedResourceProfile = () => 'small';
            const field = id => controls[id];
            for (const item of Object.values(controls)) {
              item.value ??= '';
              item.checked = 'checked' in item;
              item.disabled = 'disabled' in item;
              item.classList = {add: noop, remove: noop, toggle: noop};
              item.setAttribute = item.removeAttribute = item.focus = item.scrollIntoView = noop;
            }
            const document = {
              getElementById: field,
              querySelectorAll: selector => outputs[selector.split(' ')[0].slice(1)].filter(o => 'checked' in o),
            };
            const requests = [];
            const responses = {};
            const AgentUI = {appUrl: path => path};
            async function fetch(path, options) {
              const body = JSON.parse(options.body);
              requests.push({path, body});
              if (!(path in responses)) throw Error('Unexpected request to ' + path);
              return {ok: true, status: 200, json: async () => responses[path]};
            }
            """,
                page.inline_script,
                *scripts,
                """
            renderConversation = renderPreparationState = renderStatus = setRunState = noop;
            updateActiveTaskSessionStatus = snapshotCurrentTaskSession = noop;
            """,
            ]
        )

    def run_js(self, body):
        source = '\n'.join(
            [
                self.source,
                '(async () => {',
                body,
                '})().catch(e => {console.error(e); process.exitCode = 1;});',
            ]
        )
        result = subprocess.run(
            ['node', '--input-type=commonjs', '-'],
            input=source,
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_molecular_form_keeps_method_specific_options(self):
        self.run_js("""
            let task = collectFormData();
            assert.deepEqual([task.charge, task.spin], [0, 0]);
            assert.deepEqual(task.density_fitting, {enabled: false, auxbasis: null, apply_to: 'scf'});
            field('method').value = 'dft';
            field('density-fitting-auxbasis').value = '';
            task = collectFormData();
            assert.equal(task.xc, field('xc').value);
            assert.deepEqual(task.density_fitting, {enabled: true, auxbasis: null, apply_to: 'scf'});
            field('method').value = 'casscf';
            field('density-fitting-auxbasis').value = 'def2-svp-jkfit';
            field('state-target-nroots').value = '2';
            task = collectFormData();
            assert.equal(task.xc, null);
            assert.equal(task.density_fitting.auxbasis, 'def2-svp-jkfit');
            assert.deepEqual(task.active_space.target_solver_options, {nroots: 2, state_average_weights: [0.5, 0.5]});
            assert.ok(task.outputs.includes('excited_states'));
        """)

    def test_periodic_band_path_defaults_and_explicit_points(self):
        self.run_js(r"""
            field('task-family').value = 'periodic';
            const task = collectFormData();
            const cell = task.periodic;
            assert.deepEqual([cell.basis, cell.pseudo], ['gth-szv-molopt-sr', 'gth-pbe']);
            assert.deepEqual([cell.kpoint_scheme, cell.density_fitting_method, cell.exxdiv], ['gamma_centered', 'fft', 'ewald']);
            assert.deepEqual([cell.band_path_mode, cell.band_path_npoints, cell.band_path_symprec], ['auto', 80, 1e-5]);
            assert.deepEqual(task.outputs, ['energy', 'band_gap', 'fermi_energy']);
            outputs['periodic-output-group'].find(o => o.value === 'band_structure').checked = true;
            assert.ok(collectFormData().outputs.includes('band_structure'));
            field('periodic-band-path-mode').value = 'explicit';
            field('periodic-band-path').value = 'GX';
            field('periodic-band-special-points').value = 'G: 0 0 0\nX: 0.5 0 0';
            const explicit = collectFormData().periodic;
            assert.equal(explicit.band_path, 'GX');
            assert.deepEqual(explicit.band_path_special_points, {G: [0, 0, 0], X: [0.5, 0, 0]});
            field('periodic-band-path-mode').value = 'seekpath';
            const automatic = collectFormData().periodic;
            assert.equal(automatic.band_path, null);
            assert.deepEqual(automatic.band_path_special_points, {});
            assert.equal(automatic.band_path_reference_distance, 0.025);
        """)

    def test_multiroot_summary_distinguishes_reference_and_casscf_convergence(self):
        self.run_js("""
            renderDefaultsAndRetries = renderDiagnostics = renderAttempts = noop;
            const tables = {};
            renderTableWithNotes = (id, headers, rows) => {tables[id] = {headers, rows};};
            renderSummary({
              execution_status: 'completed',
              task_spec: {task_type: 'molecular', method: {name: 'casscf'}},
              structured_results: {converged: false, reference_converged: true, energy_unit: 'Ha',
                requested_root_count: 2, state_energies: [-1.25, -1], excitation_energies: [0, 0.25]},
            });
            const summary = Object.fromEntries(tables.summary.rows);
            assert.equal(summary['Initial reference converged'], 'yes');
            assert.equal(summary['CASSCF converged'], 'no');
            const {headers, rows} = tables['state-energies'];
            assert.deepEqual(headers, ['Root', 'Total energy (Ha)', 'Excitation energy (Ha)']);
            assert.deepEqual(rows.map(([root, energy, gap]) => [root, Number(energy), Number(gap)]),
                             [['0 (ground)', -1.25, 0], ['1', -1, 0.25]]);
        """)

    def test_empty_structure_blocks_preparation_and_clears_previous_confirmation(self):
        self.run_js("""
            field('request').value = field('atom').value = '';
            renderComputeConfirmPanel('Ready', 'previous request');
            await runAgent();
            assert.deepEqual(lastPreparedPayload.missing_fields, ['atom']);
            assert.equal(lastPreparedPayload.status, 'needs_clarification');
            assert.ok(field('atom-validation').textContent);
            assert.equal(field('confirm-compute').disabled, true);
            await confirmCompute();
            assert.deepEqual(requests, []);
        """)

    def test_each_family_requires_explicit_confirmation_before_submission(self):
        self.run_js("""
            field('request').value = '';
            field('atom').value = 'He 0 0 0';
            field('model-hamiltonian-input-file').value = 'model.json';
            field('periodic-structure-text').value = 'unit cell';
            applyTaskSpecToForm = noop;
            validatePeriodicFormControls = () => '';
            previewPeriodicStructure = async () => true;
            responses['/api/prepare'] = {status: 'ready', execution_request_text: JSON.stringify(collectFormData())};
            const submitted = [];
            executePreparedRequest = async text => submitted.push(JSON.parse(text).task_type);
            for (const family of ['molecular', 'model_hamiltonian', 'periodic']) {
              field('task-family').value = family;
              await runAgent();
              assert.deepEqual(submitted, []);
              assert.equal(field('confirm-compute').disabled, false);
              await confirmCompute();
              assert.deepEqual(submitted.splice(0), [family]);
            }
            assert.deepEqual(requests.map(r => r.path), ['/api/prepare']);
        """)

    def test_model_edit_updates_the_reviewed_request_and_preview(self):
        self.run_js("""
            field('task-family').value = 'model_hamiltonian';
            field('model-hamiltonian-input-file').value = 'original.json';
            field('request').value = 'Change hopping to 2';
            currentTaskLifecycle = {revision: 1};
            const updated = {...collectFormData(), model_hamiltonian_input_file: 'updated.json'};
            responses['/api/model-hamiltonian-edit'] = {status: 'ready', structured_request: updated,
                                                       lifecycle: {revision: 2}};
            let preview;
            applyTaskSpecToForm = task => field('model-hamiltonian-input-file').value = task.model_hamiltonian_input_file;
            previewModelHamiltonianStructure = async () => {preview = field('model-hamiltonian-input-file').value;};
            await runAgent();
            assert.equal(requests.length, 1);
            assert.equal(requests[0].body.lifecycle.revision, 1);
            assert.equal(requests[0].body.request, 'Change hopping to 2');
            assert.equal(currentTaskLifecycle.revision, 2);
            assert.equal(preview, 'updated.json');
            assert.deepEqual(JSON.parse(pendingExecutionRequest), updated);
        """)

    def test_active_space_approval_waits_for_the_review_response(self):
        self.run_js("""
            pendingApproval = {type: 'active_space', target_solver: 'block2_dmrg'};
            field('approval-atom').value = JSON.stringify({ncas: 2, nelecas: 2, orbital_indices: [0, 1]});
            setSelectValue = (id, value) => {field(id).value = value;};
            writeActiveSpaceContractToForm = syncMethodControls = updateActiveSpaceSummary = clearApprovalPanel = noop;
            responses['/api/task-review-action'] = {lifecycle: {stage: 'ready'}};
            const approval = approvePendingActiveSpace();
            assert.equal(field('confirm-compute').disabled, true);
            await approval;
            assert.equal(requests[0].body.review_type, 'active_space');
            assert.equal(currentTaskLifecycle.stage, 'ready');
            assert.equal(field('confirm-compute').disabled, false);
            const task = JSON.parse(pendingExecutionRequest);
            assert.equal(task.active_space.approved, true);
            assert.equal(task.solver.name, 'block2_dmrg');
        """)

    def test_concurrent_stop_clicks_send_one_cancellation_for_the_active_run(self):
        self.run_js("""
            setCalculationControls = noop;
            calculationInProgress = true;
            activeRunHandle = {run_id: 'r1'};
            activeRunTarget = 'local';
            responses['/api/run-cancel'] = {status: {state: 'cancelled'}};
            assert.deepEqual(await Promise.all([stopActiveCalculation(), stopActiveCalculation()]), [true, true]);
            assert.equal(requests.length, 1);
            assert.deepEqual(requests[0].body.handle, activeRunHandle);
            assert.equal(requests[0].body.execution_target, 'local');
            assert.equal(activeRunLastState, 'cancelled');
        """)

    def test_status_refresh_recovers_interrupted_polling_and_collects_once(self):
        self.run_js("""
            beginTaskExecutionRun = () => ({runId: 'r1', workDir: 'runs'});
            invalidateResultAnalysis = setCalculationControls = updateRunDirectoryFromHandle = noop;
            applyCollectedRunPayload = payload => {lastExecutionPayload = payload;};
            const handle = {run_id: 'r1'};
            responses['/api/run-submit'] = {handle};
            // No status response on the first poll. The handle must survive the interruption.
            assert.equal(await executePreparedRequest('prepared'), false);
            assert.deepEqual(requests.map(r => r.path), ['/api/run-submit', '/api/run-status']);
            assert.equal(requests[0].body.resource_profile, 'small');
            assert.deepEqual(activeRunHandle, handle);
            assert.equal(field('refresh-status').disabled, false);
            responses['/api/run-status'] = {status: {state: 'completed', report_available: true}};
            responses['/api/run-collect'] = {run_id: 'r1'};
            assert.ok(await refreshActiveRunStatus());
            assert.ok(await refreshActiveRunStatus());
            const collected = requests.filter(r => r.path === '/api/run-collect');
            assert.equal(collected.length, 1);
            assert.deepEqual(collected[0].body.handle, handle);
            assert.equal(collected[0].body.prepared_request, 'prepared');
            assert.equal(collected[0].body.execution_target, 'local');
        """)


if __name__ == '__main__':
    unittest.main()
