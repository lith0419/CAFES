"""Saved-report rendering must work without example-specific identifiers."""

import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class SavedReportRenderingTests(unittest.TestCase):
    def run_script(self, script):
        root = Path(__file__).resolve().parents[2]
        shared = root / 'pyscf_agent' / 'web_assets' / 'shared.js'
        rendering = root / 'computational_study_agent' / 'web_assets' / 'planner-rendering.js'
        source = shared.read_text() + '\n' + rendering.read_text()
        subprocess.run(['node'], input=source + '\n' + script,
                       check=True, capture_output=True, text=True)

    def test_lattice_size_check_shows_selection_and_separate_reference_errors(self):
        self.run_script(r"""
          const assert = require('node:assert/strict');
          global.escapeHtml = AgentUI.escapeHtml;
          const comparison = {
            Lx:16, Ly:16, passed:false, reason:'tolerance_exceeded',
            deltas:{energy_per_site:1.4e-4, mean_double_occupancy:0},
            final_state:'<near-unordered>', reference_final_state:'near-unordered'
          };
          const check = {status:'succeeded', reference_size:[64,64], selected_size:[24,24],
            policy:{tolerances:{energy_per_site:1e-4}}, groups:[
            {U:1,V:1,seed:'af',selected_size:[24,24],comparisons:[comparison],
             scan_series:[{axis:'Ly',fixed_size:16,reference_size:[16,64],
               comparisons:[{...comparison, passed:true, deltas:{energy_per_site:4e-5}}]}]},
            {U:6,V:2,seed:'cdw',selected_size:null,comparisons:[]}
          ]};
          const html = renderLatticeSizeConvergence(check);
          assert(html.includes('Common qualifying size: 24 × 24'));
          assert(html.includes('U = 1, V = 1, AFM seed · Selected 24 × 24'));
          assert(html.includes('CDW seed · No qualifying size'));
          assert(html.includes('square reference (64 × 64)'));
          assert(html.includes('Ly scan · reference 16 × 64'));
          assert(html.includes('Absolute error limits · Energy / site: 1.000e-4'));
          assert(html.includes('1.400e-4') && html.includes('4.000e-5'));
          assert(html.includes('0.000e+0'));
          assert(html.includes('Fail') && html.includes('Pass'));
          assert(html.includes('tolerance exceeded'));
          assert(html.includes('&lt;near-unordered&gt;'));
          assert(!html.includes('<near-unordered>'));
          assert.equal(renderLatticeSizeConvergence(undefined), '');
          const pending = renderLatticeSizeConvergence({status:'incomplete',
              selected_size:null, groups:[{U:1,V:1,seed:'af',
                comparisons:[{...comparison, reason:'missing_result'}]}]});
          assert(pending.includes('Check incomplete') && pending.includes('Unavailable'));
          assert(!pending.includes('No common qualifying size'));
        """)

    def test_missing_receipts_preserve_saved_report_and_live_status_distinction(self):
        self.run_script("""
          const assert = require('node:assert/strict');
          for (const system_type of ['molecular', 'model_hamiltonian', 'periodic']) {
            for (const execution_status of ['succeeded', 'failed']) {
              const report = {study_id: 'arbitrary-study', system_type,
                cases: [{case_id: 'arbitrary-case', task_report: {execution_status}}]};
              const missing = executionStatusSummary({status: 'not_found'}, report);
              assert(missing.includes('saved task reports (execution receipts unavailable)'));
              for (const status of ['running', 'interrupted', 'cancelled', 'results_available']) {
                const text = executionStatusSummary({status}, report);
                assert(text.includes('Execution: ' + status.replace(/_/g, ' ')));
                assert(!text.includes('execution receipts unavailable'));
              }
            }
          }
          for (const report of [null, {}, {cases: []}, {cases: [null, {}]},
              {cases: [{task_report: {}}, {task_report: []}]},
              {example_provenance: {imported: true}}]) {
            assert(executionStatusSummary({status: 'not_found'}, report).includes('Execution: not found'));
          }
          const report = {cases: [{task_report: {execution_status: 'succeeded'}}]};
          assert(executionStatusSummary(null, report).includes('Execution: unknown'));
          const counts = executionStatusSummary({status: 'not_found', task_count: 3,
            task_status_counts: {succeeded: 2, failed: 1}}, report);
          assert(counts.includes('3 planned points: 2 succeeded, 1 failed'));
        """)

    def test_report_restores_all_plot_formats_without_a_directory_convention(self):
        self.run_script("""
          const assert = require('node:assert/strict');
          global.document = {getElementById: () => ({})};
          global.LLM_CONFIGURED = false;
          global.currentReport = null;
          global.currentAnalysisRows = [];
          global.currentAdaptivePreview = null;
          for (const name of ['renderDatasetManifestSummary', 'renderGridRefinementSummary',
              'renderDmetBranchSummary', 'reviewGateForStudyReport']) global[name] = () => '';
          for (const name of ['renderTable', 'renderAdaptiveState', 'renderReviewGate',
              'updateCustomPlotControls', 'updateActiveTaskSessionStatus',
              'snapshotCurrentTaskSession', 'refreshPostprocessContext', 'setStatus']) global[name] = () => {};
          global.escapeHtml = value => String(value);
          global.deepCopy = value => JSON.parse(JSON.stringify(value));
          global.postprocessRows = () => [{}];
          let restored = [];
          global.resetPostprocessing = () => { restored = []; };
          global.renderPostprocessArtifacts = artifacts => { restored = artifacts; };
          const plots = [
            {kind: 'postprocess-plot', path: 'arbitrary/energy.png', mime_type: 'image/png'},
            {kind: 'postprocess-plot', path: 'other/spectrum.svg', mime_type: 'image/svg+xml'},
            {kind: 'postprocess-plot', path: 'results/bands.pdf', mime_type: 'application/pdf'},
          ];
          for (const system_type of ['molecular', 'model_hamiltonian', 'periodic']) {
            renderReport({system_type, status: 'succeeded', cases: [], artifacts: [
              null, ...plots, {kind: 'input-image', path: 'input.png', mime_type: 'image/png'},
              {kind: 'postprocess-plot-spec', path: 'spec.json'},
            ]});
            assert.deepEqual(restored, plots);
          }
          for (const artifacts of [undefined, null, {}, []]) {
            renderReport({status: 'succeeded', artifacts});
            assert.deepEqual(restored, []);
          }
        """)
