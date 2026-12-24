from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest

from tests.computational_study_agent.support import SHARED_WEB_ASSET_DIR, StudyAgentTestCase, planner_ui_source
from computational_study_agent.application import StudyApplicationService
from computational_study_agent.web_ui import build_study_index_html


class PlannerWebUiTests(StudyAgentTestCase):
    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_initial_scan_receipt_does_not_hide_refined_active_space_review(self):
        assets = Path(__file__).resolve().parents[2] / 'computational_study_agent' / 'web_assets'
        source = '\n'.join((assets / name).read_text() for name in (
            'planner-adaptive-decisions.js', 'planner-adaptive-review.js',
            'planner-rendering.js',
        ))
        script = source + """
          const assert = require('node:assert/strict');
          let currentReviewGate = null;
          let currentExecution = {};
          const elements = {};
          const document = {getElementById: id => elements[id] ||= {}};
          function currentStudyMode() { return 'adaptive'; }
          function deepCopy(value) { return JSON.parse(JSON.stringify(value)); }
          function escapeHtml(value) { return String(value); }
          function renderTable() {}
          function costEstimateRequiresApproval() { return false; }
          function renderReviewGate(gate) { currentReviewGate = gate; }
          function executionStatusSummary() { return '12/12 terminal'; }
          const report = {status: 'pending_review',
            comparison_table: [{case_id: 'case-0006', method: 'hf', status: 'succeeded'}],
            adaptive: {
              initial_scan_plan: {system_type: 'molecular', cases: [
                {case_id: 'case-0006', request: {task_type: 'molecular', method: 'hf'}}]},
              refined_plan: {system_type: 'molecular', cases: [
                {case_id: 'case-0006', request: {task_type: 'molecular', method: {name: 'casscf'},
                  solver: {name: 'fci'}, active_space: {ncas: 6, nelecas: 6, approved: false}}}]},
              refined_report: null,
              decision_log: [{case_id: 'case-0006', recommended_method: 'casscf', level: 'strong'}],
              workflow: {stage: 'active_space_review_required', active_plan_kind: 'refined',
                pending_case_ids: ['case-0006'],
                allowed_actions: [{id: 'approve_active_space', label: 'Approve Active Space'}]},
            }};
          assert.deepEqual(adaptiveRefinedRows(report), []);
          assert.deepEqual(planMethodList(report.adaptive.refined_plan), ['CASSCF']);
          assert.deepEqual(planMethodList(report.adaptive.initial_scan_plan), ['HF']);
          const model = {system_type: 'model_hamiltonian', cases: [
            {request: {method: 'hf'}, prepared_task: {task_spec: {solver: {name: 'fci'}}}}]};
          assert.deepEqual(planMethodList(model), ['FCI']);
          assert.equal(renderPlanCaseTable(model)[0].solver, 'fci');
          assert.equal(renderPlanCaseTable(report.adaptive.refined_plan)[0].method, 'casscf');
          const actual = renderPlanCaseTable(report.adaptive.refined_plan, [], [], [
            {case_id: 'case-0006', task_report: {task_spec: {method: {name: 'casci'}, system: {basis: 'sto-3g'}},
              compact_results: {cas_nelecas: 2, cas_ncas: 2}}}])[0];
          assert.equal(actual.method, 'casci');
          assert.equal(actual.basis, 'sto-3g');
          assert.equal(actual.active_space, 'CAS(2, 2)');
          const gate = reviewGateForStudyReport(report);
          assert.equal(gate.kind, 'active_space_approval');
          assert.equal(gate.items[0].status, 'approval required');
          assert.equal(gate.actions[0].id, 'approve_active_space');
          renderReviewGate(gate);
          renderExecutionRecovery({status: 'interrupted', can_collect: true});
          assert.equal(currentReviewGate, gate);
          renderAdaptiveState(report);
          const markup = elements['adaptive-summary'].innerHTML;
          assert(markup.includes('approval required'));
          assert(!markup.includes('Final status'));
          assert.equal((markup.match(/>complete</g) || []).length, 1);
          // Static and completed adaptive reports still expose actual results,
          // including merged recovery rows at the top level.
          const finalRows = [{case_id: 'case-0006', method: 'casscf', status: 'succeeded'}];
          assert.deepEqual(adaptiveRefinedRows({comparison_table: finalRows}), finalRows);
          report.adaptive.refined_report = {comparison_table: finalRows};
          report.comparison_table = finalRows;
          assert.deepEqual(adaptiveRefinedRows(report), finalRows);
          currentReviewGate = null;
          renderExecutionRecovery({status: 'interrupted', can_collect: true});
          assert.equal(currentReviewGate.kind, 'execution_recovery');
        """
        result = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_recovery_guidance_uses_report_errors_and_backend_actions_for_static_studies(self):
        assets = Path(__file__).resolve().parents[2] / 'computational_study_agent' / 'web_assets'
        source = '\n'.join((assets / name).read_text() for name in (
            'planner-core.js', 'planner-adaptive-review.js', 'planner-adaptive-decisions.js',
        ))
        script = source + """
          const assert = require('node:assert/strict');
          const failed = {case_id: 'case-0003', status: 'failed', solver: 'dmet',
            next_step: 'Increase max_cycle and promote to CASSCF'};
          const unconverged = {case_id: 'case-0012', status: 'unconverged', solver: 'dmet'};
          const report = {
            comparison_table: [failed, unconverged],
            cases: [{case_id: 'case-0003', task_report: {errors: [
              {message: 'PySCF execution failed: Internal Error.'},
            ]}}],
          };
          const gate = {kind: 'adaptive_unresolved_refined_cases', case_ids: ['case-0003'],
            actions: [{id: 'show_case_guidance', label: 'Show Failure Details'},
              {id: 'acknowledge', label: 'Acknowledge'}]};
          const message = reviewPlanTableGuidance(gate, report);
          assert(message.includes('Internal Error.'));
          assert(message.includes('provider log'));
          assert(!message.includes('CASSCF'));
          assert(!message.includes('Increase max_cycle'));
          assert(!message.includes('case-0012'));
          gate.actions.unshift({id: 'retry_dmet_without_impurity_diis', case_ids: ['case-0003'],
            label: 'Prepare Retry without Impurity SCF DIIS',
            description: 'Retry this case with solver.options.impurity_scf_diis=false (previously true).'});
          const normalized = reviewActionsFromWorkflow({allowed_actions: gate.actions});
          assert.equal(normalized[0].id, 'retry_dmet_without_impurity_diis');
          assert(normalized[0].description.includes('previously true'));
          const retryMessage = reviewPlanTableGuidance({...gate, actions: normalized}, report);
          assert(retryMessage.includes('Options: Prepare Retry without Impurity SCF DIIS'));
          assert(retryMessage.includes('impurity_scf_diis=false'));
          assert(!retryMessage.includes('increasing iterations does not address'));
          gate.case_ids = ['case-0012'];
          gate.actions = [{id: 'increase_dmet_iterations',
            label: 'Increase DMET Outer Iterations (max_iterations)', case_ids: ['case-0012']}];
          const dmetMessage = reviewPlanTableGuidance(gate, report);
          assert(dmetMessage.includes('Options: Increase DMET Outer Iterations'));
          assert(dmetMessage.includes('solver.options.max_iterations'));
          assert(!dmetMessage.includes('CASSCF'));
          assert.equal(adaptiveUnresolvedSuggestion({status: 'failed', solver: 'block2_dmrg',
            dmrg_recovery_summary: 'Select a larger memory profile.'}), 'Select a larger memory profile.');
        """
        subprocess.run(['node', '--input-type=commonjs', '-'], input=script, check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_blank_task_accepts_a_scan_written_as_sweep(self):
        # The language model starts from the blank draft and keeps its fields.
        source = (Path(__file__).parents[2] / 'computational_study_agent/web_assets/planner-spec.js').read_text()
        script = ("const normalizeSystemType = (value) => value;\n"
                  + source[source.index('function blankStudySpecForSystem('):source.index('function updatePlannerComposerForSystem(')]
                  + "\nconsole.log(JSON.stringify(['molecular', 'model_hamiltonian'].map(blankStudySpecForSystem)));")
        molecular, model = json.loads(subprocess.run(
            ['node', '-e', script], check=True, capture_output=True, text=True).stdout)
        molecular.update(objective='N2 scan', sweep={'bond': [1.0, 1.5]}, base_task={
            'atom': 'N 0 0 0; N 0 0 $bond', 'basis': 'sto-3g', 'method': 'hf'})
        model.update(objective='U scan', sweep={'U': [2, 4]}, base_model_spec={
            'nsites': 2, 'nelec': [1, 1], 'sites': [{'id': 0, 'U': 1}, {'id': 1, 'U': 1}],
            'bonds': [{'source': 0, 'target': 1, 't': 1}]})
        for draft in (molecular, model):
            with self.subTest(system=draft['system_type']):
                result = StudyApplicationService().prepare_plan(draft)
                self.assertEqual(len(result.plan.cases), 2)
                self.assertEqual(list(result.validation_issues), [])

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_molecular_task_preview_resolves_scan_coordinates(self):
        html = planner_ui_source(build_study_index_html())
        preview_source = html[
            html.index('function firstPreviewCaseVariables(spec)'):
            html.index('function renderMolecularTaskSetup(spec)')
        ]
        preview_source += html[
            html.index('function planInputResolutionMarkup(plan)'):
            html.index('function costEstimateRequiresApproval(estimate)')
        ]
        script = """
          const assert = require('node:assert/strict');
          const summary = {};
          const document = { getElementById: () => summary };
          %s
          const { escapeHtml } = AgentUI;
          let currentPlan = null;
          %s
          const spec = {
            case_design: { mode: 'grid', variables: { bond_length: [0.8, 1.2] } },
            base_task: { atom: 'N 0 0 0; N 0 0 ${bond_length}', unit: 'Angstrom' },
          };
          const draftPreview = molecularPreviewTask(spec, spec.base_task);
          if (!draftPreview.resolved || draftPreview.atom !== 'N 0 0 0; N 0 0 0.8') {
            throw new Error('Draft preview did not resolve the first scan coordinate.');
          }
          currentPlan = {
            system_type: 'molecular',
            cases: [{ request: { task_type: 'molecular', atom: 'N 0 0 0; N 0 0 1.2', unit: 'Angstrom' } }],
          };
          const plannedPreview = molecularPreviewTask(spec, spec.base_task);
          if (plannedPreview.atom !== 'N 0 0 0; N 0 0 1.2') {
            throw new Error('Preview did not prefer the resolved planned case.');
          }
          renderPlanSummary({ ...currentPlan, input_resolutions: [
            { field: 'method.name', supplied: 'Kohn-Sham', resolved: 'dft', case_ids: ['case-0001'] },
            { field: 'solver.name', supplied: '<solver>', resolved: 'fci',
              case_ids: Array.from({ length: 500 }, (_, i) => 'scan-' + i) },
            { field: 'solver.options.sweeps', supplied: '12', resolved: null, case_ids: ['case-0002'] },
          ] });
          assert.match(summary.innerHTML, /solver.options.sweeps.*12.*→ not used.*case-0002/);
          assert.match(summary.innerHTML, /method.name.*Kohn-Sham.*→.*dft.*case-0001/);
          assert.match(summary.innerHTML, /solver.name.*&lt;solver&gt;.*→.*fci.*500 cases/);
          assert.doesNotMatch(summary.innerHTML, /scan-|<solver>/);
          renderPlanSummary(currentPlan);
          assert.doesNotMatch(summary.innerHTML, /input-resolutions|Kohn-Sham/);
        """ % ((SHARED_WEB_ASSET_DIR / 'shared.js').read_text(encoding='utf-8'), preview_source)
        subprocess.run(['node', '--input-type=commonjs', '-'], input=script, check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_frontend_consumes_backend_adaptive_workflow_without_rebuilding_it(self):
        html = planner_ui_source(build_study_index_html())
        self.assertNotIn('function refreshAdaptiveWorkflow(', html)
        self.assertNotIn('function mergeReportPayloadByCase(', html)
        self.assertNotIn('function adaptiveReportWithApprovedRefinedResults(', html)
        workflow_source = html[
            html.index('function adaptiveWorkflow(payload)'):
            html.index('function adaptivePlanByKind(adaptive, planKind)')
        ]
        script = """
          %s
          const workflow = {
            schema: 'pyscf-agent.adaptive-workflow.v1',
            stage: 'recovery_review_required',
            allowed_actions: [{ id: 'increase_recovery_max_cycle' }],
          };
          const payload = { adaptive: { workflow } };
          const result = adaptiveWorkflow(payload);
          if (result !== workflow || result.stage !== 'recovery_review_required') {
            throw new Error('The frontend did not consume the backend workflow object directly.');
          }
          const staticPayload = { workflow };
          if (adaptiveWorkflow(staticPayload) !== workflow) {
            throw new Error('The frontend did not consume the static study workflow object directly.');
          }
        """ % workflow_source
        subprocess.run(['node', '--input-type=commonjs', '-'], input=script, check=True, capture_output=True, text=True)

    @unittest.skipUnless(shutil.which('node'), 'node is not installed')
    def test_planner_correlation_level_is_evidence_driven(self):
        html = planner_ui_source(build_study_index_html())
        correlation_source = html[
            html.index('function reviewCorrelationLevel(decision = {}, result = {}, structured = {})'):
            html.index('function adaptiveStatusClass(status)')
        ]
        script = """
          function deepCopy(value) { return JSON.parse(JSON.stringify(value)); }
          %s
          const levels = {
            failedSolverStress: reviewCorrelationLevel(
              { level: 'strong', diagnostic_level: 'moderate', solver_stress_level: 'strong', tags: ['review_active_space'] },
              { method: 'casscf', status: 'failed' },
              {}
            ),
            recoveredSolverStress: reviewCorrelationLevel(
              { level: 'strong', diagnostic_level: 'moderate', physics_level: 'weak', solver_stress_level: 'strong' },
              { method: 'casscf', status: 'succeeded' },
              {}
            ),
            blockedApproval: reviewCorrelationLevel(
              { level: 'moderate', tags: ['requires_active_space_approval'] },
              { method: 'casscf', status: 'blocked' },
              {}
            ),
            successfulCasscf: reviewCorrelationLevel(
              { level: 'moderate' },
              { method: 'casscf', status: 'succeeded' },
              {}
            ),
            weakFci: reviewCorrelationLevel({ level: 'weak' }, { method: 'fci', status: 'succeeded' }, {}),
            modelSolverStress: reviewCorrelationLevel({}, {}, {
              strong_correlation_diagnostics: {
                kind: 'strong_correlation_diagnostics', level: 'strong', physics_level: 'weak', solver_stress_level: 'strong',
              },
            }),
            modelMissingEvidence: reviewCorrelationLevel({}, {}, {
              strong_correlation_diagnostics: {
                kind: 'strong_correlation_diagnostics', level: 'strong', physics_level: 'unknown', solver_stress_level: 'strong',
              },
            }),
          };
          process.stdout.write(JSON.stringify({ levels }));
        """ % correlation_source

        completed = subprocess.run(
            [shutil.which('node'), '--input-type=commonjs', '-'],
            input=script,
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(completed.stdout)
        self.assertEqual(payload['levels']['failedSolverStress'], 'moderate')
        self.assertEqual(payload['levels']['recoveredSolverStress'], 'moderate')
        self.assertEqual(payload['levels']['blockedApproval'], 'moderate')
        self.assertEqual(payload['levels']['successfulCasscf'], 'moderate')
        self.assertEqual(payload['levels']['weakFci'], 'weak')
        self.assertEqual(payload['levels']['modelSolverStress'], 'weak')
        self.assertEqual(payload['levels']['modelMissingEvidence'], 'unknown')
