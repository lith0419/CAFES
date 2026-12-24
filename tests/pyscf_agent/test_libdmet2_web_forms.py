"""Execute single-task form/approval JavaScript in Node; never run a solver."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest

from pyscf_agent.web.ui import build_index_html, dmet_ui_contract

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / 'pyscf_agent/web_assets'
DOM = r'''
const assert = require('node:assert/strict');
const controls = {};
function control(id) {
  if (!controls[id]) {
    const hidden = new Set();
    controls[id] = {id, checked: false, disabled: false, textContent: '', validity: {badInput:false},
      _value:'', get value(){return this._value;}, set value(v){this._value=String(v);},
      options: [], selectedIndex: 0, appendChild(option){this.options.push(option);},
      add(option){this.options.push(option);},
      classList:{toggle(name, yes){yes?hidden.add(name):hidden.delete(name);},
        add(name){hidden.add(name);}, remove(name){hidden.delete(name);}, contains(name){return hidden.has(name);}},
      querySelector(){return null;}, querySelectorAll(){return [];},
      checkValidity(){return !this.validity.badInput && (this.value === '' || Number(this.value)>0);}};
  }
  return controls[id];
}
const document = {getElementById:control, querySelectorAll(){return [];}, querySelector(){return null;},
 createElement(){return {value:'', textContent:''};}};
const DEFAULT_PERIODIC_BASIS='gth-szv', DEFAULT_PERIODIC_OUTPUTS=['energy'], DEFAULT_WORK_DIR='/tmp';
const DEFAULT_MOLECULAR_OUTPUTS=['energy'], UI_STRINGS={};
let pendingApproval=null, lastExecutionPayload=null, pendingStructuredRequest={}, conversationHistory=[];
const events=[];
function selectedOutputValues(){return ['energy'];}
function currentTaskFamily(){return control('task-family').value;}
function normalizeTaskFamily(value){return value;}
function compactNumber(value){return value;}
function setWorkDirLocked(value){control('work-dir').disabled=value;}
function updateEffectiveWorkDirLabel(){}
function updateActiveSpaceSummary(){}
function syncActiveSpaceMethodControls(){}
function syncOrbitalProcessingControls(){}
function syncPostCasControls(){}
function updateMolecularStructurePreview(){}
function appendAssistantMessages(before, after){return before.concat(after);}
function renderConversation(){}
function renderComputeConfirmPanel(label, request){events.push(['confirm',label,JSON.parse(request)]);}
function snapshotCurrentTaskSession(){}
function resetPeriodicStructurePreview(){}
function syncActiveSpaceSolverControls(){}
'''
STUBS = r'''
// Rendering is orthogonal to request/approval behavior; production form functions run unchanged.
syncTaskFamilyControls = () => {};
syncMethodControls = () => {};
syncPeriodicMethodControls = () => {};
syncPeriodicBandPathControls = () => {};
resetPeriodicStructurePreview = () => {};
renderDmetSpinSector = () => {};
renderConversation = () => {};
renderComputeConfirmPanel = (label, request) => {events.push(['confirm',label,JSON.parse(request)]);};
snapshotCurrentTaskSession = () => {};
orderedAuxbasisOptionsForBasis = () => {};
updateMolecularStructurePreview = () => {};
clearApprovalPanel = () => {pendingApproval=null;};
applyPendingApprovalLifecycle = async () => {events.push(['lifecycle']);};
'''


def periodic_request():
    request = json.loads((ROOT / 'examples/libdmet2_periodic_h4_fragments.json').read_text())
    request['embedding']['approved'] = True
    request['embedding']['correlated_orbital_indices'] = [0, 1, 2, 3]
    request['embedding']['fragments'] = [
        {'fragment_id': 'second', 'label': 'B', 'orbital_indices': [2, 3]},
        {'fragment_id': 'first', 'label': 'A', 'orbital_indices': [0, 1]},
    ]
    for key, kind in [('reference_artifact', 'embedding_reference'),
                      ('localized_subspace_artifact', 'localized_subspace'),
                      ('localized_hamiltonian_artifact', 'localized_hamiltonian'),
                      ('audit_artifact', 'correlated_subspace_audit')]:
        request['embedding'][key] = {'kind': kind, 'path': '/tmp/' + kind,
                                    'sha256': 'a' * 64, 'source_run_id': 'review-run'}
    request['solver']['options']['solver_max_memory_mb'] = 1700
    return request


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class LibDMET2WebFormTests(unittest.TestCase):
    def run_js(self, body, payload=None):
        source = DOM + '\nconst DMET_UI_CONTRACT=' + json.dumps(dmet_ui_contract()) + ';\n'
        source += '\n'.join((ASSETS / name).read_text() for name in [
            'assistant-core.js', 'assistant-structures.js', 'assistant-forms.js',
            'assistant-sessions.js', 'assistant-actions.js'])
        source += STUBS + '\nconst fixture=' + json.dumps(payload) + ';\n'
        source += '(async () => {\n' + body + '\n})().catch(e=>{console.error(e);process.exitCode=1;});'
        # Full page assets exceed Linux's per-argument limit; stream the same
        # CommonJS source through stdin instead of passing it to node -e.
        result = subprocess.run(['node', '--input-type=commonjs', '-'], input=source,
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout) if result.stdout.strip() else None

    def test_large_commonjs_source_and_async_assertion_failures_are_preserved(self):
        body = '/*' + 'large source ' * 13000 + '*/\n'
        body += "assert.equal(typeof require('node:assert/strict').equal, 'function');\n"
        body += "await Promise.resolve(); console.log(JSON.stringify({executed:true}));"
        self.assertGreater(len(body.encode('utf-8')), 128 * 1024)
        self.assertEqual(self.run_js(body), {'executed': True})
        with self.assertRaisesRegex(AssertionError, 'retained async assertion'):
            self.run_js("await Promise.resolve(); assert.fail('retained async assertion');")

    def test_registry_options_are_rendered_and_script_json_is_safe(self):
        html = build_index_html()
        self.assertIn('id="model-dmet-provider"', html)
        self.assertIn('<option value="libdmet2">libDMET2</option>', html)
        self.assertIn('<option value="dmet">libDMET2 periodic DMET</option>', html)
        self.assertIn('id="periodic-dmet-fragments"', html)
        self.assertIn('const DMET_UI_CONTRACT = ', html)
        from unittest.mock import patch
        contract = dmet_ui_contract()
        contract['model']['providers'][0]['label'] = '</script><script>bad()</script>'
        with patch('pyscf_agent.web.ui.dmet_ui_contract', return_value=contract):
            rendered = build_index_html()
        self.assertNotIn('</script><script>bad()', rendered)
        self.assertIn('\\u003c/script>', rendered)

    def test_avas_approval_requires_its_orbitals_inline_or_as_a_file(self):
        self.run_js(r'''
const draft=control('approval-atom');
const space={selection_method:'avas',ncas:2,nelecas:2,orbital_indices:[],avas_targets:['H 1s']};
for (const [orbitals,accepted] of [[[[1,0],[0,1]],true],[{path:'/tmp/mo.npy'},true],[null,false],[{},false]]) {
  draft.value=JSON.stringify({...space,initial_mo_coeff:orbitals});
  const parsed=parseActiveSpaceApprovalDraft();
  assert.equal(parsed!==null,accepted);
  if (accepted) { assert.equal(parsed.selection_method,'avas'); assert.deepEqual(parsed.initial_mo_coeff,orbitals); }
}
''')

    def test_model_provider_and_hidden_options_survive_and_do_not_leak(self):
        model = {'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': {'sites': []}},
                 'embedding': {'provider': 'libdmet2', 'enabled': False},
                 'runtime': {'max_cycle': 83}, 'solver': {'name': 'dmet', 'options': {
                     'impurity_solver': 'fci', 'execution_mode': 'finite_graph',
                     'reference': 'restricted', 'fragments': [
                         {'fragment_id': 'b', 'site_ids': [2, 0]}, {'fragment_id': 'a', 'site_ids': [1]}],
                     'impurity_solver_options': {'beta': 800, 'smearing': False},
                     'diis_space': 7, 'solver_tolerance': 1e-9,
                     'reference_density_source': {'path': '/tmp/seed.npz', 'sha256': 'b'*64}}}}
        self.run_js(r'''
applyTaskSpecToForm(fixture);
assert.equal(control('model-dmet-provider').value,'libdmet2');
assert.equal(control('model-dmet-fragment-mode').value,'explicit');
assert.equal(control('model-dmet-ccsd-beta').disabled,false);
control('model-dmet-max-iterations').value='81';
let result=collectModelHamiltonianFormData();
assert.deepEqual(result.model_hamiltonian,fixture.model_hamiltonian);
assert.deepEqual(result.runtime,fixture.runtime);
assert.deepEqual(result.solver.options.fragments,fixture.solver.options.fragments);
assert.deepEqual(result.solver.options.reference_density_source,fixture.solver.options.reference_density_source);
assert.deepEqual(result.solver.options.impurity_solver_options,{beta:800,smearing:false});
assert.equal(result.solver.options.max_iterations,81);
assert.equal(result.solver.options.diis_space,7);
control('model-dmet-provider').value='libdmet';
assert.equal(collectModelHamiltonianFormData().embedding.provider,'libdmet');
control('model-solver').value='fci';
assert.deepEqual(collectModelHamiltonianFormData().embedding,{enabled:false});
control('model-solver').value='dmet';
control('model-dmet-fragment-mode').value='site_count';
control('model-dmet-impurity-size').value='1';
assert.equal(Object.hasOwn(collectDmetSolverOptions(),'fragments'),false);
''', model)

    def test_beta_clear_and_block2_absent_options_are_not_reintroduced(self):
        self.run_js(r'''
for (const solver of ['fci','ccsd']) {
 applyTaskSpecToForm({task_type:'model_hamiltonian',solver:{name:'dmet',options:{
  impurity_solver:solver,impurity_solver_options:{beta:700,smearing:false}}}});
 control('model-dmet-ccsd-beta').value='';
 assert.deepEqual(collectDmetSolverOptions().impurity_solver_options,{smearing:false});
}
applyTaskSpecToForm({task_type:'model_hamiltonian',solver:{name:'dmet',options:{
 impurity_solver:'block2_dmrg',impurity_solver_options:{bond_dims:[20,40],max_sweeps:8}}}});
assert.deepEqual(collectDmetSolverOptions().impurity_solver_options,{bond_dims:[20,40],max_sweeps:8});
control('model-dmet-max-iterations').value='';
control('model-dmet-energy-tolerance').value='';
assert.equal(collectDmetSolverOptions().max_iterations,DMET_UI_CONTRACT.model.defaults.max_iterations);
assert.equal(collectDmetSolverOptions().energy_tolerance,DMET_UI_CONTRACT.model.defaults.energy_tolerance);
''')

    def run_fragment_forms(self, body, payload=None):
        planner = (ROOT / 'computational_study_agent/web_assets/planner-spec.js').read_text()
        return self.run_js(planner + r'''
function deepCopy(value) {return JSON.parse(JSON.stringify(value));}
function normalizeSystemType(value) {return value;}
control('planner-model-solver').options=[{value:'dmet'}];
control('model-dmet-fragment-mode').options=[{value:''}];
selectedOutputValues=()=>['energy'];
const selectorKeys=['fragment_definition','impurity_shape','impurity_size','impurity_site_ids','fragments'];
function selectors(options) {
 return Object.fromEntries(selectorKeys.filter(key=>Object.hasOwn(options,key)).map(key=>[key,options[key]]));
}
function restoreBoth(options) {
 const task={task_type:'model_hamiltonian',embedding:{provider:'libdmet2'},
  solver:{name:'dmet',options:{...deepCopy(DMET_UI_CONTRACT.model.defaults),
   impurity_solver_options:{beta:800,smearing:false},diis_space:7,...options}}};
 applyTaskSpecToForm(task);
 syncPlannerModelSolverControls({base_task:task});
 return task;
}
function collectBoth(expected) {
 const assistant=collectDmetSolverOptions(), planner=plannerDmetOptionsFromControls();
 assert.deepEqual(assistant,planner);
 assert.deepEqual(selectors(assistant),expected);
 assert.equal(assistant.diis_space,7);
 assert.deepEqual(assistant.impurity_solver_options,{beta:800,smearing:false});
 return assistant;
}
''' + body, payload)

    def test_fragment_forms_omit_placeholders_and_preserve_imported_selectors(self):
        self.run_fragment_forms(r'''
const explicit=[{fragment_id:'second',site_ids:[3,2]},{fragment_id:'first',site_ids:[1,0]}];
for (const selected of [
 {}, {fragment_definition:'honeycomb_hexagon'}, {fragment_definition:'primitive_cell'},
 {fragment_definition:'cell_shape',impurity_shape:[1,2]}, {impurity_shape:[1,2]},
 {fragment_definition:'site_count',impurity_size:2}, {impurity_size:2},
 {fragments:explicit}, {impurity_site_ids:[3,1]},
]) {
 for (const empty of [null,[]]) {
  const placeholders={impurity_shape:empty,impurity_size:null,fragments:empty,impurity_site_ids:empty};
  restoreBoth({...placeholders,...selected});
  collectBoth(selected);
 }
}
// A malformed meaningful selector remains invalid; it must not become Automatic.
restoreBoth({impurity_shape:'malformed'});
collectBoth({impurity_shape:'malformed'});
restoreBoth({impurity_shape:[0]});
assert.throws(()=>collectDmetSolverOptions(),/positive integers/);
assert.throws(()=>plannerDmetOptionsFromControls(),/positive integers/);
''')

    def test_fragment_mode_switches_clear_inapplicable_fields_in_both_forms(self):
        self.run_fragment_forms(r'''
const explicit=[{fragment_id:'b',site_ids:[3,2]},{fragment_id:'a',site_ids:[1,0]}];
const starts=[{}, {fragment_definition:'honeycomb_hexagon'}, {fragment_definition:'primitive_cell'},
 {impurity_shape:[2,1]}, {impurity_size:4}, {fragments:explicit}];
for (const initial of starts) {
 for (const mode of ['', 'honeycomb_hexagon','primitive_cell','cell_shape','site_count']) {
  restoreBoth(initial);
  control('model-dmet-fragment-mode').value=mode;
  control('planner-dmet-fragment-definition').value=mode;
  control('model-dmet-impurity-shape').value='1,2';
  control('planner-dmet-impurity-shape').value='1,2';
  control('model-dmet-impurity-size').value='2';
  control('planner-dmet-impurity-size').value='2';
  const expected={};
  if (mode==='cell_shape') expected.impurity_shape=[1,2];
  if (mode==='site_count') expected.impurity_size=2;
  const loaded=modelDmetFragmentMode(initial);
  if (mode && (mode!==loaded || initial.fragment_definition)) expected.fragment_definition=mode;
  collectBoth(expected);
 }
}
// Explicit is a UI-only choice; switching away and back retains its ordered partition.
restoreBoth({fragments:explicit});
for (const mode of ['primitive_cell','explicit']) {
 control('model-dmet-fragment-mode').value=mode;
 control('planner-dmet-fragment-definition').value=mode;
 collectBoth(mode==='explicit'?{fragments:explicit}:{fragment_definition:mode});
}
''')

    def test_fragment_forms_produce_equal_normalized_tasks(self):
        from pyscf_agent.application import CalculationApplicationService
        from pyscf_agent.serialization import json_fingerprint
        from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec, _ring_spec
        rows = self.run_fragment_forms(r'''
const cases=[{}, {fragment_definition:'honeycomb_hexagon'}, {fragment_definition:'primitive_cell'},
 {fragment_definition:'cell_shape',impurity_shape:[1,1]}, {impurity_shape:[1,1]},
 {fragment_definition:'site_count',impurity_size:2}, {impurity_size:2},
 {fragments:Array.from({length:9},(_,i)=>({fragment_id:'f'+i,site_ids:[2*i+1,2*i]}))}];
const rows=[];
for (const options of cases) {
 const task=restoreBoth({...options,execution_mode:'finite_graph'});
 task.model_hamiltonian={spec:deepCopy(options.impurity_size?fixture.ring:fixture.honeycomb)};
 task.model_hamiltonian_input_file='';
 task.outputs=['energy'];
 applyTaskSpecToForm(task);
 const assistant=collectModelHamiltonianFormData();
 const base=applyPlannerModelSolverToSpec({system_type:'model_hamiltonian',base_task:deepCopy(task)}).base_task;
 rows.push([assistant,base]);
}
console.log(JSON.stringify(rows));
''', {'honeycomb': _periodic_honeycomb_spec(3, 3), 'ring': _ring_spec(6)})
        service = CalculationApplicationService()
        for index, (assistant, planner) in enumerate(rows):
            with self.subTest(case=index):
                normalized = [service.validate_task_spec(request) for request in (assistant, planner)]
                for result in normalized:
                    self.assertTrue(result['valid'], result['errors'])
                self.assertEqual(normalized[0]['task_spec'], normalized[1]['task_spec'])
                self.assertEqual(json_fingerprint(normalized[0]['task_spec']),
                                 json_fingerprint(normalized[1]['task_spec']))

    def test_periodic_roundtrip_preserves_provenance_and_invalidates_changed_reference(self):
        from pyscf_agent.application import CalculationApplicationService
        original = periodic_request()
        result = self.run_js(r'''
applyTaskSpecToForm(fixture);
assert.equal(control('periodic-correlation-treatment').value,'dmet');
let result=collectPeriodicFormData();
console.log(JSON.stringify(result));
assert.deepEqual(result.embedding,fixture.embedding);
assert.equal(result.solver.options.solver_max_memory_mb,1700);
assert.deepEqual(result.runtime,fixture.runtime);
control('periodic-dmet-max-iterations').value='80';
assert.equal(collectPeriodicFormData().embedding.approved,true);
for (const change of ['partition','geometry','basis']) {
 applyTaskSpecToForm(fixture);
 if(change==='partition') control('periodic-dmet-fragments').value=JSON.stringify([...fixture.embedding.fragments].reverse());
 if(change==='geometry') control('periodic-structure-text').value+='\nchanged';
 if(change==='basis') control('periodic-dmet-minimal-basis').value='other';
 refreshPeriodicSubspaceApproval();
 const invalid=collectPeriodicFormData();
 assert.equal(invalid.embedding.approved,false);
 assert.equal(Object.hasOwn(invalid.embedding,'audit_artifact'),false);
 assert.match(control('periodic-dmet-review-status').textContent,/review required/);
}
applyTaskSpecToForm(fixture);
control('periodic-dmet-fragments').value='{broken';
assert.match(validatePeriodicFormControls(),/valid JSON/);
refreshPeriodicSubspaceApproval();
assert.equal(periodicFormSeed.embedding.approved,false);
applyTaskSpecToForm(fixture);
control('periodic-correlation-treatment').value='none';
assert.equal(Object.hasOwn(collectPeriodicFormData(),'embedding'),false);
assert.equal(Object.hasOwn(collectPeriodicFormData(),'solver'),false);
''', original)
        service = CalculationApplicationService()
        before = service.validate_task_spec(original)
        after = service.validate_task_spec(result)
        self.assertTrue(before['valid'], before['errors'])
        self.assertTrue(after['valid'], after['errors'])
        for key in ('system', 'method', 'periodic', 'embedding', 'solver', 'runtime'):
            self.assertEqual(after['task_spec'][key], before['task_spec'][key], key)

    def test_session_roundtrip_and_blank_session_clear_hidden_contracts(self):
        self.run_js(r'''
applyTaskSpecToForm(fixture);
const saved=collectFormSnapshot();
applyFormSnapshot(blankFormSnapshot('molecular',''));
assert.deepEqual(periodicFormSeed,{});
assert.deepEqual(modelDmetSavedOptions,{});
assert.equal(control('model-dmet-provider').value,'libdmet');
applyFormSnapshot(saved);
assert.deepEqual(collectPeriodicFormData().embedding,fixture.embedding);
assert.equal(collectPeriodicFormData().solver.options.solver_max_memory_mb,1700);
''', periodic_request())

    def test_approval_retains_order_and_artifacts_and_waits_for_lifecycle(self):
        self.run_js(r'''
const patch={embedding:copyFormContract(fixture.embedding),solver:copyFormContract(fixture.solver)};
patch.embedding.approved=false;
pendingApproval={type:'correlated_subspace',task_spec_patch:copyFormContract(patch)};
control('approval-atom').value=JSON.stringify(patch);
assert.equal(parseCorrelatedSubspaceApprovalDraft().embedding.approved,true);
const altered=copyFormContract(patch);
altered.embedding.fragments.reverse();
control('approval-atom').value=JSON.stringify(altered);
assert.equal(parseCorrelatedSubspaceApprovalDraft(),null);
altered.embedding=copyFormContract(patch.embedding);
altered.embedding.audit_artifact.sha256='wrong';
control('approval-atom').value=JSON.stringify(altered);
assert.equal(parseCorrelatedSubspaceApprovalDraft(),null);
control('approval-atom').value=JSON.stringify(patch);
lastExecutionPayload={task_spec:copyFormContract(fixture)};
lastExecutionPayload.task_spec.embedding.approved=false;
applyPendingApprovalLifecycle=async()=>{throw new Error('approval rejected');};
await assert.rejects(approvePendingCorrelatedSubspace(),/approval rejected/);
assert.equal(events.length,0);
applyPendingApprovalLifecycle=async()=>{events.push(['lifecycle']);};
await approvePendingCorrelatedSubspace();
assert.equal(events[0][0],'lifecycle');
assert.equal(events[1][0],'confirm');
assert.match(events[1][1],/libDMET2/);
assert.deepEqual(events[1][2].embedding,fixture.embedding);
assert.deepEqual(collectPeriodicFormData().embedding,fixture.embedding);
''', periodic_request())

    def test_fcdmft_approval_remains_supported_and_cross_provider_patch_is_rejected(self):
        self.run_js(r'''
const patch={embedding:{provider:'fcdmft',localization_method:'iao',correlated_orbital_indices:[0,1]},
 solver:{name:'hf_dmft',options:{impurity_solver:'cc',nbath:4}}};
pendingApproval={type:'correlated_subspace',task_spec_patch:copyFormContract(patch)};
control('approval-atom').value=JSON.stringify(patch);
const approved=parseCorrelatedSubspaceApprovalDraft();
assert.equal(approved.embedding.provider,'fcdmft');
assert.equal(approved.solver.name,'hf_dmft');
assert.equal(approved.embedding.approved,true);
pendingApproval.task_spec_patch.embedding.provider='libdmet2';
assert.equal(parseCorrelatedSubspaceApprovalDraft(),null);
''')

    def test_inline_model_uses_same_preview_validation_without_computation(self):
        self.run_js(r'''
applyTaskSpecToForm({task_type:'model_hamiltonian',model_hamiltonian:{spec:{sites:[]}},
 embedding:{provider:'libdmet2'},solver:{name:'dmet',options:{impurity_solver:'fci'}}});
let submitted;
globalThis.AgentUI={appUrl:path=>path};
fetch=async(url, options)=>{
 assert.equal(url,'/api/model-hamiltonian-preview');
 submitted=JSON.parse(options.body);
 return {ok:true,json:async()=>({preview:{dmet_validation:{valid:true,errors:[]}}})};
};
resetModelHamiltonianStructurePreview=()=>{};
renderModelHamiltonianStructurePreview=()=>{};
lastModelHamiltonianPreview=null;
const result=await previewModelHamiltonianStructure();
assert.equal(result.dmet_validation.valid,true);
assert.deepEqual(submitted.model_hamiltonian,{spec:{sites:[]}});
assert.equal(submitted.embedding.provider,'libdmet2');
assert.equal(submitted.solver.name,'dmet');
''')
