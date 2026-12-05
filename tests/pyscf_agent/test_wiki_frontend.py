"""Exercise Wiki staging against real frontend JavaScript, without an LLM or run."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import unittest

from computational_study_agent.web_ui import build_study_index_html as planner_html
from pyscf_agent.web.ui import build_index_html


ROOT = Path(__file__).resolve().parents[2]
HARNESS = r'''
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const root = process.argv[2];
const deferred = () => {let resolve; const promise = new Promise(r => {resolve = r;}); return {promise, resolve};};
function makePage(kind) {
  const nodes = {};
  const storage = new Map();
  function node(id) {
    const classes = new Set();
    return {id, value:'', disabled:false, hidden:false, children:[], options:[],
      _text:'', get textContent(){return this._text;}, set textContent(text){this._text=text;this.children=[];},
      classList:{toggle(k,v){v?classes.add(k):classes.delete(k);},add(k){classes.add(k);},remove(k){classes.delete(k);},contains(k){return classes.has(k);}},
      appendChild(child){this.children.push(child);},addEventListener(){},replaceChildren(...children){this.children=children;},
      querySelectorAll(){return [];},querySelector(){return null;}};
  }
  const context = {console, URL, JSON, Date, setTimeout,
    document:{getElementById:id=>nodes[id] ||= node(id),createElement:tag=>node(tag),querySelectorAll:()=>[]},
    window:{localStorage:{getItem:()=>null,setItem(){},removeItem(){}},
      sessionStorage:{getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key)},
      performance:{getEntriesByType:()=>[{type:'reload'}]}},
    currentLanguage:'en', currentPrepareCacheScope:'llm:configured',
    lastExecutionPayload:{run_id:'run-a',execution_status:'succeeded'}, lastExecutedRequestText:'request-a',
    activeTaskSessionId:'session-a',taskSessions:[{id:'session-a',status:'completed'}],isRestoringTaskSession:false,
    conversationHistory:[], pendingStructuredRequest:{},pendingApproval:null,pendingExecutionRequest:'',
    lastPrepareFingerprint:'',lastPreparedPayload:null,lastPreparationMeta:null,currentRunId:'run-a',
    activeRunHandle:null,activeRunTarget:'',activeRunPreparedRequestText:'',activeRunLastState:'',
    currentTaskLifecycle:null,lastModelHamiltonianPreview:null,lastPeriodicStructurePreview:null,
    t:key=>({wikiExtract:'Extract and Stage Wiki Candidates',wikiExtractLoading:'Extracting Wiki candidates...',
      wikiExtractDone:'{count} candidates staged',wikiExtractReused:'{count} previously staged',
      wikiExtractEmpty:'No Wiki candidates',wikiExtractFailed:'Extraction failed',wikiReviewCandidate:'Review candidate'}[key] || key),
    appendAssistantMessages:(a,b)=>a.concat(b),
    LLM_CONFIGURED:true,currentSavedStudy:{studyId:'study-a',workDir:'/tmp/studies',executionTarget:'local'},
    currentReport:{comparison_table:[{case_id:'a',energy:-1,status:'succeeded'}],
      cases:[{case_id:'a',attempt_count:1,task_report:{run_id:'run-a',structured_results:{energy:-1}}}]},
    currentPlan:null,currentAdaptivePreview:null,currentExecution:null,currentAnalysisRows:[],
    currentPlotSpecs:[],currentPostprocessArtifacts:[],artifactPreviewUrls:[],plannerMessages:[],
    currentDatasetSeedGeometries:[],currentDatasetSeedFileName:'',DEFAULT_WORK_DIR:'/tmp',DEFAULT_STUDY_SPEC:{},
    deepCopy:value=>value == null ? value : JSON.parse(JSON.stringify(value)),
    errorDetailMessage:(_payload,message)=>message,
    selectedResourceProfile:()=> 'default',savedStudyRequest:()=>({study_id:'study-a',work_dir:'/tmp/studies'}),
    adaptiveWorkflow:()=>null,reviewGateForStudyReport:()=>null,
    AgentUI:{escapeHtml:value=>String(value)},
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(root+'/pyscf_agent/web_assets/shared.js','utf8'),context);
  const names = kind === 'assistant'
    ? ['pyscf_agent/web_assets/assistant-sessions.js','pyscf_agent/web_assets/assistant-results.js','pyscf_agent/web_assets/assistant-actions.js']
    : ['computational_study_agent/web_assets/planner-core.js','computational_study_agent/web_assets/planner-rendering.js'];
  names.forEach(name=>vm.runInContext(fs.readFileSync(root+'/'+name,'utf8'),context,{filename:name}));
  const noop = () => {};
  for (const name of ['renderConversation','renderTaskSessionSelector','renderModelHamiltonianStructurePreview',
    'renderPeriodicStructurePreview','clearApprovalPanel','clearComputeConfirmPanel','resetPrepareCache',
    'updateRequestPlaceholder','updateStatusButtonState','renderStats','renderStatus',
    'updateTaskSetupPanel','renderRetryPreview','renderPlanSummary','renderAdaptiveState','renderReviewGate',
    'resetPostprocessing','syncStudyModeControls','syncAdaptiveActiveSpaceControls','syncDatasetTemplateControls',
    'updatePlannerComposerForSystem','updateEffectiveWorkDir','resetModelPreview','syncSavedStudyControls',
    'previewModelHamiltonianStructure']) context[name]=noop;
  context.collectFormSnapshot=()=>({taskFamily:'model_hamiltonian'});
  context.applyFormSnapshot=noop;
  context.blankFormSnapshot=taskFamily=>({taskFamily});
  context.renderSummary=()=>context.renderWikiExtractionControls();
  context.parseStudySpec=()=>({system_type:'model_hamiltonian'});
  context.effectiveWorkDir=()=>'/tmp';
  context.currentStudyLifecycle=()=>null;
  context.normalizedInitialScanStrategy=value=>value||'auto';
  context.normalizeSystemType=value=>value||'model_hamiltonian';
  context.renderReport=()=>context.renderStudyAnalysisSnapshot();
  return {context,nodes,storage,eval:source=>vm.runInContext(source,context)};
}
'''


@unittest.skipUnless(shutil.which('node'), 'Node is required for frontend behavior tests')
class WikiFrontendTests(unittest.TestCase):
    def run_js(self, body):
        source = HARNESS + '\n(async()=>{\n' + body + '\n})().catch(e=>{console.error(e);process.exitCode=1;});'
        result = subprocess.run(
            ['node', '--input-type=commonjs', '-', str(ROOT)], input=source,
            text=True, capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_navigation_and_translated_controls_are_present(self):
        html = build_index_html()
        self.assertLess(html.index('id="study-agent-link"'), html.index('id="wiki-link"'))
        self.assertIn('href="/wiki/"', html)
        self.assertIn('id="wiki-extraction-controls" class="hidden"', html)
        self.assertIn('提取并暂存 Wiki 候选', html)
        self.assertIn('Extract and Stage Wiki Candidates', html)
        self.assertIn('.hero-actions { display: flex; flex-direction: row;', (ROOT / 'pyscf_agent/web_assets/assistant.css').read_text())
        rendered_planner = planner_html()
        self.assertIn('href="/wiki/"', rendered_planner)
        self.assertIn('id="extract-study-wiki-candidates"', rendered_planner)

    def test_assistant_analysis_id_pending_reused_empty_and_error(self):
        self.run_js(r'''
const p=makePage('assistant'), c=p.context, calls=[];
c.fetch=async(url,options)=>{calls.push([url,JSON.parse(options.body)]);return {ok:true,json:async()=>({analysis_id:'analysis-a',result_analysis:'Saved analysis'})};};
await c.analyzeCurrentResult();
assert.equal(c.lastExecutionPayload.analysis_id,'analysis-a');
assert.equal(p.nodes['wiki-extraction-controls'].classList.contains('hidden'),false);
const pending=deferred();
c.fetch=(url,options)=>{calls.push([url,JSON.parse(options.body)]);return pending.promise;};
const extracting=c.extractWikiCandidates();
assert.equal(p.nodes['extract-wiki-candidates'].disabled,true);
await c.extractWikiCandidates();
assert.equal(calls.filter(([url])=>url==='/api/wiki/extract').length,1);
assert.deepEqual(calls.at(-1),['/api/wiki/extract',{analysis_id:'analysis-a'}]);
pending.resolve({ok:true,json:async()=>({candidates:[{candidate_id:'candidate / one',title:'<b>Untrusted title</b>'}]})});
await extracting;
const link=p.nodes['wiki-extraction-links'].children[0];
assert.equal(link.href,'/wiki/?candidate=candidate%20%2F%20one');
assert.equal(link.textContent,'Review candidate: <b>Untrusted title</b>');
assert.equal(p.nodes['extract-wiki-candidates'].disabled,false);
c.fetch=async()=>({ok:true,json:async()=>({candidates:[{candidate_id:'same'}],reused:true})});
await c.extractWikiCandidates();assert.match(p.nodes['wiki-extraction-status'].textContent,/previously staged/);
c.fetch=async()=>({ok:true,json:async()=>({candidates:[]})});
await c.extractWikiCandidates();assert.match(p.nodes['wiki-extraction-status'].textContent,/No Wiki/);
c.fetch=async()=>({ok:false,json:async()=>({error:'service unavailable'})});
await c.extractWikiCandidates();assert.match(p.nodes['wiki-extraction-status'].textContent,/service unavailable/);
assert.equal(p.nodes['extract-wiki-candidates'].disabled,false);
''')

    def test_assistant_stale_analysis_and_extraction_do_not_modify_new_results(self):
        self.run_js(r'''
for(const change of ['session','result','rerun']){
 const p=makePage('assistant'),c=p.context,pending=deferred();
 c.fetch=()=>pending.promise;
 const analyzing=c.analyzeCurrentResult();
 if(change==='session') c.activeTaskSessionId='other';
 if(change==='result') c.lastExecutionPayload={run_id:'new'};
 if(change==='rerun') c.invalidateResultAnalysis();
 pending.resolve({ok:true,json:async()=>({analysis_id:'stale',result_analysis:'old'})});
 await analyzing;assert.notEqual(c.lastExecutionPayload.analysis_id,'stale');
 c.lastExecutionPayload={run_id:'new',analysis_id:'fresh'};
 const staged=deferred();c.fetch=()=>staged.promise;
 const extracting=c.extractWikiCandidates();
 c.lastExecutionPayload={run_id:'newer',analysis_id:'newer'};
 c.renderWikiExtractionControls();
 staged.resolve({ok:true,json:async()=>({candidates:[{candidate_id:'wrong-task'}]})});
 await extracting;assert.equal(p.nodes['wiki-extraction-links'].children.length,0);
 assert.equal(p.nodes['wiki-extraction-status'].textContent,'');
}
''')

    def test_assistant_snapshot_restore_retains_id_but_not_pending_request(self):
        self.run_js(r'''
const p=makePage('assistant'),c=p.context;
c.lastExecutionPayload.analysis_id='saved';c.lastExecutionPayload.result_analysis='saved text';
c.snapshotCurrentTaskSession();
const saved=JSON.parse(JSON.stringify(c.taskSessions[0]));
c.lastExecutionPayload=null;
c.restoreTaskSession(saved);
assert.equal(c.lastExecutionPayload.analysis_id,'saved');
assert.equal(p.nodes['wiki-extraction-controls'].classList.contains('hidden'),false);
assert.equal(p.nodes['extract-wiki-candidates'].disabled,false);
c.invalidateResultAnalysis();
assert.equal(c.lastExecutionPayload.analysis_id,undefined);
assert.equal(p.nodes['wiki-extraction-controls'].classList.contains('hidden'),true);
''')

    def test_planner_analysis_snapshot_extract_and_restore(self):
        self.run_js(r'''
const p=makePage('planner'),c=p.context,calls=[];
c.postJson=async(url,payload)=>{calls.push([url,payload]);return {analysis_id:'study-analysis',result_analysis:'Study insight'};};
c.refreshSavedStudy=async()=>{c.currentReport=JSON.parse(JSON.stringify(c.currentReport));c.currentReport.pending_review={status:'review_required'};};
await c.analyzeStudyResults();
assert.equal(p.eval('currentAnalysisSnapshot.analysis_id'),'study-analysis');
assert.equal(p.nodes['extract-study-wiki-candidates'].hidden,false);
assert.equal(c.taskSessions[0].currentAnalysisSnapshot.analysis_id,'study-analysis');
const pending=deferred();c.postJson=(url,payload)=>{calls.push([url,payload]);return pending.promise;};
const extracting=c.extractStudyWikiCandidates();await c.extractStudyWikiCandidates();
assert.equal(calls.filter(([url])=>url==='/api/wiki/extract').length,1);
assert.equal(JSON.stringify(calls.at(-1)),JSON.stringify(['/api/wiki/extract',{analysis_id:'study-analysis'}]));
pending.resolve({candidates:[{candidate_id:'a/b',title:'Candidate'}],reused:true});await extracting;
assert.match(p.nodes['study-wiki-extraction-status'].textContent,/previously staged/);
assert.equal(p.nodes['study-wiki-extraction-links'].children[0].children[0].href,'/wiki/?candidate=a%2Fb');
const saved=JSON.parse(JSON.stringify(c.taskSessions[0]));
c.restoreTaskSession(saved);
assert.equal(p.eval('currentAnalysisSnapshot.analysis_id'),'study-analysis');
assert.equal(p.nodes['study-result-analysis'].textContent,'Study insight');
c.currentReport.pending_review={status:'approved'};c.renderStudyAnalysisSnapshot();
assert.equal(p.nodes['extract-study-wiki-candidates'].hidden,false);
c.currentReport.cases[0].task_report.run_id='new-run';c.renderStudyAnalysisSnapshot();
assert.equal(p.eval('currentAnalysisSnapshot'),null);
assert.equal(p.nodes['extract-study-wiki-candidates'].hidden,true);
''')

    def test_assistant_reload_restores_only_analyzed_result_and_storage_is_optional(self):
        self.run_js(r'''
const p=makePage('assistant'),c=p.context;
c.lastExecutionPayload.analysis_id='saved-analysis';c.lastExecutionPayload.result_analysis='Saved insight';
c.pendingApproval={type:'active_space'};c.pendingExecutionRequest='do not restore';c.activeRunHandle={run_id:'running'};
c.snapshotCurrentTaskSession();
const cached=JSON.parse([...p.storage.values()][0]);
assert.equal(cached.report.analysis_id,'saved-analysis');
assert.deepEqual(Object.keys(cached).sort(),['report','request','taskFamily','version']);
c.lastExecutionPayload=null;
assert.equal(c.restoreAnalyzedResultOnReload(),true);
assert.equal(c.lastExecutionPayload.analysis_id,'saved-analysis');
assert.equal(c.lastExecutedRequestText,'request-a');
assert.equal(c.pendingApproval,null);assert.equal(c.pendingExecutionRequest,'');assert.equal(c.activeRunHandle,null);
assert.equal(p.nodes['extract-wiki-candidates'].disabled,false);
c.invalidateResultAnalysis();assert.equal(p.storage.size,0);
c.lastExecutionPayload.analysis_id='saved-again';c.snapshotCurrentTaskSession();
c.createTaskSession('molecular',{inheritWorkDir:false,silent:true});
assert.equal(p.storage.size,0);assert.equal(c.lastExecutionPayload,null);
c.lastExecutionPayload={analysis_id:'previous',run_id:'old'};c.lastExecutedRequestText='old-request';c.snapshotCurrentTaskSession();
c.window.performance.getEntriesByType=()=>[{type:'navigate'}];
assert.equal(c.restoreAnalyzedResultOnReload(),false);assert.equal(p.storage.size,0);
c.window.sessionStorage.setItem=()=>{throw Error('quota exceeded');};
assert.doesNotThrow(()=>c.snapshotCurrentTaskSession());assert.equal(p.storage.size,0);
c.window.sessionStorage.getItem=()=>{throw Error('storage disabled');};
assert.equal(c.restoreAnalyzedResultOnReload(),false);
''')

    def test_planner_discards_stale_analysis_before_and_after_refresh(self):
        self.run_js(r'''
for(const change of ['study','rerun','results','refresh']){
 const p=makePage('planner'),c=p.context,pending=deferred();
 c.postJson=()=>pending.promise;
 c.refreshSavedStudy=async()=>{if(change==='refresh')c.currentReport.cases[0].task_report.run_id='changed';};
 const analyzing=c.analyzeStudyResults();
 if(change==='study')c.currentSavedStudy={studyId:'other'};
 if(change==='rerun')c.invalidateStudyAnalysis();
 if(change==='results')c.currentReport.comparison_table[0].energy=-2;
 pending.resolve({analysis_id:'stale',result_analysis:'Wrong result'});await analyzing;
 assert.equal(p.eval('currentAnalysisSnapshot'),null);
}
''')

    def test_planner_extraction_empty_error_and_rerun_invalidation(self):
        self.run_js(r'''
const p=makePage('planner'),c=p.context;
p.eval("currentAnalysisSnapshot={analysis_id:'a',study:stableAnalysisJson(currentSavedStudy),revision:studyAnalysisRevision(),text:'Insight'}");
c.postJson=async()=>({candidates:[]});await c.extractStudyWikiCandidates();
assert.match(p.nodes['study-wiki-extraction-status'].textContent,/No Wiki candidates/);
c.postJson=async()=>{throw Error('offline');};await c.extractStudyWikiCandidates();
assert.match(p.nodes['study-wiki-extraction-status'].textContent,/offline/);
assert.equal(p.nodes['extract-study-wiki-candidates'].disabled,false);
const pending=deferred();c.postJson=()=>pending.promise;const extracting=c.extractStudyWikiCandidates();
c.invalidateStudyAnalysis();
pending.resolve({candidates:[{candidate_id:'stale'}]});await extracting;
assert.equal(p.nodes['extract-study-wiki-candidates'].hidden,true);
assert.equal(p.nodes['study-wiki-extraction-links'].children.length,0);
assert.equal(p.nodes['study-wiki-extraction-status'].textContent,'');
''')


if __name__ == '__main__':
    unittest.main()
