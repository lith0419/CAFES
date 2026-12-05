"""Planner forms retain the provider and scientific choices across saved Studies."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.web_ui import DMET_UI_CONTRACT, build_study_index_html
from pyscf_agent.registry import default_registry
from tests.computational_study_agent.support import hubbard_dimer_spec, providers_installed
from tests.pyscf_agent.test_dmet_beta_web_ui import DOM


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / 'computational_study_agent/web_assets/planner-spec.js').read_text()


@unittest.skipUnless(shutil.which('node'), 'Node is required for UI behavior tests')
class Libdmet2PlannerUiTests(unittest.TestCase):
    def run_ui(self, script):
        result = subprocess.run(['node', '--input-type=commonjs', '-'], input=DOM + SOURCE + '\n' + script,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout) if result.stdout.strip() else None

    def test_rendered_contract_and_cold_start_follow_registry(self):
        html = build_study_index_html(work_dir='/private/tmp/planner-ui')
        contract = json.loads(re.search(r'const DMET_UI_CONTRACT = (.*);', html).group(1))
        capability = default_registry().capability('dmet', namespace='model_hamiltonian.solver')
        self.assertEqual(contract, DMET_UI_CONTRACT)
        self.assertEqual([item['id'] for item in contract['model']['providers']],
                         capability.metadata['supported_providers'])
        self.assertEqual(contract['model']['defaults'], {
            key: value['default'] for key, value in capability.metadata['solver_options'].items()
            if 'default' in value
        })
        self.assertIn('id="planner-dmet-provider"', html)
        self.assertNotIn('__DMET_', html)
        self.run_ui("""
syncPlannerModelSolverControls({base_task:{solver:'fci'}});
control('planner-model-solver').value='dmet';
const spec=applyPlannerModelSolverToSpec({system_type:'model_hamiltonian',base_task:{solver:'fci'}});
const expectedDefaults=deepCopy(DMET_UI_CONTRACT.model.defaults);
for (const key of ['impurity_shape','impurity_size','impurity_site_ids','fragments']) delete expectedDefaults[key];
assert.deepEqual(spec.base_task.solver.options,expectedDefaults);
assert.equal(spec.base_task.embedding.provider,DMET_UI_CONTRACT.model.default_provider);
assert.equal(control('planner-dmet-ccsd-beta').value,'');
assert(!Object.hasOwn(spec.base_task.solver.options.impurity_solver_options,'beta'));
assert.equal(spec.base_task.solver.options.interacting_bath,true);
assert.equal(spec.base_task.solver.options.max_iterations,50);
assert.equal(spec.base_task.solver.options.correlation_potential_mixing,1);
""")

    def test_round_trip_preserves_provider_embedding_and_explicit_science(self):
        self.run_ui("""
const spec={system_type:'model_hamiltonian',base_task:{embedding:{provider:'libdmet2',enabled:false,
  localization_method:'identity_sites'},solver:{name:'dmet',options:{
  impurity_solver:'fci',execution_mode:'finite_graph',fragments:[{fragment_id:'left',site_ids:[3,1]},{fragment_id:'right',site_ids:[0,2]}],
  interacting_bath:false,bath_spin_dimension_policy:'max',max_iterations:123,
  correlation_potential_mixing:.3,reference_density_bias:0,diis_enabled:false,
  impurity_solver_options:{beta:800,smearing:false,max_memory:777},
  reference_density_source:{path:'/saved/density.npz',sha256:'abc'},solver_tolerance:1e-9}}},
  case_design:{mode:'cases',cases:[{request_updates:{embedding:{provider:'libdmet'}}}]}};
const original=deepCopy(spec);
syncPlannerModelSolverControls(spec);
assert.equal(control('planner-dmet-provider').value,'libdmet2');
const roundTrip=applyPlannerModelSolverToSpec(deepCopy(spec));
assert.deepEqual(roundTrip.base_task.embedding,spec.base_task.embedding);
for (const [key,value] of Object.entries(spec.base_task.solver.options)) {
  assert.deepEqual(roundTrip.base_task.solver.options[key],value,key);
}
assert.deepEqual(roundTrip.case_design,spec.case_design);
assert.deepEqual(spec,original);
control('planner-dmet-provider').value='libdmet';
control('planner-dmet-max-iterations').value='77';
const edited=applyPlannerModelSolverToSpec(deepCopy(spec));
assert.equal(edited.base_task.embedding.provider,'libdmet');
assert.equal(edited.base_task.embedding.enabled,false);
assert.equal(edited.base_task.solver.options.max_iterations,77);
assert.deepEqual(edited.base_task.solver.options.fragments,spec.base_task.solver.options.fragments);
// An invalid imported physical combination is retained for validation.
spec.base_task.solver.options.interacting_bath=true;
syncPlannerModelSolverControls(spec);
assert.equal(plannerDmetOptionsFromControls().bath_spin_dimension_policy,'max');
control('planner-model-solver').value='fci';
const noDmet=applyPlannerModelSolverToSpec(deepCopy(spec));
assert.equal(noDmet.base_task.solver,'fci');
assert.deepEqual(noDmet.base_task.embedding,{enabled:false,localization_method:'identity_sites'});
assert.equal(applyPlannerModelSolverToSpec({system_type:'model_hamiltonian',
  base_task:{embedding:{provider:'libdmet2'}}}).base_task.embedding,undefined);
""")

    def test_beta_opt_in_and_custom_block2_options_survive(self):
        self.run_ui("""
syncPlannerModelSolverControls({base_task:{solver:'dmet'}});
assert.deepEqual(plannerDmetOptionsFromControls().impurity_solver_options,{});
control('planner-dmet-ccsd-beta').value='1000';
assert.deepEqual(plannerDmetOptionsFromControls().impurity_solver_options,{beta:1000});
control('planner-dmet-ccsd-beta').value='';
assert.deepEqual(plannerDmetOptionsFromControls().impurity_solver_options,{});
const custom={bond_dims:[100,200],sweep_tols:[1e-6,1e-8],n_sweeps:8,
  num_threads:3,max_memory_gb:6,manual_orbital_order:[2,0,1]};
syncPlannerModelSolverControls({base_task:{embedding:{provider:'libdmet2'},
  solver:{name:'dmet',options:{impurity_solver:'block2_dmrg',impurity_solver_options:custom}}}});
assert.deepEqual(plannerDmetOptionsFromControls().impurity_solver_options,custom);
assert.equal(control('planner-dmet-ccsd-beta').disabled,true);
control('planner-dmet-block2-ordering').value='canonical';
assert.deepEqual(plannerDmetOptionsFromControls().impurity_solver_options,{...custom,orbital_ordering:'canonical'});
""")

    def test_automatic_and_explicit_fragment_selectors_do_not_drift(self):
        self.run_ui("""
syncPlannerModelSolverControls({base_task:{solver:{name:'dmet',options:{impurity_shape:[1,2]}}}});
assert.deepEqual(plannerDmetOptionsFromControls().impurity_shape,[1,2]);
control('planner-dmet-max-iterations').value='12';
assert.deepEqual(plannerDmetOptionsFromControls().impurity_shape,[1,2]);
control('planner-dmet-fragment-definition').value='site_count';
control('planner-dmet-impurity-size').value='2';
const changed=plannerDmetOptionsFromControls();
assert.equal(changed.fragment_definition,'site_count');
assert.equal(changed.impurity_size,2);
assert(!Object.hasOwn(changed,'impurity_shape'));
// Unknown imported provider must not silently fall back to legacy libdmet.
syncPlannerModelSolverControls({base_task:{embedding:{provider:'unknown-provider'},solver:'dmet'}});
assert.equal(applyPlannerModelSolverToSpec({system_type:'model_hamiltonian'}).base_task.embedding.provider,'unknown-provider');
""")

    def test_solver_change_handler_does_not_transfer_beta_or_block2_options(self):
        rendering = (ROOT / 'computational_study_agent/web_assets/planner-rendering.js').read_text()
        self.run_ui(rendering + """
function prettyJson(value) {return JSON.stringify(value);}
function currentStudySpecSafe() {return parseStudySpec();}
function currentStudyMode() {return 'static';}
function isHamiltonianDatasetPlanner() {return false;}
function syncAdaptiveActiveSpaceControls() {}
function installFullStudyPlan() {}
function renderReviewGate() {}
function renderPlanSummary() {}
function renderAdaptiveState() {}
function setStatus() {}
function updateActiveTaskSessionStatus() {}
function snapshotCurrentTaskSession() {}
syncLatticeSizeScanControls=()=>{};
syncGridRefinementControls=()=>{};
let currentReport=null, currentAdaptivePreview=null, currentAnalysisRows=[];
const spec={system_type:'model_hamiltonian',base_task:{embedding:{provider:'libdmet2'},
  solver:{name:'dmet',options:{impurity_solver:'fci',impurity_solver_options:{beta:800,smearing:false}}}}};
control('study-spec').value=JSON.stringify(spec);
syncPlannerModelSolverControls(spec);
control('planner-dmet-impurity-solver').value='block2_dmrg';
handlePlannerModelSolverControlsChange();
assert.deepEqual(parseStudySpec().base_task.solver.options.impurity_solver_options,{});
assert.equal(control('planner-dmet-ccsd-beta').value,'');
control('planner-dmet-block2-preset').value='high_accuracy';
control('planner-dmet-block2-ordering').value='fiedler';
handlePlannerModelSolverControlsChange();
assert.deepEqual(parseStudySpec().base_task.solver.options.impurity_solver_options,
  {preset:'high_accuracy',orbital_ordering:'fiedler'});
control('planner-dmet-impurity-solver').value='fci';
handlePlannerModelSolverControlsChange();
assert.deepEqual(parseStudySpec().base_task.solver.options.impurity_solver_options,{});
assert.equal(parseStudySpec().base_task.embedding.provider,'libdmet2');
assert.equal(control('planner-dmet-block2-preset').value,'');
assert.equal(control('planner-dmet-block2-ordering').value,'');
""")

    @providers_installed()
    def test_form_payload_reaches_saved_study_cases_and_explicit_overrides(self):
        source = {'name': 'planner-provider', 'system_type': 'model_hamiltonian',
                  'base_model_spec': hubbard_dimer_spec(),
                  'base_task': {'embedding': {'provider': 'libdmet2'}, 'solver': 'dmet'},
                  'observables': ['energy'], 'case_design': {'mode': 'cases',
                      'template': {'operations': [{'op': 'set_global_parameter', 'parameter': 'U', 'value': 2}]},
                      'cases': [
                      {'label': 'new', 'request_updates': {'embedding': {'enabled': False}}},
                      {'label': 'legacy', 'request_updates': {'embedding': {'provider': 'libdmet'}}},
                  ]}}
        payload = self.run_ui('const spec=' + json.dumps(source) + ';\n' + """
syncPlannerModelSolverControls(spec);
control('planner-dmet-ccsd-beta').value='800';
console.log(JSON.stringify(applyPlannerModelSolverToSpec(spec)));
""")
        with tempfile.TemporaryDirectory() as directory:
            service = StudyApplicationService()
            prepared = service.prepare_study(payload, work_dir=directory)
            loaded = service.load_plan(prepared['study_id'], work_dir=directory)
        native, legacy = [case['request'] for case in loaded['cases']]
        self.assertEqual(native['embedding'], {'provider': 'libdmet2', 'enabled': False})
        self.assertEqual(legacy['embedding']['provider'], 'libdmet')
        for request in (native, legacy):
            self.assertEqual(request['solver']['options']['impurity_solver_options'], {'beta': 800})
            self.assertTrue(request['solver']['options']['interacting_bath'])
            self.assertEqual(request['solver']['options']['max_iterations'], 50)


if __name__ == '__main__':
    unittest.main()
