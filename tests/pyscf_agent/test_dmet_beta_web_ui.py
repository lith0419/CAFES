from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from computational_study_agent.application import StudyApplicationService
from pyscf_agent.web.ui import dmet_ui_contract
from pyscf_agent.application import CalculationApplicationService
from tests.computational_study_agent.support import hubbard_dimer_spec, providers_installed


ROOT = Path(__file__).resolve().parents[2]
DOM = "const DMET_UI_CONTRACT = " + json.dumps(dmet_ui_contract()) + ";\n" + """
const assert = require('node:assert/strict');
const controls = {};
function control(id) {
  if (!controls[id]) {
    const hidden = new Set();
    controls[id] = {checked: true, disabled: false, validity: {badInput: false},
      _value: '', get value() {return this._value;}, set value(v) {this._value = String(v);},
      options: ['fci', 'ccsd', 'dmet', 'block2_dmrg'].map(value => ({value})),
      add(option) {this.options.push(option);},
      classList: {toggle(name, yes) {yes ? hidden.add(name) : hidden.delete(name);},
                  contains(name) {return hidden.has(name);}}};
  }
  return controls[id];
}
const document = {getElementById: control, createElement: () => ({})};
function deepCopy(v) {return JSON.parse(JSON.stringify(v));}
function normalizeSystemType(v) {return v;}
function integerInputValue(id, fallback) {return Number(control(id).value) || fallback;}
function numericInputValue(id, fallback) {return Number(control(id).value) || fallback;}
"""


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class DmetBetaWebUiTests(unittest.TestCase):
    @providers_installed()
    def test_planner_preserves_explicit_translated_v_through_save_and_validation(self):
        from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec
        from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request

        model = _periodic_honeycomb_spec(4, 4)
        for bond in model['bonds']:
            bond['V'] = bond['effective_V'] = 1.0
        spec = {'name': 'translated-v-ui', 'objective': 'Keep translated U+V',
                'system_type': 'model_hamiltonian', 'study_mode': 'static',
                'base_model_spec': model, 'observables': ['energy'],
                'base_task': {'solver': {'name': 'dmet', 'options': {
                    'execution_mode': 'translational', 'interacting_bath': False,
                    'fragment_definition': 'cell_shape', 'impurity_shape': [1, 2],
                }}}}
        script = DOM + (ROOT / 'computational_study_agent/web_assets/planner-spec.js').read_text()
        script += '\nconst spec = ' + json.dumps(spec) + ';\n'
        script += """
syncPlannerModelSolverControls(spec);
assert.equal(control('planner-dmet-execution-mode').value, 'translational');
const roundTrip = applyPlannerModelSolverToSpec(deepCopy(spec));
assert.equal(roundTrip.base_task.solver.options.execution_mode, 'translational');
assert.equal(roundTrip.base_task.solver.options.interacting_bath, false);
control('planner-dmet-execution-mode').value = '';
assert.equal(Object.hasOwn(plannerDmetOptionsFromControls(), 'execution_mode'), false);
console.log(JSON.stringify(roundTrip));
"""
        result = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as directory:
            service = StudyApplicationService()
            saved = service.prepare_study(json.loads(result.stdout), work_dir=directory)
            loaded = service.load_plan(saved['study_id'], work_dir=directory)
            options = loaded['cases'][0]['request']['solver']['options']
            self.assertEqual(options['execution_mode'], 'translational')
            errors, configuration = validate_dmet_model_request(model, options)
            self.assertFalse(errors)
            self.assertEqual(configuration['execution_mode'], 'translational')

    def ui_options(self, planner):
        if planner:
            paths = ['computational_study_agent/web_assets/planner-spec.js']
            prefix, collect, sync = 'planner', 'plannerDmetOptionsFromControls', 'syncPlannerDmetConditionalControls'
            restore = """
syncPlannerModelSolverControls({base_task: {solver: {name: 'dmet', options: saved}}});
assert.equal(control(betaId).value, '1000');
assert.equal(control(bathId).value, 'false');
syncPlannerModelSolverControls({base_task: {solver: 'dmet'}});
assert.equal(control(betaId).value, '');
assert.equal(control(bathId).value, 'true');
const defaults = collect();
assert.equal(defaults.max_iterations, 50);
assert.equal(defaults.correlation_potential_mixing, 1);
assert.equal(defaults.reference_density_bias, 0.05);
assert.equal(defaults.bath_spin_dimension_policy, 'native');
assert.equal(defaults.diis_enabled, true);
assert.equal(defaults.diis_start, 4);
assert.equal(defaults.diis_space, 4);
assert.equal(defaults.impurity_scf_diis, true);
assert.equal(Object.hasOwn(defaults.impurity_solver_options, 'beta'), false);
syncPlannerModelSolverControls({base_task: {solver: {name: 'dmet', options: {
  ...defaults, max_iterations: 123, correlation_potential_mixing: 0.3,
  reference_density_bias: 0.1, bath_spin_dimension_policy: 'native',
  diis_enabled: false, diis_start: 7, diis_space: 6,
  impurity_scf_diis: false, solver_tolerance: 1e-9,
  impurity_solver_options: {beta: 800, smearing: false}
}}}});
const restored = collect();
assert.equal(restored.max_iterations, 123);
assert.equal(restored.correlation_potential_mixing, 0.3);
assert.equal(restored.reference_density_bias, 0.1);
assert.equal(restored.bath_spin_dimension_policy, 'native');
assert.equal(restored.diis_enabled, false);
assert.equal(restored.diis_start, 7);
assert.equal(restored.diis_space, 6);
assert.equal(restored.impurity_scf_diis, false);
assert.equal(restored.solver_tolerance, 1e-9);
assert.deepEqual(restored.impurity_solver_options, {beta: 800, smearing: false});
"""
        else:
            paths = ['pyscf_agent/web_assets/assistant-structures.js',
                     'pyscf_agent/web_assets/assistant-forms.js']
            prefix, collect, sync = 'model', 'collectDmetSolverOptions', 'syncDmetImpuritySolverControls'
            restore = """
setSelectValue = (id, value) => {control(id).value = value;};
syncTaskFamilyControls = () => {};
syncDmetFragmentControls = () => {};
applyTaskSpecToForm({task_type: 'model_hamiltonian', solver: {name: 'dmet', options: saved}});
assert.equal(control(betaId).value, '1000');
assert.equal(control(bathId).value, 'false');
applyTaskSpecToForm({task_type: 'model_hamiltonian', solver: {name: 'dmet', options: {}}});
assert.equal(control(betaId).value, '');
assert.equal(control(bathId).value, 'true');
"""
        script = DOM + '\n'.join((ROOT / path).read_text() for path in paths)
        script += f"""
const prefix = {json.dumps(prefix)};
const solverId = prefix === 'planner' ? 'planner-model-solver' : 'model-solver';
const betaId = prefix + '-dmet-ccsd-beta';
const bathId = prefix + '-dmet-interacting-bath';
const impurityId = prefix + '-dmet-impurity-solver';
const collect = {collect}, sync = {sync};
control(solverId).value = 'dmet';
control(impurityId).value = 'ccsd';
sync();
assert.equal(control(betaId).disabled, false);
assert.equal(control(betaId + '-control').classList.contains('hidden'), false);
assert.deepEqual(collect().impurity_solver_options, {{}});
control(betaId).value = '1e3';
control(bathId).value = 'true';
assert.equal(collect().interacting_bath, true);
control(bathId).value = 'false';
const saved = collect();
assert.equal(saved.interacting_bath, false);
assert.deepEqual(saved.impurity_solver_options, {{beta: 1000}});
for (const other of ['fci', 'block2_dmrg']) {{
  control(impurityId).value = other; sync();
  const supportsBeta = other === 'fci';
  assert.equal(control(betaId).disabled, !supportsBeta);
  assert.equal(control(betaId + '-control').classList.contains('hidden'), !supportsBeta);
  assert.equal(Object.hasOwn(collect().impurity_solver_options, 'beta'), supportsBeta);
}}
control(impurityId).value = 'ccsd'; sync();
assert.equal(collect().impurity_solver_options.beta, 1000);
control(betaId).value = '';
assert.deepEqual(collect().impurity_solver_options, {{}});
control(betaId).validity.badInput = true;
assert.deepEqual(collect().impurity_solver_options, {{beta: null}});
control(betaId).validity.badInput = false;
control(betaId).value = '0';
assert.equal(collect().impurity_solver_options.beta, 0);
control(solverId).value = 'fci'; sync();
assert.equal(control(betaId).disabled, true);
{restore}
console.log(JSON.stringify(saved));
"""
        result = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_assistant_beta_round_trip_reaches_task_validation(self):
        options = self.ui_options(planner=False)
        task = {'task_type': 'model_hamiltonian',
                'model_hamiltonian': {'spec': hubbard_dimer_spec()},
                'solver': {'name': 'dmet', 'options': options}}
        service = CalculationApplicationService()
        result = service.validate_task_spec(task)
        self.assertTrue(result['valid'], result['errors'])
        self.assertEqual(result['task_spec']['solver']['options']['impurity_solver_options'], {'beta': 1000.0})
        for beta in (0, None):
            task['solver']['options']['impurity_solver_options']['beta'] = beta
            self.assertFalse(service.validate_task_spec(task)['valid'])

    @providers_installed()
    def test_planner_beta_round_trip_survives_saved_study_preparation(self):
        options = self.ui_options(planner=True)
        spec = {'name': 'beta-ui', 'objective': 'Verify beta input',
                'system_type': 'model_hamiltonian', 'study_mode': 'static',
                'base_model_spec': hubbard_dimer_spec(),
                'base_task': {'solver': {'name': 'dmet', 'options': options}},
                'observables': ['energy']}
        with tempfile.TemporaryDirectory() as directory:
            service = StudyApplicationService()
            prepared = service.prepare_study(spec, work_dir=directory)
            loaded = service.load_plan(prepared['study_id'], work_dir=directory)
            self.assertEqual(loaded['cases'][0]['request']['solver']['options']['impurity_solver_options'],
                             {'beta': 1000})
