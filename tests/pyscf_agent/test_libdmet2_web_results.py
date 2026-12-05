"""Execute the actual results renderer against both DMET evidence layouts."""

from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
HARNESS = r"""
const assert = require('node:assert/strict');
let lastPreparationMeta = null, currentPrepareCacheScope = 'llm:disabled';
let summaryRows = [];
function langText(en, zh) { return en; }
function t(key) { return key; }
function formatPeriodicNumberList(value) { return Array.isArray(value) ? value.join(', ') : ''; }
function renderTableWithNotes(id, columns, rows) { if (id === 'summary') summaryRows = rows; }
function setPre() {}
for (const name of ['renderStatus', 'renderStats', 'renderStrongCorrelationDiagnostics',
    'renderActiveSpaceAudit', 'renderTargetedStateEnergies', 'renderBlock2Analysis',
    'renderStructuredResults', 'renderDefaultsAndRetries', 'renderDiagnostics',
    'renderAttempts', 'renderRawOutputs', 'setAnalyzeState',
    'renderWikiExtractionControls']) eval(name + ' = () => {};');
function renderDmet(dmet, type = 'model_hamiltonian', extra = {}) {
  const key = type === 'periodic' ? 'periodic_dmet' : 'dmet_result';
  renderSummary({task_spec: {task_type: type, solver: {name: 'dmet'}},
    structured_results: {[key]: dmet, ...extra}});
  return Object.fromEntries(summaryRows);
}
const check = (id, observed, limit, required = true) => ({id, observed, limit, required,
  operator: 'less_than', category: 'convergence', source: 'native_adapter'});
"""


@unittest.skipUnless(shutil.which('node'), 'node is not installed')
class LibDMET2WebResultsTests(unittest.TestCase):
    def render(self, script):
        source = (ROOT / 'pyscf_agent/web_assets/assistant-results.js').read_text()
        completed = subprocess.run(['node'], input=source + '\n' + HARNESS + '\n' + script,
                                   text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_legacy_grouped_ccsd_scf_and_lambda_evidence(self):
        self.render(r"""
const rows = renderDmet({provider: 'libdmet', impurity_solver: 'ccsd',
  smearing: {beta: 1000, sigma: .001},
  impurity_solver_details: [{converged: true, lambda_converged: true,
    scf_calls: [{converged: true, accepted: true, beta: 1000, gradient_norm: 1e-7,
      gradient_tolerance: 1e-5, diis: 'adiis_cdiis'}]}]});
assert.equal(rows['DMET provider'], 'libdmet');
assert.equal(rows['CCSD impurity SCF β'], '1000');
assert.equal(rows['CCSD preliminary SCF'], 'Converged');
assert.equal(rows['CCSD lambda convergence'], 'Converged');
assert.match(rows['CCSD unshifted SCF gradient'], /1\.000e-7/);
assert.equal(rows['CCSD impurity SCF DIIS'], 'adiis_cdiis');
assert.equal(rows['DMET impurity solves'], 'Not recorded');
""")

    def test_flat_native_ccsd_partial_failure_and_distinct_chemical_potentials(self):
        self.render(r"""
const rows = renderDmet({provider: 'libdmet2', impurity_solver: 'ccsd',
  chemical_potential: [0, .25], impurity_chemical_potential_shift: [-.1, .1],
  impurity_solver_details: [
    {call: 1, fragment_id: 'left', converged: true, lambda_converged: true,
     preliminary_scf: [{beta: 1000, converged: true, gradient_norm: 2e-8, gradient_tolerance: 1e-5}]},
    {call: 2, fragment_id: 'left', converged: false, lambda_converged: false,
     error: 'CCSD lambda did not converge',
     preliminary_scf: [{beta: null, converged: true, gradient_norm: 0, gradient_tolerance: 1e-5}]}],
  quality_checks: [{...check('dmet_energy_change', .03, .001), operator: 'absolute_less_than'}, check('fit_residual', .2, .01, false)]});
assert.equal(rows['DMET impurity solves'], '2');
assert.equal(rows['DMET impurity convergence'], 'Not converged');
assert.equal(rows['CCSD impurity SCF β'], '1000, ∞ (zero-temperature)');
assert.equal(rows['CCSD lambda convergence'], 'Not converged');
assert.equal(rows['Lattice Fermi level μ'], '0, 0.25');
assert.equal(rows['Impurity chemical-potential shift'], '-0.1, 0.1');
assert.match(rows['DMET failed / missing evidence'], /Energy change: 0\.03; requires \|value\| < 0\.001/);
assert.match(rows['DMET failed / missing evidence'], /left, solve 2: CCSD lambda did not converge/);
assert.equal(rows['DMET scientific checks'], '0/1 required checks passed');
assert.match(rows['DMET diagnostics (not required for convergence)'], /fit residual/);
""")

    def test_block2_cumulative_snapshots_count_each_solve_and_mps_once(self):
        self.render(r"""
const details = [];
for (const fragment_id of ['left', 'right']) {
  for (let call = 1; call <= 3; call++) details.push({fragment_id, call, converged: true,
    block2_details: {call_count: call, converged: true,
      convergence: {final_discarded_weight: call === 3 ? 0 : 1e-7},
      bond_dimension_plan: {effective_max_bond_dimension: 64},
      calls: Array.from({length: call}, (_, i) => ({call: i + 1, converged: true, restart_applied: i > 0}))}});
}
const rows = renderDmet({provider: 'libdmet2', impurity_solver: 'block2_dmrg', impurity_solver_details: details});
assert.equal(rows['DMRG impurity solves'], '6');
assert.equal(rows['DMRG MPS continuations'], '4');
assert.equal(rows['DMRG maximum bond dimension'], '64');
assert.equal(rows['DMRG final discarded weight'], '1.000e-7 (worst reported solve)');
assert.equal(rows['DMRG impurity convergence'], 'Converged');
""")

    def test_legacy_block2_groups_keep_zero_and_partial_restart_evidence(self):
        self.render(r"""
const groups = [{converged: true, call_count: 2, convergence: {final_discarded_weight: 0},
  calls: [{call: 1, converged: true, restart_applied: false}, {call: 2, converged: true, restart_applied: true}]}];
let rows = renderDmet({provider: 'libdmet', impurity_solver: 'block2_dmrg', impurity_solver_details: groups});
assert.equal(rows['DMRG impurity solves'], '2');
assert.equal(rows['DMRG MPS continuations'], '1');
assert.equal(rows['DMRG final discarded weight'], '0.000e+0 (worst reported solve)');
delete groups[0].calls[1].restart_applied;
rows = renderDmet({provider: 'libdmet', impurity_solver: 'block2_dmrg', impurity_solver_details: groups});
assert.equal(rows['DMRG MPS continuations'], '0 (1/2 calls recorded)');
groups[0].calls.forEach(call => delete call.converged);
rows = renderDmet({provider: 'libdmet', impurity_solver: 'block2_dmrg', impurity_solver_details: groups});
assert.equal(rows['DMRG impurity convergence'], 'Converged');
""")

    def test_missing_evidence_never_becomes_zero_or_success(self):
        self.render(r"""
let rows = renderDmet({provider: 'libdmet2', impurity_solver: 'block2_dmrg',
  impurity_solver_details: [{convergence: {final_discarded_weight: null}}],
  spin_reference: {libdmet_sz: null, total_sz: null, nalpha: null, nbeta: null},
  local_observables: {status: 'available', density: [null], local_magnetization: [null],
    nearest_neighbor_spin_correlation: null, mean_double_occupancy: null}});
for (const label of ['DMRG impurity solves', 'DMRG MPS continuations',
    'DMRG final discarded weight', 'DMRG impurity convergence', 'DMET scientific checks']) {
  assert.equal(rows[label], 'Not recorded', label);
}
for (const label of ['Nearest-neighbor spin correlation', 'Mean double occupancy',
    'DMET spin sector', 'Maximum |local magnetization|', 'Local density range']) assert(!(label in rows), label);
rows = renderDmet({impurity_solver: 'block2_dmrg', impurity_solver_details: [{call_count: 0, calls: []}]});
assert.equal(rows['DMRG impurity solves'], '0');
assert.equal(rows['DMRG MPS continuations'], '0');
assert.equal(rows['DMRG impurity convergence'], 'Not recorded');
""")

    def test_periodic_grouped_native_calls_render_without_invented_beta(self):
        self.render(r"""
const rows = renderDmet({provider: 'libdmet2', impurity_solver: 'ccsd', converged: true,
  impurity_solver_details: ['A', 'B'].map(fragment_id => ({fragment_id, calls: [
    {call: 1, converged: true, solver_converged: true, lambda_converged: true,
     preliminary_scf: [{converged: true}]}]})),
  quality_checks: [check('dmet_energy_change', 0, 1e-6)]}, 'periodic', {converged: true});
assert.equal(rows['DMET provider'], 'libdmet2');
assert.equal(rows['DMET impurity solves'], '2');
assert.equal(rows['CCSD impurity SCF β'], 'Not recorded');
assert.equal(rows['CCSD unshifted SCF gradient'], 'Not recorded');
assert.equal(rows['CCSD lambda convergence'], 'Converged');
assert.equal(rows['DMET scientific checks'], '1/1 required checks passed');
assert.equal(rows['DMET converged'], 'yes');
assert(!('SCF converged' in rows));
""")

    def test_missing_checks_and_failed_preliminary_scf_keep_failure_reason(self):
        self.render(r"""
const rows = renderDmet({provider: 'libdmet2', impurity_solver: 'ccsd', smearing: {beta: 1000},
  impurity_solver_details: [
    {call: 1, converged: true, lambda_converged: true, preliminary_scf: [{converged: true, beta: 1000}]},
    {call: 2, converged: false, error: 'unshifted gradient failed',
     preliminary_scf: [{converged: true, accepted: false}]}],
  quality_checks: [check('particle_count', null, 1e-5)]});
assert.equal(rows['CCSD impurity SCF β'], '1000 (partial evidence)');
assert.equal(rows['CCSD preliminary SCF'], 'Not converged');
assert.equal(rows['CCSD lambda convergence'], 'Incomplete evidence');
assert.match(rows['DMET failed / missing evidence'], /particle count: Not recorded/);
assert.match(rows['DMET failed / missing evidence'], /unshifted gradient failed/);
""")

    def test_empty_full_mu_limit_requires_explicit_convention(self):
        self.render(r"""
let rows = renderDmet({chemical_potential: null, impurity_chemical_potential_shift: 0});
assert.equal(rows['Lattice Fermi level μ'], 'Not recorded');
assert.equal(rows['Impurity chemical-potential shift'], '0');
rows = renderDmet({chemical_potential: [null, null], chemical_potential_convention: {
  null_lattice_fermi_level: 'empty_or_full_sector_infinite_limit'}});
assert.equal(rows['Lattice Fermi level μ'], 'empty/full-sector limit, empty/full-sector limit');
""")

    def test_fci_smearing_is_not_labeled_as_ccsd_and_small_failed_values_survive(self):
        self.render(r"""
const rows = renderDmet({provider: 'libdmet2', impurity_solver: 'fci',
  smearing: {beta: 500, sigma: .002},
  quality_checks: [check('dmet_spin_particle_error', 2e-8, 1e-8),
    {id: 'missing_contract', observed: 0, limit: 1, operator: 'less_than', category: 'constraint'}]});
assert.equal(rows['DMET β (lattice SCF / density fit)'], '500');
assert(!Object.keys(rows).some(label => label.startsWith('CCSD')));
assert.match(rows['DMET failed / missing evidence'], /Particle count: 2\.000e-8/);
assert.match(rows['DMET failed / missing evidence'], /missing contract: invalid evidence/);
assert.equal(rows['DMET scientific checks'], '0/2 required checks passed');
""")

    def test_missing_scf_for_a_failed_solve_keeps_partial_evidence(self):
        self.render(r"""
const rows = renderDmet({impurity_solver: 'ccsd', impurity_solver_details: [
  {call: 1, converged: true, lambda_converged: true, preliminary_scf: [{converged: true, beta: 1000}]},
  {call: 2, converged: false, error: 'SCF setup failed', preliminary_scf: []}]});
assert.equal(rows['DMET impurity solves'], '2');
assert.equal(rows['CCSD preliminary SCF'], 'Incomplete evidence');
assert.equal(rows['CCSD lambda convergence'], 'Incomplete evidence');
assert.match(rows['DMET failed / missing evidence'], /SCF setup failed/);
assert.match(rows['DMET failed / missing evidence'], /^solve 2:/);
""")
