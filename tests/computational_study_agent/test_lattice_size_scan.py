from __future__ import annotations

import copy
import json
import math
from collections import Counter
from pathlib import Path
import shutil
import subprocess
import unittest

from computational_study_agent.planner import build_study_plan
from pyscf_agent.backend.model_hamiltonian.lattice_resize import resize_periodic_lattice
from pyscf_agent.providers.libdmet.dmet import validate_dmet_model_request
from tests.pyscf_agent.test_dmet_beta_web_ui import DOM

ROOT = Path(__file__).resolve().parents[2]


def honeycomb(lx=4, ly=4):
    """Builder convention: a=(sqrt(3),0), b=(sqrt(3)/2,1.5)."""
    a, b = [math.sqrt(3), 0], [math.sqrt(3) / 2, 1.5]
    ids, sites, bonds = {}, [], []
    for y in range(ly):
        for x in range(lx):
            for basis in (0, 1):
                ids[x, y, basis] = len(sites)
                sites.append(
                    dict(
                        id=len(sites),
                        x=x * a[0] + y * b[0],
                        y=y * b[1] + basis,
                        cell_index=[x, y],
                        basis_index=basis,
                        sublattice='ab'[basis],
                        U=4.0,
                        epsilon=0.0,
                    )
                )
    for y in range(ly):
        for x in range(lx):
            for dx, dy in ((0, 0), (0, -1), (1, -1)):
                tx, ty = (x + dx) % lx, (y + dy) % ly
                wx, wy = x + dx - tx, y + dy - ty
                bonds.append(
                    dict(
                        id=len(bonds),
                        source=ids[x, y, 0],
                        target=ids[tx, ty, 1],
                        t=-1.0,
                        effective_t=-1.0,
                        V=2.0,
                        effective_V=2.0,
                        periodic=bool(wx or wy),
                        offset=dict(x=wx * a[0] + wy * b[0], y=wy * b[1]),
                    )
                )
    return dict(
        model='hubbard',
        preset='honeycomb',
        representation='finite_cluster',
        dimension=2,
        boundary='periodic',
        nelec=[lx * ly, lx * ly],
        sites=sites,
        bonds=bonds,
        primitive_cell=dict(vectors=[a, b], repetitions=[lx, ly], basis_size=2),
    )


def study():
    return dict(
        name='size-scan',
        objective='Fixed impurity directional scan',
        system_type='model_hamiltonian',
        base_model_spec=honeycomb(),
        base_task={
            'solver': {
                'name': 'dmet',
                'options': {
                    'execution_mode': 'finite_graph',
                    'fragment_definition': 'cell_shape',
                    'impurity_shape': [1, 2],
                    'impurity_solver': 'fci',
                    'reference': 'unrestricted',
                    'reference_density_guess': 'af',
                    'interacting_bath': False,
                    'max_iterations': 200,
                    'correlation_potential_mixing': 0.2,
                },
            }
        },
        sweep={'Lx': [2], 'Ly': [2, 4, 6]},
        observables=['energy'],
    )


def graph_signature(model):
    lookup = {s['id']: (*s['cell_index'], s['basis_index']) for s in model['sites']}
    return Counter(
        (
            tuple(sorted((lookup[b['source']], lookup[b['target']]))),
            b['effective_t'],
            b['effective_V'],
        )
        for b in model['bonds']
    )


class LatticeSizeScanTests(unittest.TestCase):
    def test_both_directional_scans_rebuild_physical_graph_and_keep_impurity(self):
        for sweep in ({'Lx': [2], 'Ly': [2, 4, 6]}, {'Ly': [6], 'Lx': [2, 4, 6]}):
            s = study()
            s['sweep'] = sweep
            s['base_model_spec']['nsites'] = len(s['base_model_spec']['sites'])
            before = copy.deepcopy(s)
            plan = build_study_plan(s)
            self.assertEqual(s, before)
            self.assertEqual(len(plan.cases), 3)
            for c in plan.cases:
                lx, ly = c.variables['Lx'], c.variables['Ly']
                m = c.model_spec
                self.assertEqual(graph_signature(m), graph_signature(honeycomb(lx, ly)))
                self.assertEqual(len(m['sites']), 2 * lx * ly)
                self.assertEqual(m['nsites'], len(m['sites']))
                self.assertEqual(len(m['bonds']), 3 * lx * ly)
                self.assertEqual(m['nelec'], [lx * ly, lx * ly])
                degrees = Counter(
                    v for bond in m['bonds'] for v in (bond['source'], bond['target'])
                )
                self.assertEqual(set(degrees.values()), {3})
                self.assertEqual(len(m['graph']['nodes']), 2 * lx * ly)
                self.assertEqual(len(m['graph']['edges']), 3 * lx * ly)
                self.assertEqual(c.request['solver'], s['base_task']['solver'])
                errors, config = validate_dmet_model_request(
                    m, c.request['solver']['options']
                )
                self.assertEqual(errors, [])
                self.assertEqual(config['fragment_site_counts'], [4] * (lx * ly // 2))

    def test_two_cell_source_has_unambiguous_periodic_seams(self):
        with self.assertRaisesRegex(ValueError, 'nsites'):
            resize_periodic_lattice(dict(honeycomb(2, 2), nsites=48), {'Lx': 6, 'Ly': 4})
        self.assertEqual(
            graph_signature(
                resize_periodic_lattice(honeycomb(2, 2), {'Lx': 6, 'Ly': 4})
            ),
            graph_signature(honeycomb(6, 4)),
        )

    def test_grid_and_explicit_design_support_sizes_before_coefficient_operations(self):
        for mode in ('grid', 'cases'):
            s = study()
            s.pop('sweep')
            s['case_design'] = {
                'mode': mode,
                'template': {
                    'operations': [
                        {'op': 'set_global_parameter', 'parameter': 'U', 'value': '$U'}
                    ]
                },
            }
            if mode == 'grid':
                s['case_design']['variables'] = {'Lx': [2], 'Ly': [2, 4], 'U': [1, 8]}
            else:
                s['case_design']['cases'] = [
                    {'variables': {'Lx': 2, 'Ly': l, 'U': u}}
                    for l, u in [(2, 1), (4, 8)]
                ]
            plan = build_study_plan(s)
            self.assertEqual(len(plan.cases), 4 if mode == 'grid' else 2)
            for c in plan.cases:
                self.assertEqual(
                    {site['U'] for site in c.model_spec['sites']}, {c.variables['U']}
                )
                self.assertEqual(len(c.model_spec['sites']), 4 * c.variables['Ly'])
        s = study()
        s.pop('sweep')
        s['case_design'] = {'variables': {'Ly': [2, 4]}}
        self.assertEqual(
            [len(c.model_spec['sites']) for c in build_study_plan(s).cases], [16, 32]
        )

    def test_invalid_sizes_filling_geometry_and_missing_offsets_are_rejected(self):
        for value in (0, 1, 2.5, True, 65, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resize_periodic_lattice(honeycomb(), {'Ly': value})
        for change, match in [
            ('open', 'periodic'),
            ('defect', 'translation'),
            ('offset', 'offset'),
            ('filling', 'filling'),
            ('geometry', 'coordinates'),
        ]:
            m = honeycomb()
            if change == 'open':
                m['boundary'] = 'open'
            if change == 'defect':
                m['sites'][0]['U'] = 99
            if change == 'offset':
                next(b for b in m['bonds'] if b['periodic']).pop('offset')
            if change == 'filling':
                m['nelec'] = [3, 3]
            if change == 'geometry':
                m['sites'][5]['x'] += 0.1
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, match):
                resize_periodic_lattice(m, {'Lx': 2, 'Ly': 2})

    def test_incompatible_impurity_and_auto_refinement_are_not_accepted(self):
        s = study()
        s['sweep'] = {'Lx': [2], 'Ly': [3]}
        with self.assertRaisesRegex(ValueError, 'divisible'):
            build_study_plan(s)
        s = study()
        s['grid_refinement'] = {'axes': ['Ly']}
        with self.assertRaisesRegex(ValueError, 'static size scan'):
            build_study_plan(s)

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_predefined_kuhf_options_survive_planner_submission(self):
        script = DOM + (ROOT / 'computational_study_agent/web_assets/planner-spec.js').read_text()
        script += r"""
const preflight = {
  system_type:'model_hamiltonian', study_mode:'static', base_model_input_file:'/tmp/honeycomb.json',
  base_task:{solver:'kuhf'},
  lattice_size_convergence:{enabled:true, parameter_points:[{U:1,V:1}], seeds:['cdw'],
    tolerances:{energy_per_site:1e-5}}
};
control('planner-model-solver').options.push({value:'kuhf'});
syncPlannerModelSolverControls(preflight);
assert.equal(control('planner-model-solver').value,'kuhf');
parseStudySpec = () => deepCopy(preflight);
control('study-system').value = 'model_hamiltonian';
control('grid-refinement-enabled').checked = false;
control('lattice-scan-expanded').checked = false;
control('model-hamiltonian-input-file').value = preflight.base_model_input_file;
assert.deepEqual(prepareStudySpecForRequest('static'), preflight);
const singleKuhf = {
  system_type:'model_hamiltonian', study_mode:'static', base_model_input_file:preflight.base_model_input_file,
  base_task:{solver:{name:'kuhf', options:{reference_density_guess:'cdw', kmesh:[4,8]}}}
};
parseStudySpec = () => deepCopy(singleKuhf);
assert.deepEqual(prepareStudySpecForRequest('static'), singleKuhf);
for (const name of ['fci', 'block2_dmrg', 'imported_solver']) {
  const paired = {...singleKuhf, base_task:{solver:{name, options:{nroots:4}}},
    case_design:{mode:'cases', cases:[
      {label:'small', variables:{Lx:2,Ly:2}, request_updates:{spin:0}},
      {label:'large', variables:{Lx:4,Ly:4}, request_updates:{spin:2}},
    ]}};
  parseStudySpec = () => deepCopy(paired);
  syncPlannerModelSolverControls(paired);
  syncLatticeSizeScanControls(paired);
  assert.deepEqual(prepareStudySpecForRequest('static'), paired);
  let count;
  withLatticeSizeScan(paired, {Lx:'2,4',Ly:'2,6'}, size => {count = size;});
  assert.equal(count,8);
}
"""
        proc = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_fresh_builder_draft_size_scan_builds_without_parameter_cases(self):
        initial = study()
        initial.pop('sweep')
        initial['case_design'] = {'mode': 'cases', 'cases': []}
        script = (
            DOM
            + (ROOT / 'computational_study_agent/web_assets/planner-spec.js').read_text()
            + '\nconst initial = ' + json.dumps(initial) + ';\n'
            + """
const sized = withLatticeSizeScan(initial, {Lx: '2', Ly: '2,4,6'});
assert.deepEqual(initial.case_design.cases, []);
syncLatticeSizeScanControls(sized);
assert.equal(control('lattice-scan-expanded').checked, true);
assert.equal(control('lattice-scan-Ly').value, '2, 4, 6');
assert.deepEqual(withLatticeSizeScan(sized, {Lx: '2', Ly: '2,4,6'}), sized);
console.log(JSON.stringify(sized));
"""
        )
        proc = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = build_study_plan(json.loads(proc.stdout))
        self.assertEqual([len(case.model_spec['sites']) for case in plan.cases], [8, 16, 24])
        for case in plan.cases:
            self.assertEqual({site['U'] for site in case.model_spec['sites']}, {4.0})
            self.assertEqual(case.request['solver'], initial['base_task']['solver'])

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_ui_preserves_representative_points_solver_and_round_trips(self):
        script = (
            DOM
            + (
                ROOT / 'computational_study_agent/web_assets/planner-spec.js'
            ).read_text()
            + """
const original={system_type:'model_hamiltonian',base_task:{solver:{name:'dmet',options:{impurity_shape:[1,2]}}},case_design:{mode:'cases',cases:[{variables:{U:1,V:1}},{variables:{U:8,V:1}}]}};
const result=withLatticeSizeScan(original,{Lx:'2',Ly:'2,4,6'});
assert.equal(result.case_design.cases.length,6);
assert.deepEqual(result.base_task,original.base_task);
assert.equal(original.case_design.cases.length,2);
assert.equal(withLatticeSizeScan(result,{Lx:'2',Ly:'2,4,6'}).case_design.cases.length,6);
syncLatticeSizeScanControls(result);
assert.equal(control('lattice-scan-Lx').value,'2');
assert.equal(control('lattice-scan-Ly').value,'2, 4, 6');
let linkedSpec;
parseStudySpec = () => deepCopy(result);
setStudySpec = spec => {
  linkedSpec = spec;
  syncLatticeSizeScanControls(spec);
};
snapshotCurrentTaskSession = () => {};
// Preserve even a pending field edit that has not emitted change yet.
control('lattice-scan-expanded').checked = true;
control('lattice-scan-Ly').value = '2, 4, 6, 8';
setModelInputFile('/tmp/new-builder-model.json');
assert.equal(linkedSpec.base_model_input_file, '/tmp/new-builder-model.json');
assert.deepEqual(linkedSpec.case_design, result.case_design);
assert.equal(control('lattice-scan-expanded').checked, true);
assert.equal(control('lattice-scan-Lx').value, '2');
assert.equal(control('lattice-scan-Ly').value, '2, 4, 6, 8');
const second=withLatticeSizeScan(result,{Lx:'2,4,6',Ly:'6'});
assert.equal(second.case_design.cases.length,6);
assert.ok(second.case_design.cases.every(c=>c.variables.Ly===6));
assert.throws(()=>withLatticeSizeScan(original,{Ly:'2.5'}),/integers/);
assert.throws(()=>withLatticeSizeScan({...original,grid_refinement:{axes:['U']}},{Ly:'2,4'}),/Turn off/);
assert.deepEqual(withLatticeSizeScan({system_type:'model_hamiltonian',sweep:{U:[1,8]}},{Ly:'2,4'}).sweep,{U:[1,8],Ly:[2,4]});
"""
        )
        proc = subprocess.run(['node', '--input-type=commonjs', '-'], input=script, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    unittest.main()
