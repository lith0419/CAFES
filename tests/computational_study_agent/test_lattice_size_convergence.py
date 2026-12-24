from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.lattice_size_convergence import normalize_policy, scan_sizes, summarize
from computational_study_agent.schema import StudyPlan, StudyReport, StudySpec
from computational_study_agent.validation import has_errors, validate_study_plan, validate_study_spec
from tests.computational_study_agent.test_lattice_size_scan import honeycomb


def study():
    return {
        'name': 'Periodic mean-field size check',
        'objective': 'Evaluate the smallest qualified mesh',
        'system_type': 'model_hamiltonian',
        'base_model_spec': honeycomb(4, 4),
        'lattice_size_convergence': {
            'parameter_points': [{'U': 8, 'V': 1}],
            'seeds': ['af', 'cdw'],
            'sizes': [2, 4],
            'reference_size': 4,
            'scans': [{'axis': 'Ly', 'fixed_size': 2}, {'axis': 'Lx', 'fixed_size': 4}],
        },
    }


def _record(case, *, energy=0.0, order='AF-like', converged=True):
    variables = case.variables
    return {
        'case_id': case.case_id,
        'variables': variables,
        'task_report': {
            'execution_status': 'succeeded',
            'structured_results': {
                'converged': converged, 'final_state': order, 'energy_per_site': energy,
                'mean_double_occupancy': 0.1, 'charge_imbalance': 0.0,
                'staggered_magnetization': 0.3 if variables['Lx'] == 4 else -0.3,
                'lattice_shape': [variables['Lx'], variables['Ly']],
                'reference_initial_guess': variables['seed'],
            },
        },
    }


class LatticeSizeConvergenceTests(unittest.TestCase):
    def test_policy_expands_unique_meshes_and_fingerprints_the_solver(self):
        spec = study()
        original = copy.deepcopy(spec)
        plan = StudyApplicationService().build_plan(spec)
        self.assertEqual(spec, original)
        self.assertEqual(StudySpec.from_dict(spec).to_dict()['lattice_size_convergence'], spec['lattice_size_convergence'])
        self.assertEqual(StudyPlan.from_dict(plan.to_dict()).lattice_size_convergence, plan.lattice_size_convergence)
        self.assertEqual(len(plan.cases), 6)
        self.assertEqual(scan_sizes(plan.lattice_size_convergence), [(2, 2), (2, 4), (4, 4)])
        for case in plan.cases:
            self.assertEqual(case.request['solver'], {'name': 'kuhf', 'options': {
                'reference_density_guess': case.variables['seed'],
                'kmesh': [case.variables['Lx'], case.variables['Ly']],
            }})
            self.assertEqual(case.model_spec['primitive_cell']['repetitions'], [4, 4])
            self.assertEqual({site['U'] for site in case.model_spec['sites']}, {8})
            self.assertEqual({bond['effective_V'] for bond in case.model_spec['bonds']}, {1})
            self.assertNotIn('strong_correlation_diagnostics', case.request['analysis']['outputs'])
        from computational_study_agent.case_summary import case_summary
        from computational_study_agent.grid.refinement import metric_sample

        metric = 'mean_double_occupancy'
        direct = StudyApplicationService().build_plan({**spec, 'observables': ['energy_per_site', metric]})
        case = direct.cases[0]
        record = _record(case)
        task = record['task_report']
        task['structured_results'].update(solver='kuhf', task_type='model_hamiltonian')
        row = case_summary(case, task, direct.observables, Path.cwd())
        self.assertEqual(row[metric], 0.1)
        self.assertNotIn('strong_correlation_diagnostics', direct.observables)
        self.assertEqual(metric_sample(record, {'name': metric}, case, row)[0], row[metric])
        self.assertEqual(plan.cost_estimate['cases'][0]['norb'], 8)
        self.assertEqual(plan.cost_estimate['cases'][-1]['norb'], 32)
        plan.cases[0].request['solver']['options']['kmesh'] = [3, 3]
        self.assertIn('invalid_lattice_size_convergence', [issue.code for issue in validate_study_plan(plan)])

    def test_no_conflicting_scan_or_invalid_tolerance_can_enter_plan(self):
        spec = study()
        self.assertFalse(has_errors(validate_study_spec(spec)))
        conflicting = {**spec, 'sweep': {'Lx': [2, 4]}}
        self.assertIn('invalid_lattice_size_convergence', [issue.code for issue in validate_study_spec(conflicting)])
        self.assertRaises(ValueError, normalize_policy, {'tolerances': {'energy_per_site': False}})
        self.assertRaises(ValueError, normalize_policy, {'tolerances': {'energy_per_site': float('nan')}})
        self.assertRaises(ValueError, normalize_policy, {'tolerances': {'unregistered_observable': 1e-5}})

    def test_saved_plan_rejects_swapped_uv_labels_with_the_same_seed_and_kmesh(self):
        payload = study()
        settings = payload['lattice_size_convergence']
        settings['parameter_points'].append({'U': 3, 'V': 2})
        settings['seeds'] = ['af']
        plan = StudyPlan.from_dict(StudyApplicationService().build_plan(payload).to_dict())
        cases = [case for case in plan.cases if (case.variables['Lx'], case.variables['Ly']) == (2, 2)]
        self.assertEqual(len(cases), 2)
        self.assertFalse(has_errors(validate_study_plan(plan)))
        first, second = cases
        for parameter in ('U', 'V'):
            first.variables[parameter], second.variables[parameter] = second.variables[parameter], first.variables[parameter]
        issues = validate_study_plan(plan)
        self.assertIn('invalid_lattice_size_convergence', [issue.code for issue in issues])
        self.assertTrue(any('reported U and V' in issue.message for issue in issues))

    def test_global_selection_and_figure_series_use_different_references(self):
        source = study()
        plan = StudyApplicationService().build_plan(source)
        records = [
            _record(case, energy={
                (2, 2): 1e-4 if case.variables['seed'] == 'af' else 0.0,
                (2, 4): 1e-4,
                (4, 4): 0.0,
            }[(case.variables['Lx'], case.variables['Ly'])])
            for case in plan.cases
        ]
        report = summarize(plan.lattice_size_convergence, records)
        af, cdw = report['groups']
        self.assertEqual(report['selected_size'], [4, 4])
        self.assertEqual(af['selected_size'], [4, 4])
        self.assertEqual(cdw['selected_size'], [2, 2])
        absolute = af['comparisons'][0]
        figure = af['scan_series'][0]['comparisons'][0]
        self.assertEqual(absolute['reason'], 'tolerance_exceeded')
        self.assertEqual(absolute['deltas']['absolute_staggered_magnetization'], 0.0)
        self.assertEqual(figure['deltas']['energy_per_site'], 0.0)
        self.assertTrue(figure['passed'])
        self.assertNotEqual(absolute['reference_case_id'], figure['reference_case_id'])

        source['lattice_size_convergence']['tolerances'] = {'energy_per_site': 2e-4}
        overridden = StudyApplicationService().build_plan(source)
        relaxed_by_researcher = summarize(overridden.lattice_size_convergence, records)
        self.assertEqual(relaxed_by_researcher['selected_size'], [2, 2])
        self.assertEqual(relaxed_by_researcher['provenance']['tolerance_overrides'], {'energy_per_site': 2e-4})
        records[0]['task_report']['structured_results']['final_state'] = 'CDW-like'
        report = summarize(overridden.lattice_size_convergence, records)
        self.assertEqual(report['groups'][0]['comparisons'][0]['reason'], 'final_order_mismatch')
        self.assertEqual(report['selected_size'], [4, 4])

    def test_missing_reference_and_unconverged_scf_cannot_pass(self):
        plan = StudyApplicationService().build_plan(study())
        records = [_record(case, converged=case.variables['Lx'] != 2) for case in plan.cases]
        report = summarize(plan.lattice_size_convergence, records[:-1])
        self.assertEqual(report['status'], 'incomplete')
        self.assertIsNone(report['selected_size'])
        af, cdw = report['groups']
        self.assertEqual(af['comparisons'][0]['reason'], 'scf_not_converged')
        self.assertEqual(cdw['comparisons'][0]['reason'], 'missing_result')

    def test_saved_full_result_can_restore_omitted_compact_evidence(self):
        plan = StudyApplicationService().build_plan(study())
        records = [_record(case) for case in plan.cases]
        task = records[0]['task_report']
        full = {**task['structured_results'], 'schema': 'pyscf-agent.structured-results.v1', 'solver': 'kuhf'}
        task['structured_results'] = {'converged': True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'study'
            root.mkdir()
            outside = Path(directory) / 'other-study.json'
            outside.write_text(json.dumps(full))
            task['artifacts'] = [{'kind': 'structured_results', 'path': str(outside)}]
            incomplete = summarize(plan.lattice_size_convergence, records, work_dir=root)
            self.assertEqual(incomplete['status'], 'incomplete')
            self.assertEqual(incomplete['groups'][0]['comparisons'][0]['reason'], 'result_identity_mismatch')
            (root / 'result.json').write_text(json.dumps(full))
            task['artifacts'][0]['path'] = 'result.json'
            complete = summarize(plan.lattice_size_convergence, records, work_dir=root)
            self.assertEqual(complete['status'], 'succeeded')
            self.assertEqual(complete['selected_size'], [2, 2])
            self.assertEqual(task['structured_results'], {'converged': True})

    def test_one_small_real_study_saves_numeric_report_and_provenance(self):
        payload = study()
        payload['lattice_size_convergence']['seeds'] = ['af']
        payload['observables'] = ['energy']
        with tempfile.TemporaryDirectory() as directory:
            report = StudyApplicationService().run_study(payload, work_dir=directory)
            tdl = report.lattice_size_convergence
            self.assertEqual(tdl['status'], 'succeeded')
            self.assertEqual(tdl['selected_size'], [4, 4])
            self.assertEqual(len(tdl['groups'][0]['comparisons']), 3)
            stored = json.loads((Path(report.work_dir) / 'lattice-size-convergence.json').read_text())
            self.assertEqual(StudyReport.from_dict(report.to_dict()).lattice_size_convergence, stored)
            self.assertEqual(stored['provenance']['policy_id'], 'study.policy.lattice_size_convergence')
            saved_plan = StudyPlan.from_dict(json.loads((Path(report.work_dir) / 'study-plan.json').read_text()))
            self.assertEqual(saved_plan.workflow_provenance['lattice_size_convergence'], stored['policy'])


if __name__ == '__main__':
    unittest.main()
