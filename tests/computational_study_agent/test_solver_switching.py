"""One rule decides which settings follow a case to another solver or method."""
from __future__ import annotations

import copy
import itertools
import unittest

from computational_study_agent.adaptive.refinement import build_refined_plan_from_decisions
from computational_study_agent.planner import build_study_plan
from computational_study_agent.retry import RetryAction, compile_retry, retry_edits
from computational_study_agent.schema import StudyPlan
from computational_study_agent.validation import validate_study_plan

NITROGEN = {'atom': 'N 0 0 0; N 0 0 1.4', 'basis': 'sto-3g', 'method': 'casscf',
            'active_space': {'ncas': 6, 'nelecas': 6, 'approved': True}}
CHAIN = {
    'model': 'hubbard', 'dimension': 1, 'boundary': 'open', 'nelec': [2, 2],
    'sites': [{'id': index, 'x': float(index), 'y': 0.0, 'U': 4.0} for index in range(4)],
    'bonds': [{'source': index, 'target': index + 1, 't': -1.0} for index in range(3)],
}
BLOCK2 = {'nroots': 2, 'bond_dimensions': [50, 100]}
DMET = {'impurity_size': 2, 'max_iterations': 5}


def molecular_study(solver, options, spelling):
    task = copy.deepcopy(NITROGEN)
    if spelling == 'nested':
        task['solver'] = {'name': solver, 'options': options}
    elif spelling == 'flat':
        task.update(active_space_solver=solver, active_space_solver_options=options)
    else:
        task['active_space'].update(target_solver=solver, target_solver_options=options)
    return {'name': 'switch', 'objective': 'compare', 'system_type': 'molecular',
            'base_task': task, 'observables': ['energy']}


def model_study(solver, options, spelling):
    task, model = {'task_type': 'model_hamiltonian'}, copy.deepcopy(CHAIN)
    if spelling == 'nested':
        task['solver'] = {'name': solver, 'options': options}
    elif spelling == 'method':
        task.update(method=solver, solver={'options': options})
    else:
        model['solver'] = {'name': solver, 'options': options}
    return {'name': 'switch', 'objective': 'compare', 'system_type': 'model_hamiltonian',
            'base_task': task, 'base_model_spec': model, 'observables': ['energy']}


def switched_plan(study, field, value, channel):
    if channel == 'sweep':
        return build_study_plan({**study, 'sweep': {field: [value]}})
    if channel in ('case', 'template'):
        item = {'request_updates': {field: value}} if channel == 'case' else {'variables': {'choice': value}}
        design = {'mode': 'cases', 'cases': [item]}
        if channel == 'template':
            design['template'] = {'request_updates': {field: '$choice'}}
        if study['system_type'] == 'model_hamiltonian':
            design.setdefault('template', {})['operations'] = [
                {'op': 'set_global_parameter', 'parameter': 'U', 'value': 4.0},
            ]
        return build_study_plan({**study, 'case_design': design})
    plan = build_study_plan(study)
    key = f'{field}.name' if channel == 'dotted retry' else field
    return compile_retry(plan, RetryAction('study', ['case-0001'], {'case-0001': {key: value}}))[0]


class SolverSwitchingTests(unittest.TestCase):
    def check(self, build, spellings, rows, channels):
        for (before, options, field, after, expected), spelling, channel in itertools.product(rows, spellings, channels):
            with self.subTest(before=before, after=after, spelling=spelling, channel=channel):
                study = build(before, options, spelling)
                plan = switched_plan(study, field, after, channel)
                self.assertEqual([issue.message for issue in validate_study_plan(plan)], [])
                task = plan.cases[0].prepared_task['task_spec']
                name, kept = expected
                if name:
                    self.assertEqual(task['solver']['name'], name)
                    self.assertEqual(plan.cases[0].inputs['solver'].get('options', {}), kept)
                else:
                    self.assertNotIn('solver', plan.cases[0].inputs)
                unused = {f'solver.options.{key}' for key in options.keys() - kept.keys()}
                if 'retry' not in channel:
                    for saved in (plan, StudyPlan.from_dict(plan.to_dict())):
                        self.assertEqual({item['field'] for item in saved.input_resolutions if item['resolved'] is None}, unused)
                else:
                    source = build_study_plan(study)
                    edits = retry_edits(source.cases[0].request, plan.cases[0].request)
                    replay = compile_retry(source, RetryAction('study', ['case-0001'], {'case-0001': edits}))[0]
                    self.assertEqual(replay.cases[0].inputs, plan.cases[0].inputs)

    def test_molecular_solver_and_method_changes(self):
        self.check(molecular_study, ('nested', 'flat', 'target'), (
            ('fci', {'nroots': 2, 'total_spin': 0}, 'solver', 'block2', ('block2_dmrg', {'nroots': 2})),
            ('block2', BLOCK2, 'solver', 'fci', ('fci', {'nroots': 2})),
            ('block2', BLOCK2, 'method', 'casci', ('block2_dmrg', BLOCK2)),
            ('block2', BLOCK2, 'method', 'fci', ('fci', {'nroots': 2})),
            ('block2', BLOCK2, 'method', 'ccsd', (None, {})),
        ), ('sweep', 'case', 'template', 'retry', 'dotted retry'))

        implicit = molecular_study('fci', {'total_spin': 0, 'nroots': 2}, 'nested')
        implicit['base_task']['solver'].pop('name')
        for channel in ('sweep', 'retry'):
            plan = switched_plan(implicit, 'solver', 'block2', channel)
            self.assertEqual(plan.cases[0].inputs['solver']['options'], {'nroots': 2})

        source = molecular_study('block2', {**BLOCK2, 'nroots': 3}, 'nested')
        for extra in ({}, {'solver': ['fci']}):
            plan = build_study_plan({**source, 'sweep': {'method': ['fci'], **extra}})
            self.assertEqual(validate_study_plan(plan), [])
            self.assertEqual(plan.cases[0].prepared_task['task_spec']['solver']['options'], {'nroots': 3})
            self.assertEqual(plan.cost_estimate['cases'][0]['nroots'], 3)

        source['base_task'].update(method='fci', solver={'name': 'fci', 'options': {'nroots': 3}},
                                   active_space={'target_solver': 'block2'})
        patch = {'method': 'casscf', 'active_space': NITROGEN['active_space']}
        plan = build_study_plan({**source, 'case_design': {'mode': 'cases', 'cases': [{'request_updates': patch}]}})
        self.assertEqual(plan.cases[0].inputs['solver'], {'name': 'block2_dmrg', 'options': {'nroots': 3}})

        for provider in ('block2', 'fci'):
            study = molecular_study(provider, {'orbital_restart_manifest': 'old.json'}, 'nested')
            plan = switched_plan(study, 'method', 'casci', 'sweep')
            self.assertNotIn('orbital_restart_manifest', plan.cases[0].inputs['solver'].get('options', {}))
            self.assertIn('solver.options.orbital_restart_manifest', [v['field'] for v in plan.input_resolutions])

    def test_model_solver_changes(self):
        self.check(model_study, ('nested', 'method', 'model'), (
            ('fci', {'nroots': 2}, 'solver', 'block2_dmrg', ('block2_dmrg', {'nroots': 2})),
            ('block2_dmrg', BLOCK2, 'solver', 'fci', ('fci', {'nroots': 2})),
            ('fci', {'nroots': 2}, 'solver', 'ccsd', ('ccsd', {})),
            ('dmet', DMET, 'solver', 'fci', ('fci', {})),
        ), ('sweep', 'case', 'template', 'retry', 'dotted retry'))

        source = model_study('fci', {'nroots': 3}, 'model')
        for selection in ({'sweep': {'solver': ['block2_dmrg']}}, {'base_task': {'solver': 'block2_dmrg'}}):
            plan = build_study_plan({**source, **selection})
            self.assertEqual(plan.cases[0].inputs['solver']['options'], {'nroots': 3})
            self.assertEqual(plan.cost_estimate['cases'][0]['nroots'], 3)

    def test_a_misspelled_inherited_option_is_reported(self):
        study = molecular_study('fci', {'nrots': 2}, 'nested')
        with self.assertRaisesRegex(ValueError, 'nrots'):
            build_study_plan({**study, 'sweep': {'solver': ['block2']}})

    def test_adaptive_routing_keeps_the_requested_states(self):
        active_space = {'enabled': True, 'selection_method': 'manual', 'ncas': 6, 'nelecas': 6,
                        'orbital_indices': [5, 6, 7, 8, 9, 10], 'approved': False}
        states = {'nroots': 3}
        for source, method, expected in (
            ('fci', 'casscf', states), ('fci', 'casci', states), ('casscf', 'fci', states), ('fci', 'ccsd', {}),
            ('casscf', 'casci', states),
        ):
            with self.subTest(source=source, method=method):
                task = {'atom': 'N 0 0 0; N 0 0 1.8', 'basis': '6-31g', 'method': source,
                        'solver': {'name': 'fci', 'options': states.copy()}}
                if source == 'casscf':
                    task['solver']['options']['state_average_weights'] = [0.4, 0.3, 0.3]
                decision = {'case_id': 'case-0001', 'variables': {}, 'recommended_method': method,
                            'level': 'strong', 'active_space_contract': active_space}
                refined = build_refined_plan_from_decisions({
                    'name': 'states', 'objective': 'route', 'system_type': 'molecular',
                    'base_task': task, 'observables': ['energy'],
                }, [decision])
                plan = StudyPlan.from_dict(refined['refined_plan'])
                self.assertEqual((plan.cases[0].inputs.get('solver') or {}).get('options', {}), expected)
                self.assertEqual('nroots' in ' '.join(refined['decision_log'][0]['reasons']), not expected)


if __name__ == '__main__':
    unittest.main()
