from __future__ import annotations

import copy
import json
import math
import re
import tempfile
from pathlib import Path
from unittest import mock

from computational_study_agent.executor import run_study
from computational_study_agent.capabilities import default_study_capabilities
from computational_study_agent.planner import build_study_plan
from computational_study_agent.schema import StudyCase, StudyPlan
from computational_study_agent.postprocessing import suggest_plot_specs
from tests.computational_study_agent.support import (
    StudyAgentTestCase,
    disconnected_bond_spec,
    hubbard_dimer_spec,
)
from computational_study_agent.validation import (
    has_errors,
    validate_study_plan,
    validate_study_spec,
    validate_study_workflow,
)
from pyscf_agent.backend.model_hamiltonian.solver import generate_model_hamiltonian_input_script


class StudyPlanningAndValidationTests(StudyAgentTestCase):
    def test_model_solver_operation_takes_precedence_even_if_it_matches_the_model(self):
        case = build_study_plan({
            'name': 'dimer', 'objective': 'change solver', 'system_type': 'model_hamiltonian',
            'base_model_spec': dict(hubbard_dimer_spec(), solver='fci'),
            'base_task': {'solver': 'mp2'},
            'case_design': {'mode': 'cases', 'cases': [{
                'operations': [{'op': 'change_solver', 'solver': 'fci'}],
            }]},
        }).cases[0]
        self.assertEqual(case.request['solver'], 'fci')
        self.assertEqual(case.model_spec['solver'], 'fci')

    def test_molecular_grid_uses_effective_bindings_and_matching_overrides(self):
        design = {'mode': 'grid', 'variables': {'distance': [0.74, 2.0]}}
        spec = {
            'name': 'grid', 'objective': 'stretch', 'system_type': 'molecular',
            'base_task': {'method': 'hf', 'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'},
            'case_design': design,
        }
        with self.assertRaisesRegex(ValueError, 'distance'):
            build_study_plan(spec)
        design['overrides'] = [{'selector': {'distance': 2.0}, 'request_updates': {'atom': 'H 0 0 0; H 0 0 2'}}]
        cases = build_study_plan(spec).cases
        self.assertNotEqual(cases[0].request['atom'], cases[1].request['atom'])
        design['variables']['distance'] = [0.74, 1.0]
        spec['base_task']['atom'] = 'H 0 0 0; H 0 0 $distance'
        design['overrides'][0]['selector'] = {'distance': True}
        with self.assertRaisesRegex(ValueError, 'no planned case has distance=True'):
            build_study_plan(spec)
        design['overrides'][0]['selector'] = {'distance': 1}
        self.assertEqual(build_study_plan(spec).cases[1].request['atom'], 'H 0 0 0; H 0 0 2')
        design.pop('overrides')
        design['template'] = {'request_updates': {'system': {'atom': 'H 0 0 0; H 0 0 1.0'}}}
        with self.assertRaisesRegex(ValueError, 'Unbound grid variables: distance'):
            build_study_plan(spec)
        design['variables']['level'] = ['hf', 'CCSDT']
        design['template']['request_updates'] = {'method': 'hf'}
        for method in ('$level', {'name': '$level'}):
            spec['base_task']['method'] = method
            with self.assertRaisesRegex(ValueError, 'Unbound grid variables: level'):
                build_study_plan(spec)
        for field, values, override in (
            ('method', [{'name': 'hf'}, {'name': 'CCSDT'}], {'method': 'hf'}),
            ('density_fitting', [False, True], {'df': False}),
        ):
            with self.subTest(section=field):
                spec['base_task'] = {'atom': 'H 0 0 0; H 0 0 $distance', 'basis': 'sto-3g', field: '$level'}
                design['variables']['level'] = values
                design['template']['request_updates'] = override
                with self.assertRaisesRegex(ValueError, 'Unbound grid variables: level'):
                    build_study_plan(spec)
        design['template']['request_updates'] = {}
        design['overrides'] = [{'selector': {'distance': 1.0}, 'request_updates': {'df': False}}]
        self.assertEqual([case.inputs['density_fitting']['enabled'] for case in build_study_plan(spec).cases],
                         [False, True, False, False])

    def test_grid_inputs_that_would_change_nothing_are_rejected(self):
        operation = {'op': 'set_global_parameter', 'parameter': 'U', 'value': '$U'}
        model = {
            'system_type': 'model_hamiltonian', 'base_task': {'solver': 'fci'},
            'base_model_spec': {'model': 'hubbard', 'dimension': 1, 'boundary': 'open', 'nelec': [1, 1],
                                'sites': [{'id': i, 'x': float(i), 'y': 0.0, 'epsilon': 0.0, 'U': 4.0} for i in range(2)],
                                'bonds': [{'source': 0, 'target': 1, 't': -1.0, 'V': 0.0}]},
        }
        design = {'mode': 'grid', 'variables': {'U': [2, 4], 'V': [0, 1]}, 'template': {'operations': [operation]}}
        with self.assertRaisesRegex(ValueError, 'Unbound grid variables: V'):
            build_study_plan({**model, 'case_design': design})
        design['template']['operations'].append({**operation, 'parameter': 'V', 'value': '$V'})
        self.assertEqual(len(build_study_plan({**model, 'case_design': design}).cases), 4)
        for selector in ({'u': 2}, {'U': 3}, {'U': [2, 3]}):
            design['overrides'] = [{'selector': selector, 'operations': [{**operation, 'value': 8}]}]
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, 'no planned case has'):
                build_study_plan({**model, 'case_design': design})

    def test_model_grid_checks_final_solver_and_effective_coefficients(self):
        operation = {'op': 'set_global_parameter', 'parameter': 'U', 'value': '$U'}
        template = {'operations': [operation]}
        design = {'mode': 'grid', 'variables': {'solver': ['fci', 'mp2'], 'U': [2, 4]}, 'template': template}
        spec = {'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                'base_task': {'solver': 'fci'}, 'case_design': design}
        template['request_updates'] = {'solver': 'fci'}
        with self.assertRaisesRegex(ValueError, 'Grid solver.*mp2'):
            build_study_plan(spec)
        template['request_updates'] = {'solver': '$solver'}
        template['operations'].append({**operation, 'value': 4})
        with self.assertRaisesRegex(ValueError, 'Grid variable U'):
            build_study_plan(spec)
        # Retaining a different globals entry is insufficient if all sites were overwritten.
        template['operations'][-1] = {'op': 'set_site_parameter', 'parameter': 'U',
                                      'selector': {'kind': 'all'}, 'value': 4}
        with self.assertRaisesRegex(ValueError, 'Grid variable U'):
            build_study_plan(spec)
        # A fixed reference for just one solver leaves the other solver's U scan intact.
        design['overrides'] = [{'selector': {'solver': 'fci'}, 'operations': [template['operations'].pop()]}]
        cases = build_study_plan(spec).cases
        self.assertEqual([(case.request['solver'], case.model_spec['sites'][0]['U']) for case in cases],
                         [('fci', 4), ('fci', 4), ('mp2', 2), ('mp2', 4)])

    def test_invalid_geometry_text_is_reported_before_pyscf_evaluates_it(self):
        spec = {'system_type': 'molecular', 'base_task': {'atom': 'H 0 0 0; H 0 0 $r', 'basis': 'sto-3g', 'method': 'hf'}}
        with mock.patch('builtins.breakpoint') as evaluated:
            for value in ('abc', 'breakpoint()', '1e400'):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'must be numeric.*' + re.escape(value)):
                    build_study_plan({**spec, 'sweep': {'r': [value]}})
        evaluated.assert_not_called()

    def test_model_grid_only_accepts_static_mode_and_preserves_solver(self):
        spec = {
            'name': 'adaptive-model-grid',
            'objective': 'Scan a model grid',
            'system_type': 'model_hamiltonian',
            'study_mode': 'adaptive',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'sweep': {'U': [2, 4]},
            'observables': ['energy'],
        }

        issues = validate_study_spec(spec)

        self.assertTrue(has_errors(issues))
        self.assertIn('unsupported_study_mode', [issue.code for issue in issues])
        with self.assertRaisesRegex(ValueError, 'static scans only'):
            build_study_plan(spec)

        spec['study_mode'] = 'static'
        self.assertFalse(has_errors(validate_study_spec(spec)))
        plan = build_study_plan(spec)

        self.assertEqual(len(plan.cases), 2)
        self.assertTrue(all(case.request['solver'] == 'fci' for case in plan.cases))
        self.assertEqual(plan.observables, ['energy', 'strong_correlation_diagnostics'])
        for case in plan.cases:
            self.assertEqual(case.request['analysis']['outputs'], plan.observables)

    def test_model_inputs_reach_task_validation_from_every_request_layer(self):
        for location in ('base_task', 'template', 'case', 'override'):
            base_task = {'solver': 'fci'}
            template, case, override = {}, {}, {}
            layers = {'base_task': base_task, 'template': template, 'case': case, 'override': override}
            layers[location]['conv_toll'] = 1e-7
            spec = {
                'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                'base_task': base_task, 'case_design': {
                    'mode': 'cases', 'template': {
                        'operations': [{'op': 'set_global_parameter', 'parameter': 'U', 'value': '$point'}],
                        'request_updates': template,
                    },
                    'cases': [{'variables': {'point': 1}, 'request_updates': case}],
                    'overrides': [{'selector': {'point': 1}, 'request_updates': override}],
                },
            }
            with self.subTest(location=location):
                issues = validate_study_workflow(spec)
                self.assertTrue(any(issue.severity == 'error' and 'conv_toll' in issue.message
                                    for issue in issues), issues)

    def test_molecular_grid_preserves_sibling_fields_and_uses_the_last_spelling(self):
        spec = {
            'system_type': 'molecular',
            'base_task': {'method': 'hf', 'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g',
                          'max_cycle': 50, 'runtime': {'conv_tol': 1e-9, 'verbose': 3}},
            'case_design': {
                'variables': {'cycles': [30, 60]},
                'template': {'request_updates': {'runtime': {'max_cycle': '$cycles'}}},
                'overrides': [{'selector': {'cycles': 60}, 'request_updates': {'verbose': 1}}],
            },
        }
        plan = build_study_plan(spec)
        self.assertFalse(validate_study_plan(plan))
        for case, cycles, verbose in zip(plan.cases, (30, 60), (3, 1)):
            runtime = case.prepared_task['task_spec']['runtime']
            self.assertEqual((runtime['max_cycle'], runtime['conv_tol'], runtime['verbose']),
                             (cycles, 1e-9, verbose))
            self.assertNotIn('max_cycle', case.request)
            self.assertEqual(case.inputs['runtime'], {'max_cycle': cycles, 'conv_tol': 1e-9, 'verbose': verbose})
            self.assertEqual(StudyCase.from_dict(case.to_dict()).inputs, case.inputs)
        self.assertNotIn('verbose', plan.cases[1].request['runtime'])
        spec['base_task']['runtime']['max_cycle'] = 80
        with self.assertRaisesRegex(ValueError, 'runtime.max_cycle'):
            build_study_plan(spec)

    def test_molecular_scan_overrides_flat_method_and_density_fitting_options(self):
        task = {
            'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'dft',
            'xc': 'pbe', 'restricted': True, 'df': True, 'auxbasis': 'def2-svp-jkfit',
        }
        plan = build_study_plan({
            'system_type': 'molecular', 'base_task': task,
            'sweep': {'density_fitting': [False, True],
                      'method': [{'name': 'dft', 'xc': 'b3lyp', 'restricted': False}]},
        })
        issues = validate_study_plan(plan)
        self.assertFalse(has_errors(issues), issues)
        tasks = [case.prepared_task['task_spec'] for case in plan.cases]
        self.assertEqual([spec['density_fitting']['enabled'] for spec in tasks], [False, True])
        for case, spec, enabled in zip(plan.cases, tasks, (False, True)):
            self.assertEqual(case.inputs['density_fitting'], {'enabled': enabled, 'auxbasis': 'def2-svp-jkfit'})
            self.assertEqual(StudyCase.from_dict(case.to_dict()).inputs, case.inputs)
            self.assertEqual(spec['method']['xc'].lower(), 'b3lyp')
            self.assertFalse(spec['method']['restricted'])
        disabled = build_study_plan({
            'system_type': 'molecular', 'base_task': {**task, 'df': False},
        }).cases[0]
        self.assertFalse(disabled.inputs['density_fitting']['enabled'])
        from pyscf_agent.backend.parsing import task_spec_from_partial
        self.assertFalse(task_spec_from_partial({**task, 'df': False}).density_fitting.enabled)
        with self.assertRaisesRegex(ValueError, 'density_fitting.enabled'):
            task_spec_from_partial({**task, 'density_fitting': False})
        self.assertEqual(StudyCase.from_dict(disabled.to_dict()).inputs, disabled.inputs)

    def test_model_runtime_updates_preserve_other_options_and_override_shorthand(self):
        plan = build_study_plan({
            'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci', 'conv_tol': 1e-5, 'verbose': 2, 'runtime': {'diis_space': 5}},
            'case_design': {
                'variables': {'cycles': [30, 60]},
                'template': {
                    'operations': [{'op': 'set_global_parameter', 'parameter': 'U', 'value': 1}],
                    'request_updates': {'runtime': {'max_cycle': '$cycles'}},
                },
                'overrides': [{'selector': {'cycles': 60}, 'request_updates': {'runtime': {'conv_tol': 1e-8}}}],
            },
        })
        issues = validate_study_plan(plan)
        self.assertFalse(has_errors(issues), issues)
        for case, cycles, tolerance in zip(plan.cases, (30, 60), (1e-5, 1e-8)):
            runtime = case.prepared_task['task_spec']['runtime']
            self.assertEqual(runtime['max_cycle'], cycles)
            self.assertEqual(runtime['conv_tol'], tolerance)
            self.assertEqual(runtime['verbose'], 2)
            self.assertEqual(runtime['diis_space'], 5)
            self.assertEqual(case.request['analysis']['outputs'], plan.observables)

    def test_model_request_cannot_replace_scanned_model_or_drop_solver_fields(self):
        spec = {'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                'base_task': {'solver': 'fci'}}
        inherited = {**spec, 'base_task': {'method': 'mp2', 'solver': {'options': {}}, 'restricted': True}}
        self.assertFalse(has_errors(validate_study_spec(inherited)))
        plan = build_study_plan(inherited)
        self.assertFalse(has_errors(validate_study_plan(plan)))
        self.assertEqual(plan.cases[0].prepared_task['task_spec']['solver']['name'], 'mp2')
        sweep = build_study_plan({**inherited, 'sweep': {'solver': ['mp2', 'ccsd']}})
        self.assertFalse(has_errors(validate_study_plan(sweep)))
        self.assertTrue(all(case.prepared_task['task_spec']['method']['restricted'] for case in sweep.cases))
        for updates, field in (
            ({'model_hamiltonian': {'spec': hubbard_dimer_spec()}}, 'model_hamiltonian'),
            ({'model_hamiltonian_input_file': 'another.py'}, 'model_hamiltonian_input_file'),
            ({'task_type': 'molecular'}, 'task_type'),
            ({'solver': {'name': 'fci', 'optinos': {'nroots': 2}}}, 'optinos'),
            ({'solver': {'name': 'fci', 'options': []}}, 'options'),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                build_study_plan({**spec, 'base_task': {**spec['base_task'], **updates}})

    def test_model_dmet_solver_options_are_preserved_in_every_case(self):
        solver = {
            'name': 'dmet',
            'options': {
                'impurity_solver': 'block2_dmrg',
                'impurity_solver_options': {'preset': 'balanced'},
                'execution_mode': 'finite_graph',
                'fragment_definition': 'site_count',
                'impurity_size': 1,
                'reference': 'unrestricted',
            },
        }
        spec = {
            'name': 'dmet-grid',
            'objective': 'Compare self-consistent embedding across U',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': solver},
            'sweep': {'U': [2, 4]},
            'observables': ['energy'],
        }

        self.assertFalse(has_errors(validate_study_workflow(spec)))
        plan = build_study_plan(spec)

        self.assertEqual(len(plan.cases), 2)
        self.assertTrue(all(case.request['solver'] == solver for case in plan.cases))
        self.assertIsNot(plan.cases[0].request['solver'], plan.cases[1].request['solver'])

    def test_model_dmet_provider_contract_is_checked_before_execution(self):
        model_spec = hubbard_dimer_spec()
        model_spec['bonds'][0]['V'] = 0.5
        model_spec['bonds'][0]['effective_V'] = 0.5
        invalid_solver = {
            'name': 'dmet',
            'options': {
                'execution_mode': 'translational',
                'fragment_definition': 'primitive_cell',
            },
        }
        invalid_spec = {
            'name': 'invalid-translated-dmet',
            'objective': 'Reject an incompatible translated DMET plan',
            'system_type': 'model_hamiltonian',
            'base_model_spec': model_spec,
            'base_task': {'solver': invalid_solver},
            'sweep': {'U': [2, 4]},
            'observables': ['energy'],
        }

        issues = validate_study_workflow(invalid_spec)

        self.assertTrue(has_errors(issues))
        dmet_issues = [issue for issue in issues if issue.code == 'invalid_dmet_case_request']
        self.assertEqual(len(dmet_issues), 1)
        self.assertIn('supported_intersite_interaction', dmet_issues[0].message)
        self.assertIn('Affects all 2 planned cases', dmet_issues[0].message)

        valid_spec = dict(invalid_spec)
        valid_spec['base_task'] = {
            'solver': {
                'name': 'dmet',
                'options': {
                    'execution_mode': 'finite_graph',
                    'fragment_definition': 'site_count',
                    'impurity_size': 1,
                },
            },
        }
        self.assertFalse(has_errors(validate_study_workflow(valid_spec)))

    def test_builds_molecular_method_comparison_plan(self):
        task = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'outputs': ['energy'],
                'method': 'hf', 'xc': 'pbe', 'restricted': True}
        spec = {'name': 'h2-methods', 'objective': 'compare_methods', 'system_type': 'molecular',
                'base_task': task, 'observables': ['energy']}
        methods = ['hf', 'mp2', 'DFT']
        for key, scan in (
            ('sweep', {'method': list(methods)}),
            ('case_design', {'mode': 'grid', 'variables': {'method_name': list(methods)},
                             'template': {'request_updates': {'method': '$method_name'}}}),
        ):
            with self.subTest(scan=key):
                plan = build_study_plan({**spec, key: scan})
                self.assertEqual(plan.system_type, 'molecular')
                self.assertEqual([case.request['method'] for case in plan.cases], ['hf', 'mp2', 'dft'])
                issues = validate_study_plan(plan)
                self.assertFalse(has_errors(issues), issues)
                dft = plan.cases[-1].prepared_task['task_spec']['method']
                self.assertEqual(dft, {'name': 'dft', 'xc': 'pbe', 'restricted': True})

                snapshot = plan.capability_snapshot
                self.assertIn('molecular_methods', snapshot)
                self.assertIn('platform_catalog', snapshot)
                model_capabilities = {
                    item['local_id']: item['contract']
                    for item in snapshot['platform_catalog']['registry']['entries']
                    if item['namespace'] == 'model_hamiltonian.model'
                }
                self.assertEqual(model_capabilities['holstein_hubbard']['status'], 'design_only')
                self.assertNotIn('holstein_hubbard', snapshot['model_hamiltonian_models'])

    def test_rejects_unsupported_model_parameter(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported model Hamiltonian sweep parameter'):
            build_study_plan({
                'name': 'bad-model-sweep',
                'objective': 'sweep',
                'system_type': 'model_hamiltonian',
                'base_model_spec': hubbard_dimer_spec(),
                'sweep': {'J': [0.1, 0.2]},
            })

    def test_model_case_design_can_place_site_defects(self):
        spec = {
            'name': 'dimer-site-defects',
            'objective': 'Compare local site defects',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'case_design': {
                'mode': 'grid',
                'variables': {
                    'defect_site': [0, 1],
                    'defect_strength': [-0.5, 0.5],
                },
                'template': {
                    'operations': [
                        {
                            'op': 'add_site_defect',
                            'site': '$defect_site',
                            'epsilon_shift': '$defect_strength',
                        }
                    ]
                },
            },
            'observables': ['energy'],
        }
        self.assertFalse(has_errors(validate_study_workflow(spec)))
        plan = build_study_plan(spec)

        self.assertEqual(len(plan.cases), 4)
        first_case = plan.cases[0]
        self.assertEqual(first_case.variables, {'defect_site': 0, 'defect_strength': -0.5})
        self.assertEqual(first_case.operations[0]['site'], 0)
        self.assertEqual(first_case.operations[0]['epsilon_shift'], -0.5)
        self.assertEqual(first_case.model_spec['sites'][0]['epsilon'], -0.5)
        self.assertEqual(first_case.model_spec['sites'][1]['epsilon'], 0)
        last_case = plan.cases[-1]
        self.assertEqual(last_case.model_spec['sites'][0]['epsilon'], 0)
        self.assertEqual(last_case.model_spec['sites'][1]['epsilon'], 0.5)
        self.assertIn('model_hamiltonian_operations', plan.capability_snapshot)

    def test_model_case_design_supports_selectors_and_request_updates(self):
        plan = build_study_plan({
            'name': 'dimer-boundary-defect',
            'objective': 'Apply a defect to all boundary sites and compare solvers',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'case_design': {
                'mode': 'cases',
                'template': {
                    'operations': [
                        {
                            'op': 'set_site_parameter',
                            'selector': {'kind': 'boundary_sites'},
                            'parameter': 'U',
                            'value': '$u_value',
                        },
                        {
                            'op': 'change_nelec',
                            'nelec': '$nelec',
                        },
                    ],
                    'request_updates': {
                        'solver': '$solver',
                    },
                },
                'cases': [
                    {'variables': {'u_value': 2.0, 'nelec': [1, 0], 'solver': 'fci'}},
                    {'variables': {'u_value': 3.0, 'nelec': [1, 1], 'solver': 'mp2'}},
                ],
            },
            'observables': ['energy'],
        })

        self.assertEqual(len(plan.cases), 2)
        self.assertEqual([site['U'] for site in plan.cases[0].model_spec['sites']], [2.0, 2.0])
        self.assertEqual(plan.cases[0].model_spec['nelec'], [1, 0])
        self.assertEqual(plan.cases[0].request['solver'], 'fci')
        self.assertEqual([site['U'] for site in plan.cases[1].model_spec['sites']], [3.0, 3.0])
        self.assertEqual(plan.cases[1].request['solver'], 'mp2')

    def test_model_case_design_with_input_file_inherits_unswept_model_defaults(self):
        script = generate_model_hamiltonian_input_script(hubbard_dimer_spec())
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / 'pyscf_model_hamiltonian_input.py'
            input_path.write_text(script, encoding='utf-8')
            plan = build_study_plan({
                'name': 'dimer-u-t-grid',
                'objective': 'Sweep U and t while inheriting the builder model',
                'system_type': 'model_hamiltonian',
                'base_model_input_file': str(input_path),
                'base_model_spec': {'model': 'hubbard'},
                'base_task': {'solver': 'mp2'},
                'case_design': {
                    'mode': 'grid',
                    'variables': {
                        'U_value': [0, 4],
                        't_value': [-2, -1],
                    },
                    'template': {
                        'operations': [
                            {
                                'op': 'set_site_parameter',
                                'selector': {'kind': 'all'},
                                'parameter': 'U',
                                'value': '$U_value',
                            },
                            {
                                'op': 'set_bond_parameter',
                                'selector': {'kind': 'all'},
                                'parameter': 't',
                                'value': '$t_value',
                            },
                        ],
                    },
                },
                'observables': ['energy'],
            })

        self.assertEqual(len(plan.cases), 4)
        first_case = plan.cases[0]
        self.assertEqual(first_case.model_spec['nelec'], [1, 1])
        self.assertEqual(len(first_case.model_spec['sites']), 2)
        self.assertEqual(len(first_case.model_spec['bonds']), 1)
        self.assertEqual([site['U'] for site in first_case.model_spec['sites']], [0, 0])
        self.assertEqual(first_case.model_spec['bonds'][0]['t'], -2)
        self.assertEqual(first_case.request['solver'], 'mp2')

    def test_electron_count_scans_normalize_spin_sectors(self):
        counts = [1, 2, 3, 4]
        for key, scan in (
            ('sweep', {'nelec': counts}),
            ('case_design', {'mode': 'grid', 'variables': {'N': counts},
                             'template': {'operations': [{'op': 'change_nelec', 'nelec': '$N'}]}}),
        ):
            with self.subTest(scan=key):
                plan = build_study_plan({
                    'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'fci'}, 'observables': ['energy'], key: scan,
                })
                self.assertEqual([c.model_spec['nelec'] for c in plan.cases], [[1, 0], [1, 1], [2, 1], [2, 2]])
                self.assertEqual([c.model_spec['spin_multiplicity'] for c in plan.cases], [2, 1, 2, 1])

    def test_molecular_observable_groups_reach_tasks_and_results(self):
        task = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'fci'}
        spec = {'system_type': 'molecular', 'base_task': task,
                'observables': ['energy', 'homo_lumo', 'excited_states', 'reference_energy']}
        for extra in ({}, {'outputs': ['dipole']}, {'analysis': {'outputs': ['energy', 'dipole']}}):
            plan = build_study_plan({**spec, 'base_task': {**task, **extra}})
            self.assertFalse(validate_study_plan(plan))
            outputs = plan.cases[0].prepared_task['task_spec']['analysis']['outputs']
            self.assertCountEqual(outputs, ['energy', 'dipole', 'homo_lumo', 'excited_states'])
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study({**spec, 'observables': [*spec['observables'], 'dipole']}, work_dir=tmpdir)
        row = report.comparison_table[0]
        self.assertEqual(row['computed_root_count'], 2)
        self.assertEqual(len(row['excited_states']['excitation_energies']), 2)
        self.assertEqual(row['first_excitation_energy'], str(row['excited_states']['excitation_energies'][1]) + ' Ha')
        self.assertEqual(row['dipole_source'], 'scf_reference_1rdm')
        self.assertEqual(row['frontier_orbitals']['selected_channel'], 'restricted')
        self.assertEqual(row['gap'], str(row['homo_lumo']['gap']) + ' Ha')
        self.assertNotIn('missing_observables', row)

        # A case reports what its solver supports. An observable no case supports stays an error.
        mixed = {**spec, 'observables': ['energy', 'excited_states'], 'sweep': {'method': ['hf', 'fci']}}
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study(mixed, work_dir=tmpdir)
        self.assertEqual([row['status'] for row in report.comparison_table], ['succeeded'] * 2)
        self.assertEqual([list(row.get('missing_observables', {})) for row in report.comparison_table],
                         [['excited_states'], []])
        self.assertIn('Not applicable', report.comparison_table[0]['missing_observables']['excited_states'])
        self.assertTrue(has_errors(validate_study_plan(build_study_plan({**mixed, 'sweep': {'method': ['hf', 'mp2']}}))))

        model = {'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                 'sweep': {'solver': ['mp2', 'fci']},
                 'observables': [*mixed['observables'], 'reference_energy', 'energy_level_count']}
        plan = build_study_plan(model)
        self.assertFalse(validate_study_plan(plan))
        for index, case in enumerate(plan.cases):
            outputs = case.prepared_task['task_spec']['analysis']['outputs']
            self.assertNotIn('reference_energy', outputs)
            self.assertEqual('excited_states' in outputs, bool(index))
            self.assertEqual('energy_level_count' in outputs, bool(index))
        impossible = build_study_plan({**model, 'observables': ['energy', 'entanglement_diagnostics']})
        self.assertIn('unsupported_model_solver_output', {issue.code for issue in validate_study_plan(impossible)})
        with tempfile.TemporaryDirectory() as tmpdir:
            mp2, row = run_study(plan, work_dir=tmpdir).comparison_table
        self.assertIn('Not applicable', mp2['missing_observables']['excited_states'])
        self.assertEqual(len(row['excited_states']['state_energies']), 2)
        self.assertIn('first_excitation_energy', row)
        self.assertTrue(row['reference_converged'])
        self.assertEqual(row['correlation_reference'], 'uhf')
        self.assertNotIn('missing_observables', row)

        # Task extras may be replaced, but the comparison must survive both spellings.
        design = {'mode': 'cases', 'template': {'operations': [
            {'op': 'set_global_parameter', 'parameter': 'U', 'value': 4},
        ]}, 'cases': [{'request_updates': patch} for patch in (
            {'outputs': ['energy']}, {'analysis': {'outputs': ['energy']}},
        )]}
        model.pop('sweep')
        model.update(case_design=design, observables=mixed['observables'],
                     base_task={'solver': 'fci', 'outputs': ['energy_level_count']})
        plan = build_study_plan(model)
        self.assertFalse(validate_study_plan(plan))
        for case in plan.cases:
            self.assertEqual(case.inputs['analysis']['outputs'], ['energy', 'excited_states'])
        rejected = build_study_plan({**model, 'base_task': {'solver': 'mp2'}})
        self.assertIn('model_roots_require_eigensolver', {issue.code for issue in validate_study_plan(rejected)})

    def test_explicit_and_derived_diagnostics_reach_the_backend(self):
        for observables in (
            ['energy', 'strong_correlation_diagnostics'],
            ['energy', 'mean_double_occupancy'],
            ['energy', 'mean_double_occupancy', 'strong_correlation_diagnostics', 'mean_double_occupancy'],
        ):
            with self.subTest(observables=observables):
                spec = {
                    'name': 'double-occupancy-request',
                    'objective': 'Request the derived double-occupancy metric',
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'fci', 'outputs': ['energy']},
                    'observables': observables,
                }
                issues = validate_study_workflow(spec)
                self.assertFalse(has_errors(issues), issues)
                plan = build_study_plan(spec)
                expected = ['energy', 'strong_correlation_diagnostics']
                self.assertEqual(plan.observables, expected)
                self.assertTrue(plan.cost_estimate['cases'][0]['full_diagonalization'])
                self.assertEqual(plan.cases[0].request['analysis']['outputs'], expected)
                self.assertEqual(spec['observables'], observables)
        capabilities = default_study_capabilities()
        self.assertIn('mean_double_occupancy', capabilities.model_hamiltonian_observables)
        self.assertFalse(capabilities.supports_model_observable('mean_double_occupancy_typo'))
        self.assertFalse(capabilities.supports_model_observable('double_occupancy'))
        self.assertFalse(capabilities.supports_molecular_observable('mean_double_occupancy'))

    def test_dimer_diagnostics_and_analytic_double_occupancy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study({
                'name': 'double-occupancy-dimer',
                'objective': 'Verify requested mean double occupancy against the exact dimer',
                'system_type': 'model_hamiltonian',
                'base_model_spec': hubbard_dimer_spec(),
                'base_task': {'solver': 'fci'},
                'observables': ['energy', 'mean_double_occupancy'],
            }, work_dir=tmpdir, locale='en')
            self.assertEqual(report.status, 'succeeded')
            self.assertEqual(len(report.comparison_table), 1)
            row = report.comparison_table[0]
            # Half-filled Hubbard dimer, U=4 and |t|=1: (dE/dU)/2.
            expected = (1.0 - 4.0 / math.sqrt(4.0 ** 2 + 16.0)) / 4.0
            self.assertAlmostEqual(row['mean_double_occupancy'], expected, places=8)
            self.assertTrue(str(row['energy']).endswith(' a.u.'))
            diagnostics = row['strong_correlation_diagnostics']
            self.assertEqual(diagnostics['kind'], 'strong_correlation_diagnostics')
            self.assertIn(diagnostics['level'], ('weak', 'moderate', 'strong'))
            for key in ('gap', 'density', 'double_occupancy', 'spin_correlation', 'charge_correlation', 'natural_occupations'):
                self.assertTrue(diagnostics['internal_quantities'][key])
            self.assertFalse(diagnostics['internal_quantities']['mean_field_gap'])
            self.assertFalse(diagnostics['internal_quantities']['max_double_excitation_amplitude'])
            diagnostic_names = {item['name'] for item in diagnostics['diagnostics']}
            self.assertIn('natural_orbital_occupations', diagnostic_names)
            self.assertIn('many_body_gap', diagnostic_names)
            self.assertIn('double_occupancy_suppression', diagnostic_names)
            self.assertIn('nearest_neighbor_spin_correlation', diagnostic_names)
            self.assertIn('nearest_neighbor_charge_correlation', diagnostic_names)
            self.assertTrue(str(row['gap']).endswith(' a.u.'))
            self.assertNotIn('correlation_energy', row)
            self.assertIn('natural_occupation_fractionality', row)
            for metric in ('mean_double_occupancy', 'nearest_neighbor_spin_correlation',
                           'nearest_neighbor_charge_correlation'):
                self.assertIsInstance(row[metric], (int, float))
            artifact_kinds = {item['kind'] for item in report.artifacts}
            for quantity in ('density', 'double_occupancy', 'spin_correlation', 'charge_correlation'):
                self.assertNotIn(quantity, row)
                self.assertNotIn('observable-' + quantity, artifact_kinds)

    def test_model_bond_operation_targets_only_the_selected_site_pair(self):
        operation = {'op': 'set_bond_parameter', 'parameter': 'V'}
        grid = {
            'mode': 'grid', 'variables': {'v_value': [1, 3]},
            'template': {'operations': [{
                **operation, 'selector': {'kind': 'site_pair', 'sites': [2, 4]}, 'value': '$v_value',
            }]},
        }
        explicit = {
            'mode': 'cases',
            'cases': [{'operations': [{**operation, 'source': 2, 'target': 4, 'value': 2}]}],
        }
        for design, expected in ((grid, [1, 3]), (explicit, [2])):
            with self.subTest(mode=design['mode']):
                plan = build_study_plan({
                    'system_type': 'model_hamiltonian', 'base_model_spec': disconnected_bond_spec(),
                    'base_task': {'solver': 'fci'}, 'case_design': design, 'observables': ['energy'],
                })
                self.assertEqual(len(plan.cases), len(expected))
                for case, value in zip(plan.cases, expected):
                    untouched, selected = case.model_spec['bonds'][:2]
                    self.assertEqual(untouched['V'], 0)
                    self.assertEqual(selected['V'], value)
                    self.assertEqual(selected['effective_V'], value)

    def test_model_case_design_explicit_cases_can_define_operations(self):
        plan = build_study_plan({
            'name': 'explicit-model-cases',
            'objective': 'Use explicit operation lists for non-grid model cases',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'case_design': {
                'mode': 'cases',
                'template': {
                    'operations': [
                        {
                            'op': 'set_global_parameter',
                            'parameter': 'U',
                            'value': '$u_value',
                        }
                    ],
                },
                'cases': [
                    {
                        'label': 'left attractive defect',
                        'variables': {'u_value': 2.0},
                        'operations': [
                            {
                                'op': 'add_site_defect',
                                'site': 0,
                                'epsilon_shift': -1.0,
                            }
                        ],
                    },
                    {
                        'label': 'weakened bond',
                        'variables': {'u_value': 4.0},
                        'operations': [
                            {
                                'op': 'set_bond_parameter',
                                'bond': [0, 1],
                                'parameter': 't',
                                'value': -0.5,
                            }
                        ],
                    },
                ],
            },
            'observables': ['energy'],
        })

        self.assertEqual(len(plan.cases), 2)
        self.assertEqual(plan.cases[0].label, 'left attractive defect')
        self.assertEqual(plan.cases[0].model_spec['sites'][0]['U'], 2.0)
        self.assertEqual(plan.cases[0].model_spec['sites'][0]['epsilon'], -1.0)
        self.assertEqual(plan.cases[1].label, 'weakened bond')
        self.assertEqual(plan.cases[1].model_spec['sites'][0]['U'], 4.0)
        self.assertEqual(plan.cases[1].model_spec['bonds'][0]['t'], -0.5)
        self.assertEqual(plan.cases[1].model_spec['bonds'][0]['effective_t'], -0.5)

    def test_planner_canonicalizes_method_aliases_before_costing(self):
        plan = build_study_plan({
            'name': 'h2-ccsd-t-alias',
            'objective': 'normalize method aliases',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'CCSD(T)',
            },
            'observables': ['energy'],
        })

        self.assertEqual(plan.cases[0].request['method'], 'ccsd_t')
        self.assertEqual(plan.cost_estimate['cases'][0]['method'], 'ccsd_t')

        model_plan = build_study_plan({
            'name': 'dimer-ccsd-t-alias',
            'objective': 'normalize solver aliases',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'CCSD(T)'},
            'observables': ['energy'],
        })
        self.assertEqual(model_plan.cases[0].request['solver'], 'ccsd_t')
        self.assertEqual(model_plan.cost_estimate['cases'][0]['method'], 'ccsd_t')
        for planned, field in ((plan, 'method.name'), (model_plan, 'solver.name')):
            self.assertEqual(StudyPlan.from_dict(planned.to_dict()).input_resolutions, [{
                'field': field, 'supplied': 'CCSD(T)', 'resolved': 'ccsd_t', 'case_ids': ['case-0001'],
            }])

        scan = build_study_plan({
            'system_type': 'molecular',
            'base_task': {'atom': 'He 0 0 0', 'basis': 'sto-3g', 'method': 'Hartree-Fock', 'xc': 'pbe'},
            'case_design': {
                'mode': 'grid', 'variables': {'level': ['hf', 'Kohn-Sham'], 'cycles': [10, 20]},
                'template': {'request_updates': {'method': {'name': '$level'}, 'max_cycle': '$cycles'}},
            },
        })
        self.assertEqual(scan.input_resolutions, [{
            'field': 'method.name', 'supplied': 'Kohn-Sham', 'resolved': 'dft',
            'case_ids': [c.case_id for c in scan.cases if c.inputs['method']['name'] == 'dft'],
        }])
        self.assertEqual(scan.to_dict()['input_resolutions'], scan.input_resolutions)
        scan.cases = [c for c in scan.cases if c.inputs['method']['name'] == 'hf']
        self.assertNotIn('input_resolutions', scan.to_dict())

    def test_static_cas_contract_is_preflight_validated(self):
        base_spec = {
            'name': 'h2-casscf-contract',
            'objective': 'validate CAS request contract',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
            },
            'observables': ['energy'],
        }
        issues = validate_study_workflow(base_spec)
        codes = {issue.code for issue in issues}
        self.assertTrue({
            'missing_active_space_ncas',
            'missing_active_space_nelecas',
            'active_space_not_approved',
        }.issubset(codes))

        valid_spec = dict(base_spec)
        valid_spec['base_task'] = dict(base_spec['base_task'])
        valid_spec['base_task']['active_space'] = {
            'ncas': 2,
            'nelecas': 2,
            'approved': True,
        }
        self.assertFalse(has_errors(validate_study_workflow(valid_spec)))

        # A new orbital selection must not inherit approval or parts of the old one.
        reviewed = {'ncas': 2, 'nelecas': 2, 'approved': True}
        old = dict(reviewed, orbital_indices=[3, 8], avas_targets=['N 2p'], avas_threshold=0.3)
        nitrogen = {'method': 'casci', 'atom': 'N 0 0 0; N 0 0 1.1', 'basis': 'sto-3g', 'active_space': old}
        unreviewed = {'ncas': 6, 'nelecas': 6}
        scan = build_study_plan({
            'system_type': 'molecular', 'base_task': nitrogen,
            'sweep': {'active_space': [unreviewed, reviewed, {'approved': False}]},
        })
        self.assertIn('active_space_not_approved', {issue.code for issue in validate_study_plan(scan)})
        for case, expected in zip(scan.cases, (unreviewed, reviewed, dict(old, approved=False))):
            self.assertEqual(case.inputs['active_space'], expected)
            self.assertEqual(StudyCase.from_dict(case.to_dict()).inputs['active_space'], expected)
        design = {'mode': 'cases', 'cases': [{'request_updates': unreviewed}]}
        flat_case = build_study_plan({'base_task': nitrogen, 'case_design': design}).cases[0]
        self.assertEqual(flat_case.inputs['active_space'], dict(unreviewed, enabled=True))
        from computational_study_agent.retry import RetryAction, compile_retry, retry_edits
        original = build_study_plan({'base_task': nitrogen})
        case_id = original.cases[0].case_id
        edits = {'active_space.' + key: value for key, value in reviewed.items()}
        for patch in (edits, dict(reversed(edits.items()))):
            action = RetryAction(original.study_id, [case_id], {case_id: patch}, 'review')
            retry, _, _ = compile_retry(original, action)
            self.assertEqual(retry.cases[0].inputs['active_space'], reviewed)
            self.assertEqual(retry_edits(nitrogen, {**nitrogen, 'active_space': reviewed}), {'active_space': reviewed})

        flat = {**base_spec['base_task'], 'method': 'casci', 'ncas': 2, 'nelecas': 2,
                'active_space_approved': True, 'orbital_indices': [0, 1]}
        plan = build_study_plan({**base_spec, 'base_task': flat})
        self.assertFalse(validate_study_plan(plan))
        active = plan.cases[0].prepared_task['task_spec']['active_space']
        self.assertEqual((active['ncas'], active['nelecas'], active['approved']), (2, 2, True))
        self.assertNotIn('active_space', plan.cases[0].request)
        inputs = plan.cases[0].inputs
        self.assertEqual(inputs['active_space'], {
            'enabled': True, 'ncas': 2, 'nelecas': 2, 'approved': True, 'orbital_indices': [0, 1],
        })
        self.assertNotIn('active_space_approved', inputs)
        self.assertNotIn('ncas', inputs)
        mixed = build_study_plan({
            **base_spec, 'base_task': {**flat, 'sc_nevpt2': True, 'sc_nevpt2_root': 0},
            'sweep': {'active_space': [{'approved': 'false'}],
                      'post_cas': [{'sc_nevpt2': {'density_fit': False}}]},
        }).cases[0]
        self.assertIs(mixed.inputs['active_space']['approved'], False)
        self.assertEqual(mixed.inputs['post_cas']['sc_nevpt2'], {'enabled': True, 'root': 0, 'density_fit': False})
        self.assertEqual(StudyCase.from_dict(mixed.to_dict()).inputs, mixed.inputs)
        dmrg = build_study_plan({**base_spec, 'base_task': dict(flat, active_space_solver='block2')})
        self.assertEqual(dmrg.input_resolutions, [{
            'field': 'active_space_solver', 'supplied': 'block2', 'resolved': 'block2_dmrg', 'case_ids': ['case-0001'],
        }])
        # All provider spellings must agree before routing, costing and validation.
        providers = [
            {'solver': 'fci'},
            {'solver': 'block2'},
            {'active_space_solver': 'block2', 'solver': {'options': {}}},
            {'active_space_solver': 'dmrg', 'solver': {'options': {'sweeps': 8}}},
        ]
        scan = build_study_plan({
            **base_spec, 'base_task': flat, 'observables': ['energy', 'entanglement_diagnostics'],
            'case_design': {'mode': 'cases', 'cases': [{'request_updates': item} for item in providers]},
        })
        self.assertFalse(validate_study_plan(scan))
        for index, case in enumerate(scan.cases):
            task = case.prepared_task['task_spec']
            self.assertEqual(task['solver']['name'], 'block2_dmrg' if index else 'fci')
            self.assertEqual('entanglement_diagnostics' in task['analysis']['outputs'], bool(index))
        self.assertEqual(scan.cases[-1].prepared_task['task_spec']['solver']['options']['sweeps'], 8)
        for conflict in (
            {'solver': 'fci'},
            {'solver': {'options': {'sweeps': 8}}, 'active_space_solver_options': {'sweeps': 12}},
        ):
            task = dict(flat, active_space_solver='block2', **conflict)
            issues = validate_study_workflow({**base_spec, 'base_task': task})
            self.assertIn('Conflicting active-space solver', issues[0].message)
        flat.update(active_space_solver='block2', active_space_solver_options=[])
        issues = validate_study_workflow({**base_spec, 'base_task': flat})
        self.assertEqual([issue.code for issue in issues], ['invalid_task_input'])
        self.assertIn('active_space_solver_options', issues[0].message)

    def test_a_later_layer_changes_the_cas_solver_in_every_spelling(self):
        from computational_study_agent.retry import RetryAction, compile_retry, retry_edits

        base = {'atom': 'N 0 0 0; N 0 0 1.4', 'basis': 'sto-3g', 'method': 'casscf',
                'active_space': {'ncas': 6, 'nelecas': 6, 'approved': True}}
        options = {'nroots': 2}
        study = {'name': 'cas-solver', 'objective': 'compare CAS solvers', 'system_type': 'molecular',
                 'observables': ['energy']}
        for task in (
            {**base, 'solver': {'name': 'fci', 'options': options}},
            {**base, 'active_space_solver': 'fci', 'active_space_solver_options': options},
            {**base, 'active_space': {**base['active_space'], 'target_solver': 'fci', 'target_solver_options': options}},
        ):
            with self.subTest(task=task):
                from pyscf_agent.backend.parsing import task_spec_from_partial

                scan = build_study_plan({**study, 'base_task': task, 'sweep': {'solver': ['fci', 'block2']}})
                self.assertFalse(validate_study_plan(scan))
                self.assertEqual([case.prepared_task['task_spec']['solver']['name'] for case in scan.cases],
                                 ['fci', 'block2_dmrg'])
                self.assertEqual([case.inputs['solver']['options'] for case in scan.cases], [options, options])
                self.assertEqual([(item['field'], item['supplied']) for item in scan.input_resolutions],
                                 [('solver.name', 'block2')])
                dmrg = copy.deepcopy(task)
                if 'solver' in dmrg:
                    dmrg['solver']['name'] = 'block2'
                elif 'active_space_solver' in dmrg:
                    dmrg['active_space_solver'] = 'block2'
                else:
                    dmrg['active_space']['target_solver'] = 'block2'
                self.assertEqual(task_spec_from_partial(dmrg).solver.name, 'block2_dmrg')
                patched = build_study_plan({**study, 'base_task': dmrg, 'case_design': {
                    'mode': 'cases', 'cases': [{'request_updates': {'solver': {'options': {'nroots': 3}}}}],
                }})
                self.assertEqual(patched.cases[0].inputs['solver'], {'name': 'block2_dmrg', 'options': {'nroots': 3}})
                plan = build_study_plan({**study, 'base_task': task})
                overrides = {'solver.options.nroots': 3}
                for _replay in range(2):
                    retry = compile_retry(plan, RetryAction.from_dict({
                        'study_id': 'study', 'case_ids': ['case-0001'], 'case_overrides': {'case-0001': overrides},
                    }))[0]
                    self.assertFalse(validate_study_plan(retry))
                    self.assertEqual(retry.cases[0].prepared_task['task_spec']['solver']['options'], {'nroots': 3})
                    self.assertTrue(retry.cases[0].inputs['active_space']['approved'])
                    overrides = retry_edits(plan.cases[0].request, retry.cases[0].request)
                action = RetryAction('study', ['case-0001'], {'case-0001': {
                    'active_space.target_solver_options.nroots': 3,
                }})
                edited = compile_retry(plan, action)[0].cases[0].inputs
                self.assertEqual(edited['active_space'], plan.cases[0].inputs['active_space'])
                self.assertEqual(edited['solver']['options']['nroots'], 3)

        for pair in (
            {'solver': 'fci', 'active_space_solver': 'block2'},
            {'solver.options.nroots': 2, 'active_space.target_solver_options.nroots': 3},
            {'solver.options.bond_dimensions': [10], 'active_space_solver_options.bond_dimensions': [20]},
        ):
            for patch in (pair, dict(reversed(pair.items()))):
                action = RetryAction.from_dict({'study_id': 'study', 'case_ids': ['case-0001'],
                                                'case_overrides': {'case-0001': patch}})
                with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, 'Conflicting active-space solver'):
                    compile_retry(plan, action)
        case = patched.cases[0]
        case.request['solver']['options']['energy_tolerance'] = 1e-7
        retried = compile_retry(patched, RetryAction('study', [case.case_id], {}))[0]
        self.assertEqual(retried.cases[0].inputs['solver']['options']['energy_tolerance'], 1e-7)

    def test_sc_nevpt2_preflight_rejects_unrestricted_cas(self):
        issues = validate_study_workflow({
            'name': 'h2-unrestricted-nevpt2',
            'objective': 'validate post-CAS reference contract',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'restricted': False,
                'active_space': {'ncas': 2, 'nelecas': 2, 'approved': True},
                'post_cas': {'sc_nevpt2': {'enabled': True, 'root': 0}},
            },
            'observables': ['energy'],
        })

        self.assertIn('sc_nevpt2_reference_not_supported', {issue.code for issue in issues})

    def test_validation_reports_invalid_operations_before_planning(self):
        for operation, code in (
            ({'op': 'invent_new_physics', 'site': '$site_id'}, 'unsupported_model_operation'),
            ({'op': 'add_site_defect', 'epsilon_shift': -0.5}, 'missing_site_selector'),
        ):
            with self.subTest(code=code):
                issues = validate_study_spec({
                    'name': 'bad-operation', 'objective': 'Reject an invalid operation',
                    'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                    'case_design': {'mode': 'grid', 'variables': {'site_id': [0]},
                                    'template': {'operations': [operation]}},
                })
                self.assertTrue(has_errors(issues))
                self.assertIn(code, {issue.code for issue in issues})

    def test_validation_uses_registry_for_model_observables(self):
        spec = {
            'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
        }
        valid = dict(spec, observables=['energy', 'strong_correlation_diagnostics'])
        self.assertFalse(has_errors(validate_study_spec(valid)))
        for observable in ('structure_factor', 'density'):
            with self.subTest(observable=observable):
                issues = validate_study_spec(dict(spec, observables=['energy', observable]))
                self.assertTrue(has_errors(issues))
                self.assertIn('unsupported_model_observable', {issue.code for issue in issues})

    def test_validation_reports_invalid_expanded_plan(self):
        plan = build_study_plan({
            'name': 'bad-expanded-plan',
            'objective': 'Generate a plan and then corrupt it',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'sweep': {'U': [2]},
        })
        plan.cases[0].request['solver'] = 'made-up-solver'

        issues = validate_study_plan(plan)

        self.assertTrue(has_errors(issues))
        self.assertTrue(any(issue.code == 'unsupported_model_solver' for issue in issues))

    def test_case_design_override_changes_only_selected_grid_case(self):
        plan = build_study_plan({
            'name': 'h2-case-method-override',
            'objective': 'Change one point without replacing the scan',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'mp2',
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_factor': [1.0, 1.6, 2.0]},
                'template': {
                    'request_updates': {
                        'atom': 'H 0 0 0; H 0 0 $(bond_factor * 0.74)',
                    },
                },
                'overrides': [{
                    'selector': {'bond_factor': 1.6},
                    'request_updates': {'method': 'ccsd', 'xc': None},
                }],
            },
            'observables': ['energy'],
        })

        self.assertEqual([case.request['method'] for case in plan.cases], ['mp2', 'ccsd', 'mp2'])
        self.assertEqual([case.variables['bond_factor'] for case in plan.cases], [1.0, 1.6, 2.0])

    def test_molecular_case_design_interpolates_atom_coordinates(self):
        plan = build_study_plan({
            'name': 'h2-bond-interpolation',
            'objective': 'Scan H2 bond length',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'outputs': ['energy'],
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_length': [0.74, 1.20]},
                'template': {
                    'request_updates': {'atom': 'H 0 0 0; H 0 0 $bond_length'},
                },
            },
            'observables': ['energy'],
        })

        self.assertEqual(len(plan.cases), 2)
        self.assertEqual(plan.cases[0].request['atom'], 'H 0 0 0; H 0 0 0.74')
        self.assertEqual(plan.cases[1].request['atom'], 'H 0 0 0; H 0 0 1.2')
        self.assertNotIn('$bond_length', plan.cases[0].request['atom'])

    def test_molecular_study_outputs_final_energy_for_dissociation_plots(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study({
                'name': 'h2-dissociation-energy',
                'objective': 'plot H2 dissociation energy',
                'system_type': 'molecular',
                'base_task': {
                    'atom': 'H 0 0 0; H 0 0 0.74',
                    'basis': 'sto-3g',
                    'method': 'hf',
                },
                'case_design': {
                    'mode': 'cases',
                    'cases': [
                        {
                            'label': 'R=0.74',
                            'variables': {'bond': 0.74},
                            'request_updates': {'atom': 'H 0 0 0; H 0 0 0.74'},
                        },
                        {
                            'label': 'R=1.20',
                            'variables': {'bond': 1.20},
                            'request_updates': {'atom': 'H 0 0 0; H 0 0 1.20'},
                        },
                    ],
                },
                'observables': ['energy'],
            }, work_dir=tmpdir, locale='en')

        self.assertEqual(report.status, 'succeeded')
        self.assertTrue(all('final_energy' in row for row in report.comparison_table))
        self.assertTrue(all(str(row['final_energy']).endswith(' Ha') for row in report.comparison_table))
        specs = suggest_plot_specs(report)
        self.assertTrue(specs)
        self.assertEqual(specs[0]['x'], 'bond')
        self.assertEqual(specs[0]['y'], 'final_energy')
        self.assertEqual(specs[0]['xlabel'], 'Bond length')
        self.assertEqual(specs[0]['units']['bond'], 'Angstrom')

    def test_runs_model_hamiltonian_u_sweep(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_study({
                'name': 'dimer-u-sweep',
                'objective': 'sweep_U',
                'system_type': 'model_hamiltonian',
                'base_model_spec': hubbard_dimer_spec(),
                'base_task': {'solver': 'fci'},
                'sweep': {'U': [2, 4]},
                'observables': ['energy', 'energy_level_count'],
            }, work_dir=tmpdir, locale='en')

            self.assertEqual(report.status, 'succeeded')
            self.assertEqual(len(report.comparison_table), 2)
            self.assertEqual(report.comparison_table[0]['U'], '2 a.u.')
            self.assertEqual(report.comparison_table[1]['U'], '4 a.u.')
            self.assertTrue(all(row['status'] == 'succeeded' for row in report.comparison_table))
            self.assertNotIn('run_id', report.comparison_table[0])
            self.assertNotIn('energy_unit', report.comparison_table[0])
            self.assertTrue(str(report.comparison_table[0]['run_dir']).startswith('cases/case-0001'))
            self.assertTrue(str(report.comparison_table[0]['energy']).endswith(' a.u.'))
            for metric in (
                'mean_double_occupancy',
                'nearest_neighbor_spin_correlation',
                'nearest_neighbor_charge_correlation',
            ):
                self.assertTrue(all(metric in row for row in report.comparison_table))
            table_path = Path(report.work_dir) / 'comparison-table.tsv'
            self.assertTrue(table_path.exists())
            table_text = table_path.read_text(encoding='utf-8')
            self.assertIn('energy', table_text)
            self.assertIn('2 a.u.', table_text)
            self.assertIn(' a.u.', table_text)
            self.assertNotIn('energy_unit', table_text)
            self.assertNotIn('run_id', table_text)
            self.assertTrue((Path(report.work_dir) / 'study-report.json').exists())
            self.assertEqual(report.lifecycle['stage'], 'completed')
            self.assertTrue(report.lifecycle['terminal'])
            lifecycle_events = [item['event'] for item in report.lifecycle['history']]
            self.assertEqual(lifecycle_events[0], 'created')
            self.assertIn('execution_started', lifecycle_events)
            self.assertEqual(lifecycle_events[-1], 'execution_completed')
            for artifact in report.artifacts:
                self.assertTrue(
                    {'kind', 'path', 'size_bytes', 'mime_type', 'description'}
                    <= set(artifact)
                )
                self.assertNotIn('sha256', artifact)
                self.assertTrue(artifact['description'])
            for filename, schema in (
                ('study-plan.json', 'pyscf-agent.study-plan.v1'),
                ('cost-estimate.json', 'pyscf-agent.cost-estimate.v1'),
                ('study-state.json', 'pyscf-agent.study-state.v1'),
                ('study-report.json', 'pyscf-agent.study-report.v1'),
            ):
                payload = json.loads(
                    (Path(report.work_dir) / filename).read_text(encoding='utf-8')
                )
                self.assertEqual(payload['schema'], schema)
                if filename in {'study-state.json', 'study-report.json'}:
                    self.assertEqual(payload['lifecycle']['stage'], 'completed')
