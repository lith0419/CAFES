from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

from computational_study_agent.application import StudyApplicationService, StudyApplicationValidationError
from computational_study_agent.costing import approve_plan_cost
from computational_study_agent.gates.evaluators import active_space_approval_items
from computational_study_agent.planner import build_study_plan
from computational_study_agent.task_input import molecular_execution_request
from pyscf_agent.backend.parsing import task_spec_from_partial
from computational_study_agent.adaptive.executor import (
    _active_space_contract_from_case_report,
    _initial_plan_for_execution,
    analyze_initial_scan_report,
    build_adaptive_initial_scan_plan,
    build_refined_plan_from_decisions,
)
from computational_study_agent.adaptive.refinement import (
    _nearest_decision,
    build_casscf_active_space_probe_plan,
    build_casscf_active_space_review_plan,
    build_casscf_active_space_review_from_probe,
)
from computational_study_agent.adaptive.study_active_space import (
    resolve_study_active_space_contracts,
)
from tests.computational_study_agent.support import StudyAgentTestCase, hubbard_dimer_spec
from computational_study_agent.transformations import resolve_templates


class AdaptivePlanningTests(StudyAgentTestCase):
    def test_dft_functional_is_checked_after_template_and_overrides(self):
        spec = {
            'system_type': 'molecular', 'study_mode': 'adaptive',
            'base_task': {'atom': 'H 0 0 0; H 0 0 $r', 'method': 'dft', 'basis': 'sto-3g'},
            'case_design': {'mode': 'grid', 'variables': {'r': [0.7, 1.0]},
                            'template': {'request_updates': {'xc': 'pbe'}}},
        }
        service = StudyApplicationService()
        self.assertEqual(len(service.build_adaptive_plan(spec)['initial_scan_plan']['cases']), 2)
        spec['case_design']['overrides'] = [{'selector': {'r': 1.0}, 'request_updates': {'xc': None}}]
        with self.assertRaisesRegex(StudyApplicationValidationError, 'xc functional'):
            service.build_adaptive_plan(spec)

    def test_explicit_invalid_observables_are_rejected_before_diagnostics_are_added(self):
        spec = {'system_type': 'molecular', 'base_task': {'atom': 'He 0 0 0', 'basis': 'sto-3g'}}
        service = StudyApplicationService()
        for value in ([], {}, False, 0, ''):
            request = {**spec, 'observables': value}
            with self.subTest(value=value):
                with self.assertRaises(StudyApplicationValidationError) as raised:
                    service.build_adaptive_plan(request)
                code = 'empty_observables' if isinstance(value, list) else 'invalid_observables'
                self.assertEqual(raised.exception.issues[0].code, code)
                for build in (build_study_plan, build_adaptive_initial_scan_plan):
                    with self.assertRaisesRegex(ValueError, 'observables must'):
                        build(request)
        for request in (spec, {**spec, 'observables': None}):
            self.assertEqual(service.validate_spec(request)[0].observables, ['energy'])

    def test_partial_probe_ordinals_do_not_override_coordinates(self):
        decisions = [
            {'case_id': 'case-0001', 'variables': {'r': 1}, 'initial_scan_atom': 'H 0 0 1'},
            {'case_id': 'case-0002', 'variables': {'r': 3}, 'initial_scan_atom': 'H 0 0 3'},
        ]
        selected = _nearest_decision({'r': 1.1}, decisions, case_id='case-0002', atom='H 0 0 1.1')
        self.assertEqual(selected['case_id'], 'case-0001')

    def test_initial_probe_validates_original_method_and_solver_before_rewriting(self):
        task = {'atom': 'H 0 0 0; H 0 0 0.74', 'method': 'hf', 'basis': 'sto-3g'}
        spec = {'name': 'probe', 'objective': 'compare', 'system_type': 'molecular', 'base_task': task}
        for update in (
            {'method': 'misspelled_hf'}, {'method': 'dft'},
            {'solver': {'name': 'fc1', 'options': {'total_spin': 0}}},
            {'solver': {'name': 'fci', 'options': {'total_spin': 0.5}}},
            {'solver': {'name': 'fci', 'optinos': {'nroots': 2}}},
            {'method': 'fci', 'solver': 'block2'},
            {'method': 'fci', 'solver': {'options': {'nroots': -1}}},
            {'method': 'fci', 'solver': {'options': {'nroot': 2}}},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                build_adaptive_initial_scan_plan(dict(spec, base_task={**task, **update}), {})
        for change in (
            {'sweep': {'method': ['hf', 'mp2']}},
            {'case_design': {'mode': 'cases', 'cases': [
                {'request_updates': {'restricted': value}} for value in (True, False)
            ]}},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'static study'):
                build_adaptive_initial_scan_plan({**spec, **change}, {})
        grid = {'mode': 'grid', 'variables': {'spin': [0, 2]},
                'template': {'request_updates': {'system': {'spin': '$spin'}}}}
        probe = build_adaptive_initial_scan_plan({**spec, 'case_design': grid}, {})
        self.assertEqual([c['request']['system']['spin'] for c in probe['initial_scan_plan']['cases']], [0, 2])
        task['solver'] = {'name': 'fci', 'options': {'total_spin': 0}}
        self.assertEqual(len(build_adaptive_initial_scan_plan(spec, {})['initial_scan_plan']['cases']), 1)
        task.pop('solver')
        settings = {'preset': 'screening'}
        for fields in (
            {'solver': {'name': 'block2', 'options': settings}},
            {'active_space_solver': 'dmrg', 'active_space_solver_options': settings},
            {'active_space': {'target_solver': 'block2_dmrg', 'target_solver_options': settings}},
        ):
            with self.subTest(fields=fields):
                source = {**spec, 'base_task': {**task, **fields}}
                probe = build_adaptive_initial_scan_plan(source)['initial_scan_plan']['cases'][0]['request']
                self.assertFalse({'solver', 'active_space_solver', 'active_space_solver_options'} & probe.keys())
                self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')
                self.assertEqual(probe['active_space']['target_solver_options'], settings)
        task.update(solver='fci', active_space_solver='block2')
        with self.assertRaisesRegex(ValueError, 'Conflicting active-space solvers'):
            build_adaptive_initial_scan_plan(spec)

    def test_explicit_geometries_reuse_their_own_probe_decisions(self):
        atoms = ['H 0 0 0; H 0 0 0.74', 'H 0 0 0; H 0 0 1.5']
        spec = {
            'name': 'explicit', 'objective': 'compare', 'system_type': 'molecular',
            'base_task': {'method': 'hf', 'basis': 'sto-3g'},
            'case_design': {'mode': 'cases', 'cases': [
                {'request_updates': {'atom': atom}} for atom in atoms
            ]},
        }
        decisions = [
            {'case_id': 'case-0002', 'initial_scan_atom': atoms[1], 'recommended_method': 'ccsd_t'},
            {'case_id': 'case-0001', 'initial_scan_atom': atoms[0], 'recommended_method': 'mp2'},
        ]
        refined = build_refined_plan_from_decisions(spec, decisions, {})
        cases = refined['refined_plan']['cases']
        self.assertEqual([case['request']['method'] for case in cases], ['mp2', 'ccsd_t'])
        decisions[0]['initial_scan_atom'] = atoms[0]
        with self.assertRaisesRegex(ValueError, 'geometry'):
            build_refined_plan_from_decisions(spec, decisions, {})

        # Current reports also bind the resolved length unit and spin.
        system = {'atom': atoms[0], 'basis': 'sto-3g', 'unit': 'Angstrom'}
        decisions = analyze_initial_scan_report({
            'cases': [{
                'case_id': 'case-0001', 'request': {'method': 'hf', 'system': system},
                'task_report': {'structured_results': {'correlation_diagnostics': {'level': 'weak'}}},
            }],
            'comparison_table': [{'case_id': 'case-0001', 'status': 'succeeded'}],
        })
        spec = {'system_type': 'molecular', 'base_task': {'method': 'hf', 'system': system}}
        build_refined_plan_from_decisions(spec, decisions, {})
        for change in ({'atom': atoms[1]}, {'unit': 'Bohr'}, {'spin': 2}):
            spec['base_task']['system'] = {**system, **change}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'geometry'):
                build_refined_plan_from_decisions(spec, decisions, {})

    def test_study_resolution_preserves_manual_and_approved_choices(self):
        alternative = {
            'method': 'chemical_valence', 'status': 'available',
            'ncas': 2, 'estimated_nelecas': 2, 'orbital_indices': [2, 3],
            'target_summary': {'primary_targets': ['H 1s'], 'primary_orbital_count': 2, 'primary_electron_count': 2},
        }
        for origin in ('manual', 'plain_manual', 'approved_uno'):
            with self.subTest(origin=origin):
                contract = {
                    'selection_method': 'manual', 'ncas': 2, 'nelecas': 2,
                    'orbital_indices': [0, 1], 'initial_mo_coeff': [[1., 0.], [0., 1.]],
                    'candidate_options': [copy.deepcopy(alternative)],
                }
                if origin != 'plain_manual':
                    contract['candidate_provenance'] = {'method': 'uno' if origin == 'approved_uno' else 'manual'}
                if origin == 'approved_uno':
                    contract['approved'] = True
                original = copy.deepcopy(contract)
                resolved, policy = resolve_study_active_space_contracts([
                    {'case_id': 'one', 'active_space_contract': contract},
                ])
                chosen = resolved[0]['active_space_contract']
                self.assertEqual(chosen['orbital_indices'], [0, 1])
                self.assertEqual(chosen['initial_mo_coeff'], original['initial_mo_coeff'])
                self.assertEqual(policy['candidate_method'], 'uno' if origin == 'approved_uno' else 'manual')
                self.assertEqual(contract, original)

    def test_manual_constraints_outweigh_automatic_cross_case_majority(self):
        target = {'primary_targets': ['H 1s']}
        manual = {
            'selection_method': 'manual', 'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1],
            'candidate_provenance': {'method': 'manual', 'target_summary': target},
        }
        automatic = {
            'selection_method': 'manual', 'ncas': 3, 'nelecas': 2, 'orbital_indices': [0, 1, 2],
            'candidate_provenance': {'method': 'chemical_valence', 'target_summary': target},
            'candidate_options': [{
                'method': 'avas', 'ncas': 2, 'estimated_nelecas': 2,
                'orbital_indices': [1, 2], 'target_summary': target,
            }],
        }
        resolved, policy = resolve_study_active_space_contracts([
            {'case_id': 'manual', 'active_space_contract': manual},
            *[{'case_id': f'auto-{index}', 'active_space_contract': automatic} for index in range(3)],
        ])
        self.assertEqual(policy['status'], 'available')
        self.assertEqual(policy['ncas'], 2)
        self.assertEqual(policy['candidate_method'], 'manual')
        self.assertEqual(resolved[0]['active_space_contract']['orbital_indices'], [0, 1])
        self.assertTrue(all(item['active_space_contract']['orbital_indices'] == [1, 2] for item in resolved[1:]))

    def test_conflicting_manual_spaces_require_choice_review(self):
        contracts = [{
            'selection_method': 'manual', 'ncas': ncas, 'nelecas': 2,
            'orbital_indices': list(range(ncas)),
            'candidate_options': [{
                'method': 'chemical_valence', 'ncas': 2, 'estimated_nelecas': 2,
                'orbital_indices': [3, 4],
            }],
        } for ncas in (2, 3)]
        decisions = [{'case_id': f'case-{index}', 'active_space_contract': contract} for index, contract in enumerate(contracts)]
        resolved, policy = resolve_study_active_space_contracts(decisions)
        self.assertEqual(policy['status'], 'conflict')
        conflict = next(item for item in resolved if item['study_active_space_status'] == 'conflict')
        self.assertEqual(conflict['case_active_space_contract'], contracts[1])
        self.assertIsNone(conflict['active_space_contract'])
        self.assertIn('active_space_choice_review_required', conflict['tags'])
        self.assertNotIn('active_space_probe_required', conflict['tags'])

    def test_manual_audit_selection_survives_report_extraction_and_study_resolution(self):
        report = {'task_report': {'structured_results': {'active_space': {
            'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1],
            'audit': {
                'selected_candidate_method': 'manual',
                'candidate_active_spaces': [
                    {'method': method, 'status': 'available', 'ncas': 2,
                     'estimated_nelecas': 2, 'orbital_indices': indices}
                    for method, indices in [('manual', [0, 1]), ('chemical_valence', [2, 3])]
                ],
            },
        }}}}
        contract = _active_space_contract_from_case_report(report)
        resolved, _ = resolve_study_active_space_contracts([{'case_id': 'one', 'active_space_contract': contract}])
        self.assertEqual(resolved[0]['active_space_contract']['orbital_indices'], [0, 1])

    def test_adaptive_options_normalization_preserves_saved_request_identity(self):
        from computational_study_agent.adaptive.initial_scan import normalize_adaptive_options
        for value in (None, {}, {'active_space_orbital_processing': {}},
                      {'active_space_orbital_processing': {'localization_method': 'boys'}}):
            once = normalize_adaptive_options(value)
            self.assertEqual(normalize_adaptive_options(once), once)
        options = normalize_adaptive_options({'molecular_method_policy': {'weak': 'CCSD(T)'}, 'active_space_solver': 'DMRG'})
        self.assertEqual(options['molecular_method_policy']['weak'], 'ccsd_t')
        self.assertEqual(options['active_space_solver'], 'block2_dmrg')
        with self.assertRaisesRegex(ValueError, 'CCSDT.*ccsd_t'):
            normalize_adaptive_options({'molecular_method_policy': {'weak': 'CCSDT'}})

    @staticmethod
    def _cas_decision(case_id, method, target, offset, *, ncas=None, nelecas=None):
        ncas = ncas if ncas is not None else target['primary_orbital_count']
        return {
            'case_id': case_id, 'recommended_method': 'casscf',
            'active_space_contract': {
                'enabled': True, 'selection_method': 'manual',
                'ncas': ncas, 'nelecas': nelecas if nelecas is not None else target['primary_electron_count'],
                'orbital_indices': list(range(offset, offset + ncas)),
                'candidate_provenance': {'method': method, 'target_summary': target},
            },
        }

    def test_study_active_space_uses_one_chemical_dimension_with_local_mappings(self):
        target_summary = {
            'primary_targets': ['Cr 3d', 'Cr 4s'],
            'primary_orbital_count': 12,
            'primary_electron_count': 12,
        }

        decisions, policy = resolve_study_active_space_contracts([
            self._cas_decision('case-0001', 'chemical_valence', target_summary, 10),
            self._cas_decision('case-0002', 'chemical_valence', target_summary, 11),
            self._cas_decision('case-0003', 'chemical_valence', target_summary, 9, ncas=13, nelecas=14),
            {'case_id': 'case-0004', 'recommended_method': 'casscf'},
        ])

        self.assertEqual(policy['candidate_method'], 'chemical_valence')
        self.assertEqual(policy['ncas'], 12)
        self.assertEqual(policy['nelecas'], 12)
        self.assertEqual(policy['status'], 'conflict')
        self.assertEqual(policy['conflicting_case_ids'], ['case-0003'])
        self.assertEqual(policy['missing_case_ids'], ['case-0004'])
        self.assertEqual(decisions[0]['active_space_contract']['orbital_indices'], list(range(10, 22)))
        self.assertEqual(decisions[1]['active_space_contract']['orbital_indices'], list(range(11, 23)))
        self.assertIsNone(decisions[2]['active_space_contract'])
        self.assertIn('active_space_probe_required', decisions[2]['tags'])

    def test_study_active_space_prefers_chemical_candidate_over_broad_selected_space(self):
        decisions, policy = resolve_study_active_space_contracts([{
            'case_id': 'case-0001',
            'recommended_method': 'casscf',
            'active_space_contract': {
                'enabled': True,
                'selection_method': 'manual',
                'ncas': 14,
                'nelecas': 14,
                'orbital_indices': list(range(14)),
                'audit_summary': {'selected_candidate_method': 'merged'},
                'candidate_provenance': {'method': 'merged'},
                'candidate_options': [{
                    'method': 'chemical_valence',
                    'status': 'available',
                    'ncas': 12,
                    'estimated_nelecas': 12,
                    'orbital_indices': list(range(1, 13)),
                    'target_summary': {
                        'primary_targets': ['Cr 3d', 'Cr 4s'],
                        'primary_orbital_count': 12,
                        'primary_electron_count': 12,
                    },
                }],
            },
        }])

        self.assertEqual(policy['candidate_method'], 'chemical_valence')
        self.assertEqual(policy['ncas'], 12)
        self.assertEqual(policy['nelecas'], 12)
        self.assertEqual(decisions[0]['active_space_contract']['orbital_indices'], list(range(1, 13)))

    def test_study_active_space_merges_selection_methods_for_one_physical_target(self):
        target_summary = {
            'primary_targets': ['metal 3d', 'ligand 2p'],
            'primary_orbital_count': 8,
            'primary_electron_count': 10,
        }

        decisions, policy = resolve_study_active_space_contracts([
            self._cas_decision('case-0001', 'avas', target_summary, 4),
            self._cas_decision('case-0002', 'chemical_valence', target_summary, 5),
        ])

        self.assertEqual(policy['status'], 'available')
        self.assertEqual(policy['family_kind'], 'chemical_target')
        self.assertEqual(policy['candidate_methods'], ['chemical_valence', 'avas'])
        self.assertEqual(policy['supporting_case_ids'], ['case-0001', 'case-0002'])
        self.assertTrue(all(item['study_active_space_status'] == 'compatible' for item in decisions))

    def test_study_active_space_prefers_cross_case_support_over_method_priority(self):
        target = {'primary_targets': ['frontier manifold'], 'primary_orbital_count': 6, 'primary_electron_count': 6}
        local = {**target, 'primary_targets': ['isolated local shell']}
        decisions, policy = resolve_study_active_space_contracts([
            self._cas_decision('case-0001', 'avas', target, 2),
            self._cas_decision('case-0002', 'avas', target, 3),
            self._cas_decision('case-0003', 'chemical_valence', local, 4),
        ])

        self.assertEqual(policy['candidate_method'], 'avas')
        self.assertEqual(policy['target_signature'], ['frontier manifold'])
        self.assertEqual(policy['supporting_case_ids'], ['case-0001', 'case-0002'])
        self.assertEqual(policy['conflicting_case_ids'], ['case-0003'])
        self.assertIsNone(decisions[2]['active_space_contract'])

    def test_model_adaptive_refinement_attaches_configured_dmet_options(self):
        spec = {
            'name': 'dmet-adaptive',
            'objective': 'Use DMET in the strong-correlation region',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'dmet'},
            'sweep': {'U': [4]},
            'observables': ['energy'],
        }
        decisions = [{
            'case_id': 'case-0001',
            'initial_scan_status': 'succeeded',
            'level': 'strong',
            'recommended_solver': 'dmet',
            'tags': ['strong'],
        }]
        options = {
            'method_policy': {'strong_small': 'dmet', 'strong_large': 'dmet'},
            'model_solver_options': {
                'dmet': {
                    'impurity_solver': 'fci',
                    'execution_mode': 'translational',
                    'fragment_definition': 'primitive_cell',
                },
            },
        }

        payload = build_refined_plan_from_decisions(spec, decisions, options)
        request = payload['refined_plan']['cases'][0]['request']

        self.assertEqual(request['solver']['name'], 'dmet')
        self.assertEqual(request['solver']['options'], options['model_solver_options']['dmet'])

    def test_direct_casscf_with_explicit_candidate_goes_straight_to_review(self):
        candidate = {'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1]}
        for fields in (
            {'active_space': {**candidate, 'enabled': True, 'approved': False}},
            {'active_space': candidate, 'active_space_approved': False},
            {**candidate, 'active_space_method': 'manual', 'active_space_approved': False},
        ):
            with self.subTest(fields=fields):
                spec = {
                    'system_type': 'molecular',
                    'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'casscf', **fields},
                    'observables': ['energy'],
                }
                self.assertIsNone(build_casscf_active_space_probe_plan(spec))
                review = build_casscf_active_space_review_plan(spec)
                request = review['active_space_review_plan']['cases'][0]['request']
                self.assertEqual(request['active_space']['ncas'], 2)
                self.assertFalse(request['active_space']['approved'])
                self.assertNotIn('active_space_approved', request)

                spec['observables'].append('excited_states')
                spec['base_task']['solver'] = {'name': 'fci', 'options': {'state_average_weights': [0.5, 0.5]}}
                review = build_casscf_active_space_review_plan(spec)['active_space_review_plan']
                request = review['cases'][0]['request']
                self.assertEqual(review['cost_estimate']['cases'][0]['nroots'], 2)
                # Approval covers only the active space. The solver stays as written.
                self.assertEqual(request['solver'], spec['base_task']['solver'])
                self.assertNotIn('post_cas', request)

    def test_direct_casscf_scan_probes_each_case_before_active_space_review(self):
        probe = build_casscf_active_space_probe_plan({
            'name': 'h2-dmrg-casscf-scan',
            'objective': 'scan H2 with DMRG-CASSCF',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'preset': 'balanced'}},
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_length': [0.74, 1.20]},
                'template': {
                    'request_updates': {'atom': 'H 0 0 0; H 0 0 $bond_length'},
                },
            },
            'observables': ['energy', 'excited_states'],
        }, {'initial_scan_strategy': 'auto'})

        plan = probe['active_space_probe_plan']
        self.assertEqual(len(plan['cases']), 2)
        self.assertNotIn('excited_states', plan['observables'])
        self.assertTrue(all('excited_states' not in case['request']['analysis']['outputs'] for case in plan['cases']))
        self.assertTrue(all(case['request']['method'] == 'hf' for case in plan['cases']))
        self.assertTrue(all('solver' not in case['request'] for case in plan['cases']))
        self.assertTrue(all(
            case['request']['active_space']['target_solver'] == 'block2_dmrg'
            for case in plan['cases']
        ))
        self.assertTrue(all(
            case['request']['active_space']['ncas'] is None
            for case in plan['cases']
        ))

        report_cases = [
            {'case_id': case['case_id'], 'task_report': {'structured_results': {'active_space': {
                'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1],
                'audit_summary': {'ncas_nelecas_consistent': True},
            }}}}
            for case in plan['cases']
        ]
        self.assertIsNone(build_casscf_active_space_review_from_probe(plan, {'cases': report_cases[:1]}))
        review = build_casscf_active_space_review_from_probe(plan, {'cases': report_cases})

        requests = [case['request'] for case in review['active_space_review_plan']['cases']]
        self.assertEqual([request['active_space']['ncas'] for request in requests], [2, 2])
        self.assertEqual(review['study_active_space_policy']['ncas'], 2)
        self.assertTrue(all(request['method'] == 'casscf' for request in requests))
        self.assertTrue(all('excited_states' in request['analysis']['outputs'] for request in requests))
        self.assertTrue(all(request['solver']['name'] == 'block2_dmrg' for request in requests))
        self.assertTrue(all(not request['active_space']['approved'] for request in requests))

    def test_cr2_probe_results_share_chemical_valence_space_across_scan(self):
        bond_lengths = [round(1.2 + 0.2 * index, 1) for index in range(11)]
        probe = build_casscf_active_space_probe_plan({
            'name': 'cr2-dmrg-casscf-scan',
            'objective': 'scan Cr2 with DMRG-CASSCF',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'Cr 0 0 0; Cr $bond_length 0 0',
                'basis': 'def2-tzvp',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'preset': 'balanced'}},
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_length': bond_lengths},
            },
            'observables': ['energy'],
        })
        plan = probe['active_space_probe_plan']
        target_summary = {
            'primary_targets': ['Cr 3d', 'Cr 4s'],
            'primary_orbital_count': 12,
            'primary_electron_count': 12,
        }
        report_cases = []
        for offset, case in enumerate(plan['cases']):
            chemical_indices = list(range(20 + offset, 32 + offset))
            broad_indices = list(range(19 + offset, 33 + offset))
            report_cases.append({
                'case_id': case['case_id'],
                'task_report': {
                    'structured_results': {
                        'active_space': {
                            'ncas': 14,
                            'nelecas': 13,
                            'orbital_indices': broad_indices,
                            'audit_summary': {'selected_candidate_method': 'merged'},
                            'audit': {
                                'selected_candidate_method': 'merged',
                                'candidate_active_spaces': [
                                    {
                                        'method': 'chemical_valence',
                                        'status': 'available',
                                        'ncas': 12,
                                        'estimated_nelecas': 12,
                                        'orbital_indices': chemical_indices,
                                        'target_summary': target_summary,
                                    },
                                    {
                                        'method': 'merged',
                                        'status': 'available',
                                        'ncas': 14,
                                        'estimated_nelecas': 13,
                                        'orbital_indices': broad_indices,
                                    },
                                ],
                            },
                        },
                    },
                },
            })

        review = build_casscf_active_space_review_from_probe(
            plan,
            {'cases': report_cases},
        )

        policy = review['study_active_space_policy']
        self.assertEqual(policy['candidate_method'], 'chemical_valence')
        self.assertEqual(policy['ncas'], 12)
        self.assertEqual(policy['nelecas'], 12)
        review_cases = review['active_space_review_plan']['cases']
        self.assertEqual(len(review_cases), len(bond_lengths))
        for offset, case in enumerate(review_cases):
            request = case['request']
            self.assertEqual(request['method'], 'casscf')
            self.assertEqual(request['solver']['name'], 'block2_dmrg')
            self.assertEqual(request['active_space']['ncas'], 12)
            self.assertEqual(request['active_space']['nelecas'], 12)
            self.assertEqual(
                request['active_space']['orbital_indices'],
                list(range(20 + offset, 32 + offset)),
            )
            self.assertFalse(request['active_space']['approved'])

    def test_direct_casscf_mixed_candidates_probe_only_missing_cases_then_merge_review(self):
        spec = {
            'name': 'mixed-active-spaces',
            'objective': 'preserve explicit evidence and probe missing evidence',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
            },
            'case_design': {
                'mode': 'cases',
                'cases': [
                    {
                        'label': 'explicit',
                        'variables': {'bond_length': 0.74},
                        'request_updates': {
                            'active_space': {
                                'enabled': True,
                                'ncas': 2,
                                'nelecas': 2,
                                'orbital_indices': [0, 1],
                                'approved': False,
                            },
                        },
                    },
                    {
                        'label': 'probe',
                        'variables': {'bond_length': 1.20},
                        'request_updates': {'atom': 'H 0 0 0; H 0 0 1.20'},
                    },
                ],
            },
            'observables': ['energy'],
        }

        self.assertIsNone(build_casscf_active_space_review_plan(spec))
        probe = build_casscf_active_space_probe_plan(spec)
        plan = probe['active_space_probe_plan']
        self.assertEqual(len(plan['cases']), 1)
        self.assertEqual(plan['cases'][0]['label'], 'probe')
        report = {
            'cases': [{
                'case_id': plan['cases'][0]['case_id'],
                'task_report': {
                    'structured_results': {
                        'active_space': {
                            'ncas': 4,
                            'nelecas': 4,
                            'orbital_indices': [0, 1, 2, 3],
                        },
                    },
                },
            }],
        }
        with self.assertRaisesRegex(ValueError, 'Review the preserved choices'):
            build_casscf_active_space_review_from_probe(plan, report)

    def test_internal_adaptive_initial_scan_plan_keeps_full_model_grid(self):
        for solver, strategy, expected, points in (
            ('ccsd', 'auto', 'mp2', [0, 2, 4, 6, 8]),
            ('mp2', 'fci', 'fci', [0, 4, 8]),
        ):
            with self.subTest(strategy=strategy):
                payload = build_adaptive_initial_scan_plan({
                    'name': 'adaptive-u-sweep', 'objective': 'Scan U before refined method choice',
                    'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': solver}, 'sweep': {'U': points}, 'observables': ['energy'],
                }, {'initial_scan_strategy': strategy})
                plan = payload['initial_scan_plan']
                self.assertEqual(plan['study_id'], 'initial-scan')
                self.assertEqual([case['variables']['U'] for case in plan['cases']], points)
                self.assertEqual(payload['initial_scan_method'], expected)
                self.assertTrue(all(case['request']['solver'] == expected for case in plan['cases']))
                self.assertEqual(plan['observables'], ['energy', 'strong_correlation_diagnostics'])

    def test_unknown_initial_scan_options_are_rejected(self):
        for options, message in (
            ({'initial_scan_strategy': 'mp2_ccsd'}, 'Unsupported initial_scan_strategy'),
            ({'screening_solver': 'fci'}, 'Unknown adaptive options'),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                build_adaptive_initial_scan_plan({
                    'name': 'adaptive-u-sweep', 'objective': 'reject unknown options',
                    'system_type': 'model_hamiltonian', 'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'mp2'}, 'sweep': {'U': [0, 8]}, 'observables': ['energy'],
                }, options)

    def test_molecular_auto_initial_scan_uses_shared_hf_then_mp2_probe(self):
        payload = build_adaptive_initial_scan_plan({
            'name': 'adaptive-h2-initial-scan',
            'objective': 'initial scan molecular correlation risk',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'outputs': ['energy'],
            },
            'observables': ['energy'],
        }, {})

        plan = payload['initial_scan_plan']
        self.assertEqual(plan['system_type'], 'molecular')
        self.assertEqual(plan['observables'], ['energy', 'homo_lumo', 'dipole'])
        request = plan['cases'][0]['request']
        self.assertEqual(payload['initial_scan_strategy'], 'auto')
        self.assertEqual(payload['initial_scan_method'], 'hf')
        self.assertEqual(request['method'], 'hf')
        self.assertIsNone(request['xc'])
        self.assertFalse(request['restricted'])
        self.assertEqual(request['analysis']['outputs'], ['energy', 'homo_lumo', 'dipole'])
        self.assertEqual(request['active_space']['selection_method'], 'occupation_window')
        self.assertEqual(request['active_space']['occupation_window'], [0.02, 1.98])
        self.assertEqual(request['active_space']['target_method'], 'casscf')
        self.assertEqual(request['active_space']['target_solver'], 'fci')
        self.assertFalse(request['active_space']['approved'])
        self.assertFalse(request['post_cas']['sc_nevpt2']['enabled'])
        self.assertEqual(
            request['workflow']['module_config']['molecular.active_space_probe'],
            {
                'requested_strategy': 'auto',
                'probe_method': 'hf',
                'occupation_window': [0.02, 1.98],
                'follow_scf_instability': True,
                'refinement_method': 'mp2',
            },
        )
        self.assertIs(
            request['workflow']['module_config']['molecular.correlation_diagnostics']['scf_stability'],
            True,
        )
        self.assertEqual(
            request['workflow']['module_config']['molecular.active_space_probe_refinement'],
            {'initial_method': 'hf', 'refinement_method': 'mp2'},
        )

        # Older previews also wrote the output list as a top-level field.
        prior = copy.deepcopy(plan)
        prior['cases'][0]['request']['outputs'] = request['analysis']['outputs']
        approve_plan_cost(prior, stage='initial')
        payload['initial_scan_spec']['resource_policy'] = prior['resource_policy']
        with tempfile.TemporaryDirectory() as directory:
            preview = Path(directory) / 'adaptive-initial-scan-plan.json'
            saved = json.dumps(prior)
            preview.write_text(saved, encoding='utf-8')
            resumed = _initial_plan_for_execution(payload, Path(directory))
            self.assertEqual(preview.read_text(encoding='utf-8'), saved)
        self.assertEqual(resumed.cases[0].request, prior['cases'][0]['request'])
        self.assertTrue(resumed.cost_estimate['approved'])
        self.assertEqual(resumed.cost_estimate['totals'], prior['cost_estimate']['totals'])

    def test_molecular_initial_scan_interpolates_geometry_for_auto_and_fci(self):
        for options, method, distances in (
            ({}, 'hf', [0.20, 0.74, 1.40, 2.20, 3.00]),
            ({'initial_scan_strategy': 'fci'}, 'fci', [0.74, 1.2]),
        ):
            with self.subTest(method=method):
                payload = build_adaptive_initial_scan_plan({
                    'name': 'adaptive-h2', 'objective': 'Scan H2 bond lengths',
                    'system_type': 'molecular',
                    'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf',
                                  'outputs': ['energy']},
                    'case_design': {
                        'mode': 'grid', 'variables': {'bond_length': distances},
                        'template': {'request_updates': {'atom': 'H 0 0 0; H 0 0 $bond_length'}},
                    },
                    'observables': ['energy'],
                }, options)
                strategy = options.get('initial_scan_strategy', 'auto')
                self.assertEqual(payload['adaptive_options']['initial_scan_strategy'], strategy)
                cases = payload['initial_scan_plan']['cases']
                self.assertEqual([c['variables']['bond_length'] for c in cases], distances)
                for case, distance in zip(cases, distances):
                    request = case['request']
                    self.assertEqual(request['method'], method)
                    self.assertEqual(request['atom'], f'H 0 0 0; H 0 0 {distance}')
                    self.assertIsNone(request['xc'])
                    probe = request['workflow']['module_config']['molecular.active_space_probe']
                    self.assertEqual(probe['requested_strategy'], strategy)

    def test_molecular_initial_scan_preserves_explicit_block2_target_contract(self):
        payload = build_adaptive_initial_scan_plan({
            'name': 'adaptive-block2-target',
            'objective': 'probe before DMRG-CASSCF',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 1.2',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'preset': 'balanced'}},
                'orbital_processing': {
                    'enabled': True,
                    'localization_method': 'pipek_mezey',
                    'localization_scope': 'active_space',
                    'orbital_ordering': 'fiedler',
                },
            },
            'observables': ['energy'],
        }, {
            'initial_scan_strategy': 'auto',
            'active_space_solver': 'block2_dmrg',
            'block2_dmrg_options': {'preset': 'balanced'},
            'active_space_orbital_processing': {
                'enabled': True,
                'localization_method': 'pipek_mezey',
                'orbital_ordering': 'fiedler',
            },
        })

        request = payload['initial_scan_plan']['cases'][0]['request']
        self.assertEqual(request['method'], 'hf')
        self.assertNotIn('solver', request)
        self.assertEqual(request['active_space']['target_solver'], 'block2_dmrg')
        self.assertEqual(
            request['active_space']['target_solver_options'],
            {'preset': 'balanced'},
        )
        self.assertEqual(request['orbital_processing']['orbital_ordering'], 'fiedler')

    def test_case_templates_support_safe_numeric_expressions(self):
        for expression in ('$(bond_factor * 1.09768)', '${bond_factor * 1.09768}'):
            with self.subTest(expression=expression):
                resolved = resolve_templates({
                    'atom': 'N 0 0 0; N 0 0 ' + expression, 'bond_length': expression,
                    'label': 'factor=${bond_factor}', 'offset': '$(bond_factor - 0.2)',
                }, {'bond_factor': 2.0})
                self.assertEqual(resolved['atom'], 'N 0 0 0; N 0 0 2.19536')
                self.assertEqual(resolved['bond_length'], 2.19536)
                self.assertEqual(resolved['label'], 'factor=2.0')
                self.assertAlmostEqual(resolved['offset'], 1.8)

    def test_derived_bond_coordinates_replace_base_geometry_including_aliases(self):
        for base, update, factors, expected in (
            ('atom', 'atom', [0.2, 2.0], ['0.219536', '2.19536']),
            ('geometry', 'coordinates', [0.8, 4.0], ['0.878144', '4.39072']),
        ):
            with self.subTest(base=base, update=update):
                plan = build_study_plan({
                    'name': 'n2-bond-scan', 'objective': 'Scan multiples of the reference bond length',
                    'system_type': 'molecular',
                    'base_task': {base: 'N 0 0 0; N 0 0 1.09768', 'basis': 'sto-3g', 'method': 'mp2'},
                    'case_design': {
                        'mode': 'grid', 'variables': {'bond_factor': factors},
                        'template': {'request_updates': {update: 'N 0 0 0; N 0 0 $(bond_factor * 1.09768)'}},
                    },
                    'observables': ['energy'],
                })
                self.assertEqual([case.request['atom'] for case in plan.cases],
                                 ['N 0 0 0; N 0 0 ' + distance for distance in expected])
                for case in plan.cases:
                    self.assertNotIn('geometry', case.request)
                    self.assertNotIn('coordinates', case.request)

    def test_case_template_expressions_reject_code_and_unknown_variables(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported case expression'):
            resolve_templates('$(abs(bond_factor))', {'bond_factor': 2.0})
        with self.assertRaisesRegex(ValueError, 'Unknown case variable in expression'):
            resolve_templates('$(unknown_factor * 1.09768)', {})

    def test_molecular_initial_scan_decision_uses_correlation_risk_and_active_space_audit(self):
        decisions = analyze_initial_scan_report({
            'cases': [
                {
                    'case_id': 'case-0001',
                    'label': 'stretched H2',
                    'variables': {'bond': 2.5},
                    'request': {'task_type': 'molecular', 'method': 'mp2'},
                    'task_report': {
                        'execution_status': 'succeeded',
                        'structured_results': {
                            'task_type': 'molecular',
                            'method': 'mp2',
                            'active_space': {
                                'enabled': True,
                                'selection_method': 'occupation_window',
                                'ncas': 4,
                                'nelecas': 4,
                                'orbital_indices': [1, 2, 3, 4],
                                'approved': False,
                            },
                            'correlation_diagnostics': {
                                'kind': 'molecular_correlation_diagnostics',
                                'level': 'strong',
                                'score': 0.82,
                                'confidence': 'high',
                                'physics_score': 0.9,
                                'solver_stress_score': 0.67,
                                'molecular_correlation_risk': {
                                    'kind': 'molecular_correlation_risk',
                                    'level': 'strong',
                                    'overall_score': 0.82,
                                    'physics_score': 0.9,
                                    'solver_stress_score': 0.67,
                                    'physics_components': [
                                        {
                                            'name': 'correlated_natural_occupations',
                                            'score': 0.95,
                                            'interpretation': 'Correlated natural occupations away from 2/0 identify multireference frontier orbitals.',
                                        },
                                    ],
                                    'solver_stress_components': [
                                        {
                                            'name': 'max_double_excitation_amplitude',
                                            'score': 0.7,
                                            'interpretation': 'Large double-excitation amplitudes indicate stress in a low-order single-reference expansion.',
                                        },
                                    ],
                                    'method_recommendation': {
                                        'preferred': ['casscf', 'casci'],
                                        'next_step': 'Build or approve an ActiveSpaceAudit candidate before multireference treatment.',
                                    },
                                },
                            },
                        },
                    },
                },
            ],
            'comparison_table': [
                {
                    'case_id': 'case-0001',
                    'label': 'stretched H2',
                    'status': 'succeeded',
                    'method': 'mp2',
                    'energy': -1.0,
                },
            ],
        })

        self.assertEqual(len(decisions), 1)
        decision = decisions[0]
        self.assertEqual(decision['recommended_method'], 'casscf')
        self.assertEqual(decision['recommended_solver'], 'casscf')
        self.assertEqual(decision['diagnostic_level'], 'strong')
        self.assertIn('requires_active_space_approval', decision['tags'])
        self.assertEqual(decision['active_space_contract']['ncas'], 4)
        self.assertEqual(decision['active_space_contract']['nelecas'], 4)
        self.assertTrue(any('ActiveSpaceAudit proposed CAS' in reason for reason in decision['reasons']))
        self.assertTrue(any('MolecularCorrelationRisk=strong' in reason for reason in decision['reasons']))

    def test_solver_stress_only_initial_scan_routes_through_ccsd_without_cas_approval(self):
        decisions = analyze_initial_scan_report({
            'cases': [{
                'case_id': 'case-0001',
                'label': 'stressed MP2 density',
                'variables': {'bond_length': 2.4},
                'request': {'task_type': 'molecular', 'method': 'hf'},
                'task_report': {
                    'execution_status': 'succeeded',
                    'structured_results': {
                        'task_type': 'molecular',
                        'method': 'hf',
                        'active_space': {
                            'enabled': True,
                            'ncas': 6,
                            'nelecas': 6,
                            'orbital_indices': [4, 5, 6, 7, 8, 9],
                            'approved': False,
                        },
                        'correlation_diagnostics': {
                            'kind': 'molecular_correlation_diagnostics',
                            'level': 'strong',
                            'routing_level': 'moderate',
                            'score': 0.28,
                            'confidence': 'high',
                            'molecular_correlation_risk': {
                                'kind': 'molecular_correlation_risk',
                                'level': 'strong',
                                'level_reason': 'nonphysical_correlated_density',
                                'routing_level': 'moderate',
                                'routing_reason': 'validate_single_reference_with_ccsd_before_multireference_promotion',
                                'overall_score': 0.28,
                                'physics_level': 'weak',
                                'solver_stress_level': 'strong',
                                'physics_components': [],
                                'solver_stress_components': [],
                                'method_recommendation': {
                                    'preferred': ['ccsd'],
                                    'next_step': 'Run CCSD diagnostics before multireference promotion.',
                                },
                            },
                        },
                    },
                },
            }],
            'comparison_table': [{
                'case_id': 'case-0001',
                'label': 'stressed MP2 density',
                'status': 'succeeded',
                'method': 'hf',
            }],
        })

        decision = decisions[0]
        self.assertEqual(decision['diagnostic_level'], 'strong')
        self.assertEqual(decision['physics_level'], 'weak')
        self.assertEqual(decision['solver_stress_level'], 'strong')
        self.assertEqual(decision['level'], 'moderate')
        self.assertEqual(decision['recommended_method'], 'ccsd')
        self.assertNotIn('requires_active_space_approval', decision['tags'])
        self.assertTrue(any('route through CCSD' in reason for reason in decision['reasons']))

    def test_molecular_initial_scan_tags_inconsistent_active_space_for_review(self):
        decisions = analyze_initial_scan_report({
            'cases': [
                {
                    'case_id': 'case-0001',
                    'label': 'suspicious active space',
                    'variables': {'bond': 2.2},
                    'request': {'task_type': 'molecular', 'method': 'mp2'},
                    'task_report': {
                        'execution_status': 'succeeded',
                        'structured_results': {
                            'task_type': 'molecular',
                            'method': 'mp2',
                            'active_space': {
                                'enabled': True,
                                'selection_method': 'occupation_window',
                                'ncas': 6,
                                'nelecas': 2,
                                'orbital_indices': [4, 5, 6, 7, 8, 9],
                                'approved': False,
                                'audit_summary': {
                                    'ncas_nelecas_consistent': False,
                                },
                            },
                            'correlation_diagnostics': {
                                'kind': 'molecular_correlation_diagnostics',
                                'level': 'moderate',
                                'score': 0.55,
                                'confidence': 'medium',
                                'molecular_correlation_risk': {
                                    'kind': 'molecular_correlation_risk',
                                    'level': 'moderate',
                                    'overall_score': 0.55,
                                },
                            },
                        },
                    },
                },
            ],
            'comparison_table': [
                {
                    'case_id': 'case-0001',
                    'label': 'suspicious active space',
                    'status': 'succeeded',
                    'method': 'mp2',
                },
            ],
        })

        decision = decisions[0]
        self.assertIn('active_space_inconsistent', decision['tags'])
        self.assertIn('requires_active_space_approval', decision['tags'])
        self.assertFalse(decision['active_space_contract']['audit_summary']['ncas_nelecas_consistent'])

    def test_unconverged_molecular_probe_preserves_consistent_active_space_for_recovery(self):
        decisions = analyze_initial_scan_report({
            'cases': [{
                'case_id': 'case-0001',
                'label': 'stretched dimer',
                'variables': {'bond_length': 3.2},
                'request': {'task_type': 'molecular', 'method': 'hf'},
                'task_report': {
                    'execution_status': 'unconverged',
                    'analysis_summary': 'The mean-field reference did not converge.',
                    'structured_results': {
                        'task_type': 'molecular',
                        'method': 'hf',
                        'active_space': {
                            'enabled': True,
                            'selection_method': 'chemical_valence',
                            'ncas': 12,
                            'nelecas': 12,
                            'orbital_indices': list(range(18, 30)),
                            'initial_mo_coeff': [[1.0]],
                            'approved': False,
                            'audit_summary': {'ncas_nelecas_consistent': True},
                        },
                    },
                },
            }],
            'comparison_table': [{
                'case_id': 'case-0001',
                'label': 'stretched dimer',
                'status': 'unconverged',
                'method': 'hf',
            }],
        })

        decision = decisions[0]
        self.assertEqual(decision['active_space_contract']['ncas'], 12)
        self.assertEqual(decision['active_space_contract']['nelecas'], 12)
        self.assertIn('review_active_space', decision['tags'])
        self.assertTrue(any('preserve it' in reason for reason in decision['reasons']))

    def test_molecular_refined_plan_carries_casscf_active_space_without_auto_approval(self):
        refined = build_refined_plan_from_decisions({
            'name': 'adaptive-h2-refined',
            'objective': 'refine molecular method',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 2.5',
                'basis': 'sto-3g',
                'method': 'hf',
                'ncas': 2, 'nelecas': 2, 'orbital_indices': [0, 1], 'active_space_approved': True,
                'restricted': False, 'outputs': ['energy'], 'sc_nevpt2': False,
            },
            'observables': ['energy'],
        }, [
            {
                'case_id': 'case-0001',
                'label': 'base',
                'variables': {},
                'initial_scan_status': 'succeeded',
                'initial_scan_method': 'mp2',
                'level': 'strong',
                'score': 0.82,
                'recommended_method': 'casscf',
                'recommended_solver': 'casscf',
                'active_space_contract': {
                    'enabled': True,
                    'selection_method': 'manual',
                    'ncas': 4,
                    'nelecas': 4,
                    'orbital_indices': [1, 2, 3, 4],
                    'approved': False,
                },
                'tags': ['strong', 'requires_active_space_approval'],
                'reasons': ['ActiveSpaceAudit proposed CAS(4, 4); user approval is required before CASSCF.'],
            },
        ])

        plan = refined['refined_plan']
        self.assertEqual(plan['system_type'], 'molecular')
        self.assertTrue(plan['resource_policy'])
        self.assertTrue(plan['cost_estimate'])
        request = plan['cases'][0]['request']
        self.assertEqual(request['method'], 'casscf')
        self.assertTrue(request['restricted'])
        self.assertIsNone(request['xc'])
        self.assertEqual(request['analysis']['outputs'], ['energy', 'homo_lumo', 'dipole'])
        self.assertEqual(request['active_space']['selection_method'], 'manual')
        self.assertEqual(request['active_space']['ncas'], 4)
        self.assertEqual(request['active_space']['nelecas'], 4)
        self.assertEqual(request['active_space']['orbital_indices'], [1, 2, 3, 4])
        self.assertFalse(request['active_space']['approved'])
        task = task_spec_from_partial(molecular_execution_request(request))
        compiled = task.active_space
        self.assertEqual((compiled.ncas, compiled.nelecas, compiled.orbital_indices), (4, 4, [1, 2, 3, 4]))
        self.assertFalse(compiled.approved)
        self.assertEqual(task.analysis.outputs, request['analysis']['outputs'])
        self.assertTrue(task.post_cas.sc_nevpt2.enabled)
        # Default routing policy adds SC-NEVPT2 on routed CAS points.
        self.assertTrue(request['post_cas']['sc_nevpt2']['enabled'])
        self.assertEqual(refined['decision_log'][0]['recommended_method'], 'casscf')
        self.assertEqual(refined['decision_log'][0]['active_space_contract']['ncas'], 4)
        self.assertEqual(refined['decision_log'][0]['reference_transition']['source_reference'], 'unrestricted')
        self.assertEqual(refined['decision_log'][0]['reference_transition']['target_reference'], 'rhf_spin_adapted')

    def test_refined_outputs_follow_the_selected_solver_and_exclude_display_fields(self):
        spec = {
            'system_type': 'molecular', 'study_mode': 'adaptive',
            'base_task': {'atom': 'H 0 0 0; H 0 0 $r', 'method': 'hf', 'basis': 'sto-3g'},
            'sweep': {'r': [0.74, 1.6]},
            'observables': ['energy', 'reference_energy', 'excited_states'],
        }
        probe = build_adaptive_initial_scan_plan(spec)
        self.assertNotIn('excited_states', probe['initial_scan_plan']['observables'])
        plan = build_refined_plan_from_decisions(spec, [
            {'case_id': f'case-{index:04d}', 'variables': {'r': distance}, 'recommended_method': method}
            for index, (distance, method) in enumerate(zip(spec['sweep']['r'], ['hf', 'fci']), 1)
        ])['refined_plan']
        self.assertEqual(plan['observables'], spec['observables'])
        for index, case in enumerate(plan['cases']):
            outputs = case['request']['analysis']['outputs']
            self.assertNotIn('reference_energy', outputs)
            self.assertEqual('excited_states' in outputs, bool(index))

        spec['base_task'].update(method='fci', solver={'name': 'fci', 'options': {'nroots': 3}},
                                 active_space={'target_solver': 'block2'})
        spec['sweep']['r'] = [0.74]
        probe = build_adaptive_initial_scan_plan(spec)['initial_scan_plan']['cases'][0]['request']
        self.assertNotIn('solver', probe)
        self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')
        self.assertNotIn('nroots', probe['active_space'].get('target_solver_options', {}))
        decision = {'case_id': 'case-0001', 'variables': {'r': 0.74}, 'recommended_method': 'fci'}
        plan = build_refined_plan_from_decisions(spec, [decision])['refined_plan']
        self.assertEqual(plan['cases'][0]['request']['solver'], spec['base_task']['solver'])
        self.assertEqual(plan['cost_estimate']['cases'][0]['nroots'], 3)

    def test_single_reference_refinement_drops_cas_solver_from_target_request(self):
        refined = build_refined_plan_from_decisions({
            'name': 'adaptive-cc-refined',
            'objective': 'route a weak-correlation point to CCSD(T)',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'preset': 'balanced'}},
                'restricted': True,
            },
            'observables': ['energy'],
        }, [{
            'case_id': 'case-0001',
            'label': 'equilibrium',
            'variables': {},
            'initial_scan_status': 'succeeded',
            'level': 'weak',
            'recommended_method': 'ccsd_t',
            'tags': ['weak'],
            'reasons': [],
        }])

        request = refined['refined_plan']['cases'][0]['request']
        self.assertEqual(request['method'], 'ccsd_t')
        self.assertNotIn('solver', request)
        self.assertFalse(request['active_space']['enabled'])

    def test_large_active_space_routes_to_block2_dmrg_casscf_with_review(self):
        refined = build_refined_plan_from_decisions({
            'name': 'adaptive-large-cas',
            'objective': 'route a large active space',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'H 0 0 0; H 0 0 1.5',
                'basis': 'sto-3g',
                'method': 'mp2',
                'restricted': False,
            },
            'observables': ['energy'],
        }, [{
            'case_id': 'case-0001',
            'variables': {},
            'level': 'strong',
            'recommended_method': 'casscf',
            'active_space_contract': {
                'enabled': True,
                'selection_method': 'manual',
                'ncas': 16,
                'nelecas': 2,
                'orbital_indices': list(range(16)),
                'approved': False,
                'method_recommendation': {
                    'recommended_next_step': 'block2_dmrg_casci',
                },
            },
            'tags': ['strong', 'requires_active_space_approval'],
        }], {
            'active_space_solver': 'block2_dmrg',
            'active_space_orbital_processing': {
                'enabled': True,
                'localization_method': 'boys',
                'localization_scope': 'active_space',
                'orbital_ordering': 'fiedler',
            },
        })

        request = refined['refined_plan']['cases'][0]['request']
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver']['name'], 'block2_dmrg')
        self.assertEqual(request['solver']['options']['preset'], 'balanced')
        self.assertTrue(request['solver']['options']['save_mps'])
        self.assertEqual(request['orbital_processing'], {
            'enabled': True,
            'localization_method': 'boys',
            'localization_scope': 'active_space',
            'localization_occupation_thresholds': [],
            'frozen_orbital_indices': [],
            'continuation_policy': 'project_all',
            'use_natural_orbitals': False,
            'orbital_ordering': 'fiedler',
            'orbital_order': [],
        })
        self.assertIn('entanglement_diagnostics', request['analysis']['outputs'])
        self.assertIn('symmetry_analysis', request['analysis']['outputs'])
        self.assertFalse(request['active_space']['approved'])
        decision = refined['decision_log'][0]
        self.assertEqual(decision['recommended_method'], 'casscf')
        self.assertEqual(decision['recommended_solver'], 'block2_dmrg')
        estimate = refined['refined_plan']['cost_estimate']['cases'][0]
        self.assertEqual(estimate['estimation_model'], 'block2_dmrg_sweep_proxy')
        self.assertEqual(estimate['bond_dimension'], 500)
        self.assertEqual(estimate['sweeps'], 10)
        request['solver']['options']['preset'] = 'screening'
        items = active_space_approval_items({'adaptive': refined}, 'refined')
        self.assertIn('max bond dimension=200; sweeps=8', items[0]['detail'])

    def test_molecular_refined_open_shell_casscf_uses_rohf_and_preserves_requested_nevpt2(self):
        refined = build_refined_plan_from_decisions({
            'name': 'adaptive-oh-refined',
            'objective': 'route open-shell strong correlation',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'O 0 0 0; H 0 0 1.0',
                'basis': 'sto-3g',
                'method': {'name': 'mp2', 'restricted': False},
                'system': {'spin': 1},
                'post_cas': {'sc_nevpt2': {'enabled': True, 'root': 0, 'density_fit': True}},
            },
            'observables': ['energy'],
        }, [{
            'case_id': 'case-0001',
            'variables': {},
            'level': 'strong',
            'recommended_method': 'casscf',
            'active_space_contract': {
                'enabled': True,
                'selection_method': 'manual',
                'ncas': 3,
                'nelecas': [2, 1],
                'orbital_indices': [2, 3, 4],
                'approved': False,
            },
        }])

        request = refined['refined_plan']['cases'][0]['request']
        transition = refined['decision_log'][0]['reference_transition']
        self.assertTrue(request['restricted'])
        self.assertTrue(request['post_cas']['sc_nevpt2']['enabled'])
        self.assertEqual(transition['source_method'], 'mp2')
        self.assertEqual(transition['source_reference'], 'unrestricted')
        self.assertEqual(transition['target_reference'], 'rohf_spin_adapted')

    def test_active_space_contract_carries_bounded_expansion_evidence(self):
        contract = _active_space_contract_from_case_report({
            'task_report': {
                'structured_results': {
                    'active_space': {
                        'ncas': 2,
                        'nelecas': 2,
                        'orbital_indices': [1, 2],
                        'initial_mo_coeff': [[1.0, 0.0], [0.0, 1.0]],
                        'audit': {
                            'selected_candidate_method': 'chemical_valence',
                            'candidate_active_spaces': [{
                                'method': 'chemical_valence',
                                'status': 'available',
                                'ncas': 2,
                                'estimated_nelecas': 2,
                                'target_summary': {
                                    'primary_targets': ['H 1s'],
                                    'primary_orbital_count': 2,
                                    'primary_electron_count': 2,
                                },
                            }],
                            'ncas_nelecas_consistency': {'consistent': True},
                            'orbitals': [
                                {'index': 0, 'occupation': 2.0, 'occupation_alpha': 1.0, 'occupation_beta': 1.0},
                                {'index': 1, 'occupation': 1.0, 'occupation_alpha': 1.0, 'occupation_beta': 0.0},
                                {'index': 2, 'occupation': 1.0, 'occupation_alpha': 1.0, 'occupation_beta': 0.0},
                                {'index': 3, 'occupation': 0.0, 'occupation_alpha': 0.0, 'occupation_beta': 0.0},
                            ],
                        },
                    },
                },
            },
        })

        self.assertEqual(contract['expansion_evidence']['orbital_count'], 4)
        self.assertEqual(contract['expansion_evidence']['orbitals'][0]['occupation_alpha'], 1.0)
        self.assertEqual(contract['expansion_evidence']['orbital_mapping'], 'unrestricted_index_proxy')
        self.assertEqual(contract['initial_mo_coeff'], [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(contract['candidate_provenance']['method'], 'chemical_valence')
        self.assertEqual(
            contract['candidate_provenance']['target_summary']['primary_orbital_count'],
            2,
        )

    def test_refined_plan_estimates_cost_with_the_original_resource_policy(self):
        refined = build_refined_plan_from_decisions({
            'name': 'adaptive-cost-refined',
            'objective': 'review refined FCI cost',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'mp2'},
            'sweep': {'U': [4]},
            'observables': ['energy'],
            'resource_policy': {'total_work_review_threshold': 1, 'review_work_estimates': True},
        }, [
            {
                'case_id': 'case-0001',
                'variables': {'U_value': 4},
                'recommended_solver': 'fci',
                'recommended_method': 'fci',
                'tags': [],
                'reasons': [],
            },
        ])

        plan = refined['refined_plan']
        self.assertEqual(plan['resource_policy']['total_work_review_threshold'], 1)
        self.assertTrue(plan['cost_estimate']['approval_required'])
        self.assertFalse(plan['cost_estimate']['approved'])
