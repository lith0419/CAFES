from __future__ import annotations

import unittest

from computational_study_agent.adaptive.active_space_contracts import apply_strong_post_cas_correction
from computational_study_agent.adaptive.initial_scan import DEFAULT_MOLECULAR_METHOD_POLICY
from computational_study_agent.adaptive.refinement import build_refined_plan_from_decisions
from computational_study_agent.gates.review_actions import _configure_casscf

ACTIVE_SPACE = {
    'enabled': True,
    'selection_method': 'manual',
    'ncas': 4,
    'nelecas': 4,
    'orbital_indices': [1, 2, 3, 4],
    'approved': False,
}


def strong_decision():
    return {
        'case_id': 'case-0001',
        'label': 'base',
        'variables': {},
        'initial_scan_status': 'succeeded',
        'initial_scan_method': 'mp2',
        'level': 'strong',
        'score': 0.82,
        'recommended_method': 'casscf',
        'recommended_solver': 'casscf',
        'active_space_contract': dict(ACTIVE_SPACE),
        'tags': ['strong', 'requires_active_space_approval'],
        'reasons': ['ActiveSpaceAudit proposed CAS(4, 4); user approval is required before CASSCF.'],
    }


def stretched_h2_spec():
    return {
        'name': 'adaptive-h2-refined',
        'objective': 'refine molecular method',
        'system_type': 'molecular',
        'base_task': {'atom': 'H 0 0 0; H 0 0 2.5', 'basis': 'sto-3g', 'method': 'hf', 'restricted': False},
        'observables': ['energy'],
    }


def sc_nevpt2_enabled(request):
    return request['post_cas']['sc_nevpt2']['enabled']


class StrongPostCasPolicyTests(unittest.TestCase):
    def test_post_cas_policy_selects_the_correction_and_rejects_unknown_values(self):
        self.assertEqual(DEFAULT_MOLECULAR_METHOD_POLICY['strong_post_cas'], 'sc_nevpt2')
        for options, enabled in (({}, True), ({'molecular_method_policy': {'strong_post_cas': 'none'}}, False)):
            with self.subTest(options=options):
                refined = build_refined_plan_from_decisions(stretched_h2_spec(), [strong_decision()], options)
                request = refined['refined_plan']['cases'][0]['request']
                self.assertEqual(request['method'], 'casscf')
                self.assertIs(sc_nevpt2_enabled(request), enabled)
        with self.assertRaisesRegex(ValueError, 'strong_post_cas'):
            build_refined_plan_from_decisions(
                stretched_h2_spec(), [strong_decision()],
                {'molecular_method_policy': {'strong_post_cas': 'caspt2'}},
            )

    def test_several_casscf_states_run_without_the_automatic_correction(self):
        for label, updates, explicit, enabled in (
            ('observable', {'observables': ['energy', 'excited_states']}, False, False),
            ('nroots', {'solver': {'name': 'fci', 'options': {'nroots': 2}}}, False, False),
            ('explicit correction', {'observables': ['energy', 'excited_states']}, True, True),
        ):
            with self.subTest(label):
                spec = stretched_h2_spec()
                spec['observables'] = updates.get('observables', spec['observables'])
                if 'solver' in updates:
                    spec['base_task']['solver'] = updates['solver']
                if explicit:
                    spec['base_task']['post_cas'] = {'sc_nevpt2': {'enabled': True}}
                refined = build_refined_plan_from_decisions(spec, [strong_decision()], {})
                self.assertIs(sc_nevpt2_enabled(refined['refined_plan']['cases'][0]['request']), enabled)

    def test_block2_dmrg_route_never_requests_sc_nevpt2(self):
        request = {'method': 'casscf', 'solver': {'name': 'block2_dmrg', 'options': {}},
                   'post_cas': {'sc_nevpt2': {'enabled': True}}}
        apply_strong_post_cas_correction(request, 'sc_nevpt2')
        self.assertFalse(sc_nevpt2_enabled(request))

    def test_review_promotes_cc_with_correction_and_preserves_existing_cas_policy(self):
        for method, planned, approved, expected in (
            ('ccsd', False, False, True), ('casscf', True, True, True), ('casscf', False, True, False),
        ):
            with self.subTest(method=method, planned=planned):
                request = {'method': method, 'post_cas': {'sc_nevpt2': {'enabled': planned}}}
                _configure_casscf(request, ACTIVE_SPACE, approved=approved)
                self.assertEqual(request['method'], 'casscf')
                self.assertIs(sc_nevpt2_enabled(request), expected)


if __name__ == '__main__':
    unittest.main()
