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
    def test_default_policy_corrects_routed_cas_with_sc_nevpt2(self):
        self.assertEqual(DEFAULT_MOLECULAR_METHOD_POLICY['strong_post_cas'], 'sc_nevpt2')
        refined = build_refined_plan_from_decisions(stretched_h2_spec(), [strong_decision()])
        request = refined['refined_plan']['cases'][0]['request']
        self.assertEqual(request['method'], 'casscf')
        self.assertTrue(sc_nevpt2_enabled(request))

    def test_policy_none_keeps_bare_casscf(self):
        refined = build_refined_plan_from_decisions(
            stretched_h2_spec(), [strong_decision()],
            {'molecular_method_policy': {'strong_post_cas': 'none'}},
        )
        self.assertFalse(sc_nevpt2_enabled(refined['refined_plan']['cases'][0]['request']))

    def test_unknown_post_cas_correction_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'strong_post_cas'):
            build_refined_plan_from_decisions(
                stretched_h2_spec(), [strong_decision()],
                {'molecular_method_policy': {'strong_post_cas': 'caspt2'}},
            )

    def test_block2_dmrg_route_never_requests_sc_nevpt2(self):
        request = {'method': 'casscf', 'solver': {'name': 'block2_dmrg', 'options': {}},
                   'post_cas': {'sc_nevpt2': {'enabled': True}}}
        apply_strong_post_cas_correction(request, 'sc_nevpt2')
        self.assertFalse(sc_nevpt2_enabled(request))

    def test_review_promotion_from_cc_applies_policy_correction(self):
        request = {'method': 'ccsd', 'post_cas': {'sc_nevpt2': {'enabled': False}}}
        _configure_casscf(request, ACTIVE_SPACE, approved=False)
        self.assertEqual(request['method'], 'casscf')
        self.assertTrue(sc_nevpt2_enabled(request))

    def test_review_approval_keeps_the_planned_correction(self):
        for planned in (True, False):
            request = {'method': 'casscf', 'post_cas': {'sc_nevpt2': {'enabled': planned}}}
            _configure_casscf(request, ACTIVE_SPACE, approved=True)
            self.assertIs(sc_nevpt2_enabled(request), planned)


if __name__ == '__main__':
    unittest.main()
