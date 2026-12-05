"""Study construction must preserve the explicitly selected model provider."""

import copy
import unittest

from computational_study_agent.adaptive.refinement import (
    _build_model_refined_plan_from_decisions, _runtime_recovery_request,
)
from computational_study_agent.planner import build_study_plan
from computational_study_agent.retry import RetryAction, compile_retry
from tests.pyscf_agent.test_libdmet2_model_routing import model_request


def study_spec():
    request = model_request()
    return {'name': 'provider-propagation', 'system_type': 'model_hamiltonian',
            'base_model_spec': request['model_hamiltonian']['spec'],
            'base_task': {'solver': request['solver'], 'embedding': request['embedding']},
            'sweep': {'U': [2], 'V': [0.4]}, 'observables': ['energy']}


class ModelProviderPropagationTests(unittest.TestCase):
    def test_static_expansion_copies_selector_without_changing_legacy_defaults(self):
        source = study_spec()
        plan = build_study_plan(source)
        self.assertEqual(plan.cases[0].request['embedding'], {'provider': 'libdmet2'})
        plan.cases[0].request['embedding']['provider'] = 'libdmet'
        self.assertEqual(source['base_task']['embedding']['provider'], 'libdmet2')
        source['base_task'].pop('embedding')
        self.assertNotIn('embedding', build_study_plan(source).cases[0].request)

    def test_case_design_inherits_provider_and_allows_explicit_override(self):
        source = study_spec()
        source['sweep'] = {}
        source['case_design'] = {
            'mode': 'cases',
            'template': {'operations': [{'op': 'set_global_parameter', 'parameter': 'U', 'value': 2}]},
            'cases': [
            {'label': 'native', 'request_updates': {'embedding': {'enabled': False}}},
            {'label': 'legacy', 'request_updates': {'embedding': {'provider': 'libdmet'}}},
            ],
        }
        plan = build_study_plan(source)
        self.assertEqual(plan.cases[0].request['embedding'], {'provider': 'libdmet2', 'enabled': False})
        self.assertEqual(plan.cases[1].request['embedding']['provider'], 'libdmet')

    def test_selected_retry_and_runtime_recovery_keep_provider(self):
        plan = build_study_plan(study_spec())
        case = plan.cases[0]
        action = RetryAction(plan.study_id, [case.case_id],
                            {case.case_id: {'solver.options.max_iterations': 2}}, 'fixture')
        subset, _, _ = compile_retry(plan, action)
        self.assertEqual(subset.cases[0].request['embedding']['provider'], 'libdmet2')
        self.assertEqual(subset.cases[0].request['solver']['options']['max_iterations'], 2)
        recovered = _runtime_recovery_request(case.request)
        self.assertEqual(recovered['embedding']['provider'], 'libdmet2')
        self.assertEqual(case.request['embedding']['provider'], 'libdmet2')

    def test_refined_request_copy_does_not_lose_provider(self):
        plan = build_study_plan(study_spec())
        options = {'method_policy': {'weak': 'dmet'},
                   'model_solver_options': {'dmet': copy.deepcopy(plan.cases[0].request['solver']['options'])}}
        result = _build_model_refined_plan_from_decisions(plan, [
            {'case_id': plan.cases[0].case_id, 'variables': plan.cases[0].variables, 'recommended_solver': 'dmet'},
        ], options)
        self.assertEqual(result['cases'][0].request['embedding']['provider'], 'libdmet2')


if __name__ == '__main__':
    unittest.main()
