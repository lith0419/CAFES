from __future__ import annotations

import tempfile
import unittest.mock
from pathlib import Path

from pyscf_agent.backend.parsing import task_spec_from_partial
from pyscf_agent.backend.validation import _validate_strong_correlation_spec

from computational_study_agent.llm_planner import build_study_spec_from_goal
from tests.computational_study_agent.support import (
    StudyAgentTestCase,
    hubbard_dimer_spec,
    json_dumps,
    json_dumps_text,
    json_loads,
)
from computational_study_agent.web_api import handle_study_llm_draft_request
from computational_study_agent.wiki_retriever import build_wiki_evidence_pack, load_wiki_pages, retrieve_wiki_pages


class PlannerLlmAndWikiTests(StudyAgentTestCase):
    def test_predefined_size_check_can_be_drafted_from_a_periodic_dmet_scan(self):
        from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec

        model = _periodic_honeycomb_spec(4, 4)
        seed = {
            'name': 'production', 'objective': 'Periodic honeycomb DMET',
            'system_type': 'model_hamiltonian', 'base_model_spec': model,
            'base_task': {'solver': 'dmet'},
            'sweep': {'U': [1, 8], 'V': [1]}, 'observables': ['energy'],
        }
        preflight = {
            'name': 'periodic size preflight', 'objective': 'Periodic KUHF lattice-size check',
            'system_type': 'model_hamiltonian', 'base_model_spec': model,
            'base_task': {'solver': 'kuhf'}, 'observables': ['energy'],
            'lattice_size_convergence': {
                'enabled': True, 'parameter_points': [{'U': 1, 'V': 1}, {'U': 8, 'V': 1}],
            },
        }

        def post(_url, body, _headers, _timeout):
            context = json_loads(body['messages'][1]['content'].encode())
            schema = context['study_spec_schema']['properties']
            self.assertIn('lattice_size_convergence', schema)
            contracts = context['registry_contracts']
            self.assertIn('kuhf', [row['id'] for row in contracts['model_hamiltonian.solver']])
            self.assertIn('lattice_size_convergence', [row['id'] for row in contracts['study.policy']])
            self.assertIn('finite k-mesh convergence', context['wiki_evidence'])
            self.assertEqual(context['seed_study_spec']['base_task'], {'solver': 'dmet'})
            return {'choices': [{'message': {'parsed': preflight}}]}

        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://periodic-size-check.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'test',
        }):
            draft = build_study_spec_from_goal(
                'Check finite k-mesh convergence with periodic KUHF before the periodic DMET scan.',
                seed_spec=seed, http_post=post,
            )
        self.assertTrue(draft['lattice_size_convergence']['enabled'])
        self.assertEqual(
            draft['lattice_size_convergence']['parameter_points'],
            preflight['lattice_size_convergence']['parameter_points'],
        )
        self.assertFalse(draft.get('sweep'))

    def test_translated_v_prompt_uses_current_registry_and_published_wiki(self):
        from tests.pyscf_agent.test_libdmet_dmet import _periodic_honeycomb_spec

        for provider, provider_evidence in ((None, ()), ('libdmet2', (
            '[Wiki Page: LibDMET2 Model DMET Workflow]', 'embedding.provider=libdmet2', 'Interacting-bath V',
        ))):
            seed = {
                'name': 'translated-v', 'objective': 'Scan U and V with translated DMET',
                'system_type': 'model_hamiltonian',
                'base_model_spec': _periodic_honeycomb_spec(4, 4),
                'base_task': {'solver': {'name': 'dmet', 'options': {
                    'execution_mode': 'translational', 'interacting_bath': False,
                    'impurity_shape': [1, 2],
                }}}, 'sweep': {'U': [2, 4], 'V': [0.5, 1]}, 'observables': ['energy'],
            }
            if provider:
                seed['base_task']['embedding'] = {'provider': provider}

            def post(_url, body, _headers, _timeout):
                context = json_loads(body['messages'][1]['content'].encode())
                evidence = context['wiki_evidence']
                for text in ('translation-equivalent Builder U+V', 'interacting_bath=false', *provider_evidence):
                    self.assertIn(text, evidence)
                for text in ('no_intersite_interaction', 'DMET with intersite V requires'):
                    self.assertNotIn(text, evidence)
                contracts = json_dumps_text(context['registry_contracts']).decode()
                self.assertIn('Omitted mode retains finite_graph for nonzero V', contracts)
                self.assertIn('Preserve an explicitly selected DMET execution_mode', body['messages'][0]['content'])
                self.assertEqual(context['seed_study_spec']['base_task'], seed['base_task'])
                return {'choices': [{'message': {'parsed': seed}}]}

            with self.subTest(provider=provider), unittest.mock.patch.dict('os.environ', {
                'PYSCF_AGENT_LLM_BASE_URL': 'https://translated-v-{0}.test/v1'.format(provider),
                'PYSCF_AGENT_LLM_MODEL': 'test',
            }):
                draft = build_study_spec_from_goal(
                    'Keep translational DMET and a noninteracting bath; scan U and V.',
                    seed_spec=seed, http_post=post,
                )
                self.assertEqual(draft['base_task'], seed['base_task'])

    def test_gateway_unavailable_response_format_falls_back_and_returns_full_plan(self):
        from pyscf_agent.request_builder.constants import _STRUCTURED_OUTPUT_SUPPORT
        from pyscf_agent.request_builder.llm import LLMHTTPError

        seed = {
            'name': 'gateway-scan', 'objective': 'Scan U and V',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'fci'},
            'sweep': {'U': [2, 4, 8, 16], 'V': [0.5, 1, 1.5, 2]},
            'observables': ['energy'],
        }
        calls = []

        def post(_url, body, _headers, _timeout):
            calls.append(body)
            if 'response_format' in body:
                raise LLMHTTPError(400, json_dumps_text({'error': {
                    'message': 'This response_format type is unavailable now (request_id: test)',
                    'type': 'invalid_request_error', 'param': None, 'code': 'invalid_request_error',
                }}).decode())
            return {'choices': [{'message': {'content': json_dumps_text(seed).decode()}}]}

        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://unavailable-format.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'test', 'PYSCF_AGENT_LLM_STRUCTURED_OUTPUT': 'auto',
        }), unittest.mock.patch.dict(_STRUCTURED_OUTPUT_SUPPORT, {}, clear=True), \
                unittest.mock.patch('computational_study_agent.llm_planner._default_http_post', side_effect=post):
            for _ in range(2):
                status, _, body = handle_study_llm_draft_request(json_dumps_text({
                    'goal': 'scan Hubbard U = [2,4,8,16] and V = [0.5, 1,1.5, 2]',
                    'study_spec': seed,
                }))
                self.assertEqual(status, 200, body)
                self.assertEqual(len(json_loads(body)['plan']['cases']), 16)
        self.assertEqual(len(calls), 3)
        self.assertIn('response_format', calls[0])
        for call in calls[1:]:
            self.assertNotIn('response_format', call)
            self.assertEqual(call['messages'], calls[0]['messages'])

    def test_planner_respects_explicit_structured_output_policy_over_cache(self):
        from pyscf_agent.request_builder.constants import _STRUCTURED_OUTPUT_SUPPORT
        from pyscf_agent.request_builder.llm import LLMHTTPError

        seed = {'name': 'test', 'objective': 'test', 'system_type': 'molecular',
                'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'},
                'observables': ['energy']}
        for policy, cached in [('false', True), ('true', False)]:
            post = unittest.mock.Mock(return_value={'choices': [{'message': {'parsed': seed}}]})
            if policy == 'true':
                post.side_effect = LLMHTTPError(400, 'unsupported response_format')
            with self.subTest(policy=policy), unittest.mock.patch.dict('os.environ', {
                'PYSCF_AGENT_LLM_BASE_URL': 'https://policy.test/v1',
                'PYSCF_AGENT_LLM_MODEL': 'test', 'PYSCF_AGENT_LLM_STRUCTURED_OUTPUT': policy,
            }), unittest.mock.patch.dict(_STRUCTURED_OUTPUT_SUPPORT,
                                         {'https://policy.test/v1|test': cached}, clear=True):
                if policy == 'true':
                    with self.assertRaises(LLMHTTPError):
                        build_study_spec_from_goal('test', http_post=post)
                else:
                    self.assertEqual(build_study_spec_from_goal('test', http_post=post)['name'], 'test')
                self.assertEqual(post.call_count, 1)
                self.assertEqual('response_format' in post.call_args.args[1], policy == 'true')

    def test_llm_planner_repairs_non_json_responses_without_losing_seed(self):
        seed = {
            'name': 'dmet-scan',
            'objective': 'Scan U and V with DMET',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': {'name': 'dmet', 'options': {
                'execution_mode': 'finite_graph', 'impurity_solver': 'fci',
            }}},
            'sweep': {'U': [1, 2, 3, 4], 'V': [0.1, 0.2, 0.3, 0.4]},
            'observables': ['energy'],
        }
        for content in ['Use finite_graph to preserve V.', '', None, '{"name":', '{"name": invalid}']:
            with self.subTest(content=content):
                calls = []

                def fake_post(_url, body, _headers, _timeout):
                    calls.append(body)
                    if len(calls) == 1:
                        return {'choices': [{'message': {'content': content}}]}
                    original = json_loads(body['messages'][1]['content'].encode())
                    self.assertEqual(original['seed_study_spec'], seed)
                    self.assertEqual(original['goal'], 'Keep all 16 cases and use finite_graph.')
                    self.assertEqual(body['messages'][-2]['content'], content or '')
                    return {'choices': [{'message': {'parsed': seed}}]}

                with unittest.mock.patch.dict('os.environ', {
                    'PYSCF_AGENT_LLM_BASE_URL': 'https://json-repair.test/v1',
                    'PYSCF_AGENT_LLM_MODEL': 'json-repair-model',
                }):
                    result = build_study_spec_from_goal(
                        'Keep all 16 cases and use finite_graph.',
                        seed_spec=seed, http_post=fake_post,
                    )
                self.assertEqual(len(calls), 2)
                self.assertEqual(result['base_model_spec'], seed['base_model_spec'])
                self.assertEqual(result['base_task'], seed['base_task'])
                self.assertEqual(result['sweep'], seed['sweep'])

    def test_llm_planner_stops_after_one_failed_json_or_contract_repair(self):
        incomplete_contract = {
            'schema': 'pyscf-agent.study-spec.v1', 'system_type': 'molecular',
        }
        pairs = [
            ('No JSON.', 'Still no JSON.'),
            (json_dumps(incomplete_contract).decode(), '{"name":'),
            ('No JSON.', json_dumps(incomplete_contract).decode()),
        ]
        for first, second in pairs:
            with self.subTest(first=first, second=second):
                post = unittest.mock.Mock(side_effect=[
                    {'choices': [{'message': {'content': first}}]},
                    {'choices': [{'message': {'content': second}}]},
                ])
                with unittest.mock.patch.dict('os.environ', {
                    'PYSCF_AGENT_LLM_BASE_URL': 'https://json-failure.test/v1',
                    'PYSCF_AGENT_LLM_MODEL': 'json-failure-model',
                }), self.assertRaisesRegex(ValueError, 'after one .*repair attempt'):
                    build_study_spec_from_goal('Scan H2.', http_post=post)
                self.assertEqual(post.call_count, 2)

    def test_llm_draft_does_not_turn_partial_json_into_a_default_single_case(self):
        seed = {
            'name': 'existing-dmet-scan',
            'objective': 'Keep the existing U/V scan',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': {'name': 'dmet', 'options': {
                'execution_mode': 'finite_graph', 'impurity_solver': 'fci',
            }}},
            'sweep': {'U': [1, 2, 3, 4], 'V': [0.1, 0.2, 0.3, 0.4]},
            'observables': ['energy'],
        }
        partials = [
            {},
            {'system_type': 'model_hamiltonian', 'base_task': seed['base_task']},
            {**seed, 'name': None},
            {key: value for key, value in seed.items() if key != 'sweep'},
            {**seed, 'sweep': {}, 'case_design': {'mode': 'cases', 'cases': []}},
        ]
        for partial in partials:
            with self.subTest(partial=partial):
                post = unittest.mock.Mock(side_effect=[
                    {'choices': [{'message': {'parsed': partial}}]},
                    {'choices': [{'message': {'parsed': seed}}]},
                ])
                with unittest.mock.patch.dict('os.environ', {
                    'PYSCF_AGENT_LLM_BASE_URL': 'https://preserve-scan.test/v1',
                    'PYSCF_AGENT_LLM_MODEL': 'preserve-scan-model',
                }), unittest.mock.patch(
                    'computational_study_agent.llm_planner._default_http_post', post,
                ):
                    status, _headers, body = handle_study_llm_draft_request(json_dumps({
                        'goal': 'Keep the scan and use finite_graph.', 'study_spec': seed,
                    }))
                result = json_loads(body)
                self.assertEqual(post.call_count, 2)
                self.assertEqual(status.value, 200, result)
                self.assertEqual(result['study_spec']['name'], seed['name'])
                self.assertEqual(result['study_spec']['sweep'], seed['sweep'])
                self.assertEqual(len(result['plan']['cases']), 16)

        # An intentional, explicitly represented single case remains supported.
        single = {**seed, 'sweep': {}, 'case_design': {
            'mode': 'cases', 'cases': [{'label': 'one selected point', 'variables': {}}],
        }}
        post = unittest.mock.Mock(return_value={'choices': [{'message': {'parsed': single}}]})
        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://preserve-scan.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'preserve-scan-model',
        }):
            result = build_study_spec_from_goal(
                'Replace the scan with one explicit point.', seed_spec=seed, http_post=post,
            )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(result['case_design'], single['case_design'])

    def test_failed_llm_revision_does_not_replace_existing_scan_with_local_fallback(self):
        for scan in [
            {'sweep': {'U': [1, 2, 3, 4], 'V': [0.1, 0.2, 0.3, 0.4]}},
            {'case_design': {
                'mode': 'grid', 'variables': {'U': [1, 2, 3, 4]},
                'template': {'operations': [
                    {'op': 'set_site_parameter', 'site': 0, 'parameter': 'U', 'value': '$U'},
                ]},
            }},
        ]:
            with self.subTest(scan=scan), unittest.mock.patch(
                'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
                side_effect=ValueError('LLM response does not contain a JSON object'),
            ):
                status, _headers, body = handle_study_llm_draft_request(json_dumps({
                    'goal': 'Keep the other points; set U = 4 for this case.',
                    'study_spec': {
                        'name': 'existing-model', 'objective': 'Keep the existing scan',
                        'system_type': 'model_hamiltonian',
                        'base_model_spec': hubbard_dimer_spec(),
                        'base_task': {'solver': 'fci'}, 'observables': ['energy'],
                        **scan,
                    },
                }))
            result = json_loads(body)
            self.assertEqual(status.value, 400)
            self.assertNotIn('study_spec', result)
            self.assertNotIn('plan', result)

    @staticmethod
    def _decorated_four_site_spec():
        spec = hubbard_dimer_spec()
        spec.update({
            'dimension': 2,
            'preset': 'honeycomb',
            'boundary': 'periodic',
            'nelec': [2, 2],
            'sites': [
                {'id': 0, 'x': 0, 'y': 0, 'epsilon': 0, 'U': 4, 'sublattice': 'a', 'basis_index': 0, 'cell_index': [0, 0]},
                {'id': 1, 'x': 1, 'y': 0, 'epsilon': 0, 'U': 4, 'sublattice': 'b', 'basis_index': 1, 'cell_index': [0, 0]},
                {'id': 2, 'x': 2, 'y': 0, 'epsilon': 0, 'U': 4, 'sublattice': 'a', 'basis_index': 0, 'cell_index': [1, 0]},
                {'id': 3, 'x': 3, 'y': 0, 'epsilon': 0, 'U': 4, 'sublattice': 'b', 'basis_index': 1, 'cell_index': [1, 0]},
            ],
            'bonds': [
                {'id': 0, 'source': 0, 'target': 1, 't': -1, 'V': 0},
                {'id': 1, 'source': 1, 'target': 2, 't': -1, 'V': 0},
                {'id': 2, 'source': 2, 'target': 3, 't': -1, 'V': 0},
                {'id': 3, 'source': 3, 'target': 0, 't': -1, 'V': 0, 'periodic': True},
            ],
        })
        return spec

    def test_planner_retrieves_wiki_from_the_study_without_exporting_registry(self):
        goal = 'Scan the Hubbard model with DMET in finite_graph mode.'
        seed = {
            'name': 'dmet-scan', 'objective': goal,
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': {'name': 'dmet', 'options': {
                'execution_mode': 'finite_graph', 'impurity_solver': 'fci',
            }}},
            'sweep': {'U': [2, 4]}, 'observables': ['energy'],
        }
        captured = {}

        def fake_post(_url, body, _headers, _timeout):
            captured.update(json_loads(body['messages'][1]['content'].encode()))
            return {'choices': [{'message': {'parsed': seed}}]}

        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://wiki-only.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'wiki-only-model',
        }), unittest.mock.patch(
            'computational_study_agent.llm_planner.build_wiki_evidence_pack',
            wraps=build_wiki_evidence_pack,
        ) as retrieve, unittest.mock.patch(
            'computational_study_agent.capabilities.StudyCapabilityView.as_dict',
            side_effect=AssertionError('Planner drafting must not export the registry'),
        ):
            result = build_study_spec_from_goal(goal, seed_spec=seed, http_post=fake_post)

        retrieve.assert_called_once()
        query = retrieve.call_args.args[0]
        self.assertIn(goal, query)
        self.assertIn('dmet', query)
        self.assertIn('finite_graph', query)
        self.assertNotIn('base_task', query)
        self.assertNotIn('options', query)
        self.assertNotIn('capability_registry', query)
        self.assertEqual(captured['seed_study_spec'], seed)
        self.assertEqual(captured['model_site_context']['site_count'], 2)
        self.assertIn('[Wiki Page:', captured['wiki_evidence'])
        self.assertIn('Model Hamiltonian Solver Support', captured['wiki_evidence'])
        self.assertNotIn('capability_registry', captured)
        self.assertNotIn('platform_catalog', captured)
        self.assertIn('base_task', captured['study_spec_schema']['required'])
        self.assertIn('Local PySCF Agent Wiki Rules', captured['wiki_evidence'])
        self.assertEqual(result['name'], seed['name'])
        self.assertEqual(result['sweep'], seed['sweep'])

    def test_wiki_based_draft_still_rejects_an_unregistered_solver(self):
        candidate = {
            'name': 'unsupported-solver', 'objective': 'Scan the model',
            'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(),
            'base_task': {'solver': 'MadeUp-Solver'},
            'sweep': {'U': [2, 4]}, 'observables': ['energy'],
        }
        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://wiki-validation.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'wiki-validation-model',
        }), unittest.mock.patch(
            'computational_study_agent.llm_planner._default_http_post',
            return_value={'choices': [{'message': {'parsed': candidate}}]},
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'Draft this scan.', 'study_spec': dict(candidate, base_task={'solver': 'fci'}),
            }))
        result = json_loads(body)
        self.assertEqual(status.value, 200, result)
        self.assertEqual(result['status'], 'needs_input')
        issue = next(item for item in result['validation_issues'] if item['code'] == 'unsupported_model_solver')
        self.assertIn('MadeUp-Solver', issue['message'])
        self.assertIn('fci', issue['message'])
        self.assertNotIn('plan', result)

    def test_planner_does_not_substitute_unregistered_scientific_choices(self):
        env = {'PYSCF_AGENT_LLM_BASE_URL': 'https://choices.test/v1', 'PYSCF_AGENT_LLM_MODEL': 'test'}
        candidate = {
            'name': 'coupled-cluster', 'objective': 'Compare coupled-cluster methods',
            'system_type': 'molecular', 'observables': ['energy'],
            'base_task': {'method': 'ccsd_t', 'basis': 'sto-3g', 'atom': 'H 0 0 0; H 0 0 0.74'},
        }
        with unittest.mock.patch.dict('os.environ', env):
            post = unittest.mock.Mock(return_value={'choices': [{'message': {'parsed': candidate}}]})
            with self.assertRaisesRegex(ValueError, 'CCSDT.*ccsd_t'):
                build_study_spec_from_goal('Compare CCSD(T) and CCSDT', http_post=post)
            post.assert_not_called()
            for seed in (
                dict(candidate, base_task={'method': 'CCSDT'}),
                dict(candidate, base_task={'method': '$level'}, sweep={'level': ['CCSDT']}),
                dict(candidate, case_design={'variables': {'level': ['CCSDT']}, 'mode': 'grid',
                     'template': {'request_updates': {'method': {'name': '$level'}}}}),
            ):
                with self.assertRaisesRegex(ValueError, 'CCSDT.*ccsd_t'):
                    build_study_spec_from_goal('Increase the number of cycles', seed_spec=seed, http_post=post)
            post.assert_not_called()
            revised = build_study_spec_from_goal(
                'Switch from CCSDT to CCSD(T)', seed_spec=dict(candidate, base_task={'method': 'CCSDT'}),
                http_post=post,
            )
            self.assertEqual(revised['base_task']['method'], 'ccsd_t')
            result = build_study_spec_from_goal('Use CCSD(T), not CCSDT', http_post=post)
            self.assertEqual(result['base_task']['method'], 'ccsd_t')
            for draft, expected in (
                ({'base_task': {'method': {'name': 'CCSDT'}}}, 'CCSDT.*ccsd_t'),
                ({'system_type': 'model_hamiltonian', 'sweep': {'solver': ['fci', 'Solver-X']}}, 'Solver-X.*fci'),
                (dict(candidate, case_design={'template': {'request_updates': {
                    'method': 'CustomMethod', 'max_cyle': 10,
                }}}), 'CustomMethod.*ccsd_t'),
            ):
                with self.subTest(draft=draft):
                    post = unittest.mock.Mock(return_value={'choices': [{'message': {'parsed': draft}}]})
                    with self.assertRaisesRegex(ValueError, expected):
                        build_study_spec_from_goal('Draft this scan.', http_post=post)
                    self.assertEqual(post.call_count, 1)

    def test_planner_repairs_an_incomplete_contract_once_and_keeps_the_selected_format(self):
        from pyscf_agent.request_builder.constants import _STRUCTURED_OUTPUT_SUPPORT

        def response(spec):
            return {'choices': [{'message': {'content': json_dumps_text(spec).decode()}}]}

        incomplete = {'schema': 'pyscf-agent.study-spec.v1', 'system_type': 'molecular'}
        complete = dict(incomplete, name='repaired-study', objective='scan a molecular coordinate',
                        base_task={'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf'},
                        observables=['energy'])
        env = {'PYSCF_AGENT_LLM_BASE_URL': 'https://repair.test/v1',
               'PYSCF_AGENT_LLM_MODEL': 'repair-model', 'PYSCF_AGENT_LLM_STRUCTURED_OUTPUT': 'auto'}
        for fallback in (False, True):
            with self.subTest(fallback=fallback), unittest.mock.patch.dict('os.environ', env), \
                    unittest.mock.patch.dict(_STRUCTURED_OUTPUT_SUPPORT, clear=True):
                invalid = dict(complete, base_task={'runtime': {'max_cyle': 30}}) if fallback else incomplete
                replies = [response(invalid), response(complete)]
                if fallback:
                    replies.insert(0, RuntimeError('LLM HTTP error 400: unsupported response_format json_schema'))
                post = unittest.mock.Mock(side_effect=replies)
                result = build_study_spec_from_goal('scan H2', http_post=post)
                self.assertEqual(result['name'], complete['name'])
                calls = [call.args[1] for call in post.call_args_list]
                self.assertEqual(['response_format' in call for call in calls],
                                 [True, False, False] if fallback else [True, True])
                repair = json_loads(calls[-1]['messages'][-1]['content'].encode())
                self.assertIn('max_cyle' if fallback else 'missing required field', repair['validation_error'])
                self.assertIn('max_cycle', repair['preferred_task_input_fields'])
                self.assertNotIn('runtime', repair['preferred_task_input_fields'])
                contexts = [json_loads(call['messages'][1]['content'].encode()) for call in calls]
                self.assertTrue(all(context == contexts[0] for context in contexts))
                self.assertNotIn('capability_registry', contexts[0])
                self.assertNotIn('platform_catalog', contexts[0])
                self.assertIn('name', contexts[0]['study_spec_schema']['required'])
                self.assertIn('[Wiki Page:', contexts[0]['wiki_evidence'])

    def test_llm_planner_receives_builder_declared_site_groups(self):
        captured = {}

        def fake_post(_url, body, _headers, _timeout):
            captured.update(json_loads(body['messages'][1]['content'].encode('utf-8')))
            return {
                'choices': [{
                    'message': {
                        'content': json_dumps_text({
                            'name': 'decorated-model-study',
                            'objective': 'scan one site group',
                            'system_type': 'model_hamiltonian',
                            'base_task': {'solver': 'fci'},
                            'base_model_spec': self._decorated_four_site_spec(),
                            'sweep': {'U': [1]},
                            'observables': ['energy'],
                        }).decode('utf-8'),
                    },
                }],
            }

        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'http://localhost:11434/v1',
            'PYSCF_AGENT_LLM_MODEL': 'test-model',
        }):
            build_study_spec_from_goal(
                'scan equivalent sites',
                seed_spec={
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': self._decorated_four_site_spec(),
                    'base_task': {'solver': 'fci'},
                    'observables': ['energy'],
                },
                http_post=fake_post,
            )

        context = captured['model_site_context']
        self.assertEqual(context['builder_declared_groups']['sublattice'], {
            'a': [0, 2],
            'b': [1, 3],
        })
        self.assertEqual(context['builder_declared_groups']['basis_index'], {
            '0': [0, 2],
            '1': [1, 3],
        })

    def test_grouped_site_updates_use_the_shared_native_operation_contract(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'honeycomb-sublattice-u-scan',
                    'objective': 'keep A at U=4 and scan B',
                    'system_type': 'model_hamiltonian',
                    'base_task': {'solver': 'fci'},
                    'base_model_spec': self._decorated_four_site_spec(),
                    'case_design': {
                        'mode': 'grid',
                        'variables': {'U_B': [1, 2, 4, 8, 16]},
                        'template': {
                            'operations': [
                                {
                                    'op': 'set_site_parameter',
                                    'sites': [0, 2],
                                    'parameter': 'U',
                                    'value': 4,
                                },
                                {
                                    'op': 'set_site_parameter',
                                    'sites': [1, 3],
                                    'parameter': 'U',
                                    'value': '$U_B',
                                },
                            ],
                        },
                    },
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'keep A at U=4 and scan B',
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        operations = payload['study_spec']['case_design']['template']['operations']
        self.assertEqual([operation['sites'] for operation in operations], [[0, 2], [1, 3]])
        self.assertTrue(all('site' not in operation for operation in operations))
        self.assertEqual(len(payload['plan']['cases']), 5)
        first_sites = payload['plan']['cases'][0]['model_spec']['sites']
        last_sites = payload['plan']['cases'][-1]['model_spec']['sites']
        self.assertEqual([site['U'] for site in first_sites], [4, 1, 4, 1])
        self.assertEqual([site['U'] for site in last_sites], [4, 16, 4, 16])


    def test_draft_uses_page_mode_only_for_supported_systems_without_an_explicit_mode(self):
        draft = {
            'name': 'n2', 'objective': 'Stretch N2', 'system_type': 'molecular',
            'base_task': {'atom': 'N 0 0 0; N 0 0 $bond', 'basis': 'sto-3g', 'method': 'hf'},
            'sweep': {'bond': [1.1, 2.0]}, 'observables': ['energy'],
        }
        for written, expected in (({}, 'adaptive'), ({'study_mode': 'static'}, 'static')):
            with self.subTest(written=written):
                payload = self._draft_from_answer({**draft, **written}, study_mode='adaptive')
                self.assertEqual(payload['study_spec']['study_mode'], expected)
                self.assertEqual(len(payload['plan']['cases']), 2)

        api_only = self._draft_from_answer(draft, study_mode='adaptive', seed_mode=False)
        self.assertEqual(api_only['study_spec']['study_mode'], 'adaptive')
        status, _, body = handle_study_llm_draft_request(json_dumps({
            'goal': 'Scan N2', 'study_mode': 'static', 'study_spec': {'study_mode': 'adaptive'},
        }))
        self.assertEqual(status.value, 400)
        self.assertIn('conflicts', json_loads(body)['error'])

        model = self._draft_from_answer({
            'name': 'hubbard', 'objective': 'Scan U', 'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(), 'base_task': {'solver': 'fci'},
            'sweep': {'U': [2, 4]}, 'observables': ['energy'],
        }, study_mode='adaptive')
        self.assertEqual(model['study_spec']['study_mode'], 'static')
        self.assertEqual(len(model['plan']['cases']), 2)

    def _draft_from_answer(self, spec, *, study_mode, seed_mode=True):
        page = {'name': 'molecular-study', 'objective': '', 'system_type': 'molecular', 'base_task': {},
                'observables': ['energy']}
        if seed_mode:
            page['study_mode'] = study_mode
        answer = {'choices': [{'message': {'content': json_dumps(spec).decode()}}]}
        with unittest.mock.patch.dict('os.environ', {
            'PYSCF_AGENT_LLM_BASE_URL': 'http://model.test', 'PYSCF_AGENT_LLM_MODEL': 'test',
        }), unittest.mock.patch('computational_study_agent.llm_planner._default_http_post', return_value=answer):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'draft a study', 'study_spec': page, 'study_mode': study_mode, 'adaptive': {},
            }))
        self.assertEqual(status.value, 200, body)
        return json_loads(body)

    def test_adaptive_draft_is_checked_like_the_study_that_build_plan_saves(self):
        # The spin target belongs to the CASSCF cases chosen after the HF scan.
        draft = {
            'name': 'n2', 'objective': 'Stretch N2', 'system_type': 'molecular',
            'base_task': {'atom': 'N 0 0 0; N 0 0 $bond', 'basis': 'sto-3g', 'method': 'hf',
                          'solver': {'name': 'fci', 'options': {'total_spin': 0}}},
            'sweep': {'bond': [1.1, 2.0]}, 'observables': ['energy'],
        }
        adaptive = self._draft_from_answer({**draft, 'study_mode': 'adaptive'}, study_mode='adaptive')
        self.assertEqual([case['request']['method'] for case in adaptive['plan']['cases']], ['hf', 'hf'])
        self.assertEqual(adaptive['study_spec']['base_task']['solver']['options'], {'total_spin': 0})
        # A static HF scan would run with the setting, so it is still rejected.
        static = self._draft_from_answer({**draft, 'study_mode': 'static'}, study_mode='adaptive')
        self.assertEqual(static['status'], 'needs_input')
        # An adaptive draft that cannot be planned comes back for review.
        broken = self._draft_from_answer(
            {**draft, 'study_mode': 'adaptive', 'sweep': {'other': [1.1, 2.0]}}, study_mode='adaptive')
        self.assertEqual(broken['status'], 'needs_input')
        self.assertEqual(broken['study_spec']['name'], 'n2')

    def test_invalid_resolved_site_group_preserves_the_draft_for_review(self):
        # A reference may look scalar in the template but resolve to a group.
        # Validate its value in the shared operation engine after substitution.
        draft = {
            'name': 'site-group-scan', 'objective': 'Scan selected sites',
            'system_type': 'model_hamiltonian',
            'base_model_spec': self._decorated_four_site_spec(),
            'base_task': {'solver': 'fci'}, 'observables': ['energy'],
            'case_design': {
                'mode': 'grid', 'variables': {'target': [0, [1, 3]]},
                'template': {'operations': [
                    {'op': 'set_site_parameter', 'site': '$target', 'parameter': 'U', 'value': 8},
                ]},
            },
        }
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={'study_spec': draft, 'wiki_evidence': {'pages': []}},
        ):
            status, _, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'Update selected sites',
            }))
        result = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(result['status'], 'needs_input')
        self.assertNotIn('plan', result)
        self.assertNotIn('error', result)
        self.assertEqual(result['study_spec']['case_design'], draft['case_design'])
        self.assertEqual(result['validation_issues'][0]['code'], 'study_plan_build_failed')
        self.assertIn('cases[1].operations[0]: site', result['validation_issues'][0]['message'])
        self.assertIn('use sites', result['validation_issues'][0]['message'])

        operation = draft['case_design']['template']['operations'][0]
        operation['sites'] = operation.pop('site')
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={'study_spec': draft, 'wiki_evidence': {'pages': []}},
        ):
            status, _, body = handle_study_llm_draft_request(json_dumps({'goal': 'Update selected sites'}))
        result = json_loads(body)
        self.assertEqual(status.value, 200, result)
        self.assertFalse(result['validation_issues'])
        cases = result['plan']['cases']
        self.assertEqual(len(cases), 2)
        self.assertEqual([s['U'] for s in cases[1]['model_spec']['sites']], [4, 8, 4, 8])

    def _draft_api(self, spec, goal, *, pages=None, **context):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={'study_spec': spec, 'wiki_evidence': {'pages': pages or []}},
        ):
            status, _, body = handle_study_llm_draft_request(json_dumps({
                'goal': goal, 'locale': 'en', **context,
            }))
        self.assertEqual(status.value, 200, body)
        return json_loads(body)

    def test_draft_api_expands_n2_scans_and_preserves_wiki_evidence(self):
        expression = '$(bond_factor * 1.09768)'
        template = f'N 0 0 0; N 0 0 {expression}'
        atom = 'N 0 0 0; N 0 0 1.09768'
        page = {'title': 'Molecular Method Selection Rules', 'slug': 'molecular-method-selection-rules'}
        for source, updates, factors, expected_atom, count, first, last in (
            ({'atom': atom, 'method': 'mp2'}, {'atom': template},
             {'start': 0.2, 'stop': 3.0, 'step': 0.2}, atom, 15, '0.219536', '3.29304'),
            ({'geometry': template, 'method': 'hf', 'restricted': True, 'charge': 0, 'spin': 0},
             {}, {'start': 0.8, 'stop': 4.0, 'step': 0.1}, template, 33, '0.878144', '4.39072'),
            ({'atom': [['N', [0, 0, 0]], ['N', [0, 0, 1.09768]]], 'method': 'mp2'},
             {'atom': [['N', [0, 0, 0]], ['N', [0, 0, expression]]]},
             [0.8, 4.0], atom, 2, '0.878144', '4.39072'),
        ):
            with self.subTest(source=source):
                payload = self._draft_api({
                    'name': 'n2-scan', 'objective': 'scan N2 bond length', 'system_type': 'molecular',
                    'base_task': dict(source, basis='sto-3g'),
                    'case_design': {
                        'mode': 'grid', 'variables': {'bond_factor': factors},
                        'template': {'request_updates': updates},
                    },
                    'observables': ['energy', 'homo_lumo', 'dipole'] if 'geometry' in source else ['energy'],
                }, 'Scan N2 bond stretching.', pages=[page])
                spec = payload['study_spec']
                self.assertEqual(spec['name'], 'n2-scan')
                self.assertEqual(payload['wiki_evidence']['pages'][0]['title'], page['title'])
                self.assertNotIn('geometry', spec['base_task'])
                self.assertEqual(spec['base_task']['atom'], expected_atom)
                cases = payload['plan']['cases']
                self.assertEqual(len(cases), count)
                self.assertEqual(cases[0]['request']['atom'], f'N 0 0 0; N 0 0 {first}')
                self.assertEqual(cases[-1]['request']['atom'], f'N 0 0 0; N 0 0 {last}')
                if count == 15:
                    self.assertEqual(spec['case_design']['variables']['bond_factor'],
                                     [i / 5 for i in range(1, 16)])

    def test_model_draft_inherits_the_model_but_requires_a_solver(self):
        seed = {
            'name': 'seed-model', 'objective': 'current model', 'system_type': 'model_hamiltonian',
            'base_model_spec': hubbard_dimer_spec(), 'base_task': {}, 'observables': ['energy'],
        }
        draft = {'name': 'model-parameter-sweep', 'objective': 'sweep U',
                 'sweep': {'U': [0, 4]}, 'observables': ['energy']}
        for context in ({}, {'adaptive': {'initial_scan_strategy': 'mp2'}},
                        {'study_mode': 'adaptive'}, {'study_mode': 'adaptive', 'adaptive': {}}):
            with self.subTest(context=context):
                payload = self._draft_api(dict(draft, system_type='model_hamiltonian'),
                                          'sweep U', study_spec=seed, **context)
                self.assertEqual(payload['status'], 'needs_input')
                self.assertIn('base_model_spec', payload['study_spec'])
                self.assertEqual(payload['study_spec'].get('study_mode', 'static'), 'static')
                self.assertEqual(payload['validation_issues'][0]['code'], 'missing_model_solver')
                self.assertIn('fci', payload['message'])
                self.assertIn('mp2', payload['message'])

        for goal, fields in (('use FCI', {'system_type': 'model_hamiltonian'}), ('exact diagonalization', {})):
            with self.subTest(goal=goal):
                payload = self._draft_api(dict(draft, base_task={'solver': 'fci'}, **fields),
                                          goal, study_spec=seed)
                self.assertNotEqual(payload.get('status'), 'needs_input')
                self.assertEqual(payload['study_spec']['base_task']['solver'], 'fci')
                self.assertEqual(payload['plan']['cases'][0]['request']['solver'], 'fci')

    def test_model_draft_preserves_the_seed_model_across_two_axes(self):
        base = {'system_type': 'model_hamiltonian', 'base_task': {'solver': 'fci'}, 'observables': ['energy']}
        payload = self._draft_api(
            dict(base, name='model-parameter-sweep', objective='sweep U and t',
                 sweep={'U': [1, 2, 3, 4], 't': [-2, -1, 0, 1, 2]}),
            'sweep U from 1 to 4, sweep t from -2 to 2, steps are 1',
            study_spec=dict(base, name='seed-model', objective='current model', base_model_spec=hubbard_dimer_spec()),
        )
        self.assertNotEqual(payload.get('status'), 'needs_input')
        self.assertIn('base_model_spec', payload['study_spec'])
        self.assertEqual(len(payload['plan']['cases']), 20)
        self.assertEqual(payload['plan']['cases'][0]['variables']['U'], 1)
        self.assertEqual(payload['plan']['cases'][0]['variables']['t'], -2)

    def test_study_llm_draft_rejects_operations_without_parameter_identity(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'hubbard-u-t-scan',
                    'objective': 'scan U and t',
                    'base_task': {'solver': 'fci'},
                    'system_type': 'model_hamiltonian',
                    'case_design': {
                        'mode': 'grid',
                        'variables': {
                            'U_value': [4, 8, 12, 16, 20],
                            't_value': [1.0, 0.5, 0.2],
                        },
                        'template': {
                            'operations': [
                                {'op': 'set_global_parameter', 'value': '$U_value'},
                                {'op': 'set_global_parameter', 'value': '$t_value'},
                            ],
                        },
                    },
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'Scan Hubbard U from 4 to 20 in steps of 4, t=[1.0, 0.5, 0.2], use exact diagonalization',
                'locale': 'en',
                'study_spec': {
                    'name': 'seed-model',
                    'objective': 'current Hubbard model',
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {},
                    'observables': ['energy'],
                },
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertNotIn('error', payload)
        self.assertEqual(payload['status'], 'needs_input')
        self.assertTrue(any(issue['code'] == 'missing_operation_parameter' for issue in payload['validation_issues']))
        self.assertNotIn('plan', payload)

    def test_study_llm_draft_api_reports_timeout_without_creating_a_replacement(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            side_effect=TimeoutError('The read operation timed out'),
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'sweep U = 1, 2',
                'locale': 'en',
                'study_spec': {
                    'name': 'seed-model',
                    'objective': 'current model',
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'fci'},
                    'observables': ['energy'],
                },
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 503)
        self.assertIn('timed out', payload['error'])
        self.assertNotIn('study_spec', payload)
        self.assertNotIn('plan', payload)

    def test_study_llm_draft_api_normalizes_total_electron_operations(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'mock-electron-scan',
                    'objective': 'scan total electrons',
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'fci'},
                    'case_design': {
                        'mode': 'grid',
                        'variables': {'N': [1, 2]},
                        'template': {
                            'operations': [
                                {'op': 'change_nelec', 'total_electrons': '$N'},
                            ],
                        },
                    },
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'scan total electrons from 1 to 2',
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(payload['plan']['cases'][0]['model_spec']['nelec'], [1, 0])
        self.assertEqual(payload['plan']['cases'][1]['model_spec']['nelec'], [1, 1])

    def test_study_llm_draft_api_returns_needs_input_for_invalid_draft(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'bad-defect-draft',
                    'objective': 'scan defect position',
                    'system_type': 'model_hamiltonian',
                    'base_model_spec': hubbard_dimer_spec(),
                    'base_task': {'solver': 'fci'},
                    'case_design': {
                        'mode': 'grid',
                        'variables': {'defect_site': [0, 1]},
                        'template': {
                            'operations': [
                                {'op': 'add_site_defect', 'epsilon_shift': -0.5},
                            ],
                        },
                    },
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'scan defect positions',
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(payload['status'], 'needs_input')
        self.assertTrue(any(item['code'] == 'missing_site_selector' for item in payload['validation_issues']))
        self.assertIn('study_spec', payload)
        self.assertNotIn('plan', payload)

    def test_direct_casscf_draft_prepares_active_space_probe_instead_of_fake_review(self):
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'h2-casscf-recalculation',
                    'objective': 'recalculate H2 with CASSCF',
                    'system_type': 'molecular',
                    'base_task': {
                        'atom': 'H 0 0 0; H 0 0 0.74',
                        'basis': 'sto-3g',
                        'method': 'casscf',
                        'restricted': True,
                    },
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'recalculate H2 with CASSCF',
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(payload['status'], 'active_space_probe')
        self.assertTrue(payload['active_space_probe_plan']['cases'])
        request = payload['active_space_probe_plan']['cases'][0]['request']
        self.assertEqual(request['method'], 'hf')
        probe_config = request['workflow']['module_config']['molecular.active_space_probe']
        self.assertEqual(probe_config['requested_strategy'], 'auto')
        self.assertEqual(probe_config['refinement_method'], 'mp2')
        self.assertFalse(request['active_space']['approved'])
        self.assertIsNone(request['active_space']['ncas'])
        self.assertIsNone(request['active_space']['nelecas'])
        self.assertEqual(request['active_space']['target_method'], 'casscf')
        self.assertFalse(payload['validation_issues'])
        self.assertNotIn('report', payload)

    def test_dmrg_casscf_bond_scan_probes_every_case_before_shared_review(self):
        bond_lengths = [1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2]
        llm_spec = {
            'name': 'chromium-dimer-dmrg-casscf-scan',
            'objective': 'Scan the chromium dimer with DMRG-CASSCF',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'Cr 0 0 0; Cr $bond_length 0 0',
                'basis': 'def2-tzvp',
                'charge': 0,
                'spin': 0,
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg'},
                'active_space': {
                    'enabled': True,
                    'selection_method': 'manual',
                    'ncas': 12,
                    'nelecas': 12,
                    'approved': False,
                },
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_length': bond_lengths},
                'template': {
                    'request_updates': {
                        'method': 'casscf',
                        'solver': {'name': 'block2_dmrg'},
                    },
                },
            },
            'observables': ['energy'],
        }
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': llm_spec,
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': (
                    'Scan chromium dimer from 1.2 Å to 3.2 Å, with a bond length '
                    'of 0.2 Å, use DMRG-CASSCF for all tasks, and use def2-tzvp'
                ),
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(payload['status'], 'active_space_probe')
        plan = payload['active_space_probe_plan']
        self.assertEqual(len(plan['cases']), len(bond_lengths))
        self.assertEqual(
            [case['variables']['bond_length'] for case in plan['cases']],
            bond_lengths,
        )
        self.assertTrue(all(case['request']['method'] == 'hf' for case in plan['cases']))
        self.assertTrue(all('solver' not in case['request'] for case in plan['cases']))
        self.assertTrue(all(
            case['request']['active_space']['target_solver'] == 'block2_dmrg'
            for case in plan['cases']
        ))
        self.assertTrue(all(
            case['request']['workflow']['modules'][0] == 'molecular.active_space_probe'
            for case in plan['cases']
        ))
        self.assertTrue(all(
            not _validate_strong_correlation_spec(
                task_spec_from_partial(case['request'])
            )
            for case in plan['cases']
        ))

    def test_incomplete_case_revision_is_rejected_without_rebuilding_seed(self):
        seed_spec = {
            'name': 'n2-bond-scan',
            'objective': 'Scan the N2 bond curve',
            'system_type': 'molecular',
            'base_task': {
                'atom': 'N 0 0 0; N 0 0 1.09768',
                'basis': 'sto-3g',
                'method': 'mp2',
                'restricted': False,
            },
            'case_design': {
                'mode': 'grid',
                'variables': {'bond_factor': [1.0, 1.6, 2.0]},
                'template': {
                    'request_updates': {
                        'atom': 'N 0 0 0; N 0 0 $(bond_factor * 1.09768)',
                    },
                },
            },
            'observables': ['energy', 'homo_lumo'],
        }
        with unittest.mock.patch(
            'computational_study_agent.web_api.build_study_spec_from_goal_with_evidence',
            return_value={
                'study_spec': {
                    'name': 'n2-method-revision',
                    'objective': 'change one point to CASSCF',
                    'system_type': 'molecular',
                    'base_task': {'method': 'casscf'},
                    'case_design': {'mode': 'cases', 'cases': []},
                    'observables': ['energy'],
                },
                'wiki_evidence': {'pages': []},
            },
        ):
            status, _headers, body = handle_study_llm_draft_request(json_dumps({
                'goal': 'You: scan N2 bond stretching\nPlanner Agent: plan ready\nYou: change the method of 1.6x to casscf',
                'study_spec': seed_spec,
                'locale': 'en',
            }))

        payload = json_loads(body)
        self.assertEqual(status.value, 200)
        self.assertEqual(payload['status'], 'needs_input')
        self.assertEqual(payload['study_spec']['case_design'], {'mode': 'cases', 'cases': []})
        self.assertNotIn('plan', payload)

    def test_wiki_retriever_finds_electron_count_rules(self):
        hits = retrieve_wiki_pages('scan total electrons from 1 to 15 and normalize nelec')
        titles = [hit.page.title for hit in hits[:4]]

        self.assertIn('Model Hamiltonian Electron Count Contract', titles)
        self.assertTrue(any('Backend Normalization for Electron Counts' == title for title in titles))

    def test_wiki_evidence_pack_is_prompt_ready(self):
        pack = build_wiki_evidence_pack('CASSCF active space density fitting roadmap support')
        titles = [page['title'] for page in pack['pages']]

        self.assertIn('Strong Correlation Roadmap Rules', titles)
        self.assertTrue(all(page.get('content') for page in pack['pages']))

    def test_packaged_wiki_is_used_outside_source_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            with unittest.mock.patch(
                'computational_study_agent.wiki_retriever._repo_root',
                return_value=Path(directory),
            ):
                pages = load_wiki_pages()

        self.assertTrue(pages)
        self.assertIn('Task Specification Contract', {page.title for page in pages})


class PlannerWikiRetrievalSwitchTests(StudyAgentTestCase):
    """The planner's wiki retrieval can be switched off for ablation studies."""

    seed = {'name': 'test', 'objective': 'test', 'system_type': 'molecular',
            'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'},
            'observables': ['energy']}

    def _plan(self, top_k):
        from computational_study_agent.llm_planner import build_study_spec_from_goal_with_evidence
        from pyscf_agent.request_builder.constants import _STRUCTURED_OUTPUT_SUPPORT
        post = unittest.mock.Mock(return_value={'choices': [{'message': {'parsed': self.seed}}]})
        env = {'PYSCF_AGENT_LLM_BASE_URL': 'https://switch.test/v1', 'PYSCF_AGENT_LLM_MODEL': 'test',
               'PYSCF_AGENT_LLM_STRUCTURED_OUTPUT': 'false'}
        if top_k is not None:
            env['PYSCF_AGENT_PLANNER_WIKI_TOP_K'] = top_k
        with unittest.mock.patch.dict('os.environ', env), \
                unittest.mock.patch.dict(_STRUCTURED_OUTPUT_SUPPORT, {}, clear=True):
            result = build_study_spec_from_goal_with_evidence('N2 dissociation curve with DMRG reference', http_post=post)
        import json
        prompt = json.dumps(post.call_args.args[1])
        return result, prompt

    def test_planner_evidence_and_prompt_follow_the_retrieval_limit(self):
        for limit, enabled in ((None, True), ('0', False)):
            with self.subTest(limit=limit):
                result, prompt = self._plan(limit)
                self.assertEqual(bool(result['wiki_evidence']['pages']), enabled)
                self.assertEqual('No local wiki rules were retrieved.' in prompt, not enabled)
        self.assertEqual(build_wiki_evidence_pack('DMET honeycomb', top_k=0)['pages'], [])

    def test_invalid_value_is_rejected(self):
        from computational_study_agent.llm_planner import planner_wiki_top_k
        for value in ('-1', 'all'):
            with self.subTest(value=value), unittest.mock.patch.dict(
                    'os.environ', {'PYSCF_AGENT_PLANNER_WIKI_TOP_K': value}):
                with self.assertRaises(ValueError):
                    planner_wiki_top_k()
