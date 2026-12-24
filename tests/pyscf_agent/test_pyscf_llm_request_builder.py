from __future__ import annotations

import json
import os
import unittest
from unittest import mock

import pyscf_agent.request_builder as llm_request_builder
from pyscf_agent.request_builder import (
    build_model_hamiltonian_operations,
    build_prepared_request,
)
from pyscf_agent.request_builder.constants import (
    EXECUTION_FEEDBACK_PROMPT,
    RESULT_ANALYSIS_PROMPT,
    SYSTEM_PROMPT,
)


def _chat_response(content):
    if isinstance(content, dict):
        content = json.dumps(content)
    return {'choices': [{'message': {'content': content}}]}


def _draft_post(draft):
    response = _chat_response({'missing_fields': [], 'clarification_questions': [], **draft})
    return mock.Mock(return_value=response)


class LLMRequestBuilderTests(unittest.TestCase):
    def setUp(self):
        settings = mock.patch.dict(os.environ, {
            'PYSCF_AGENT_LLM_BASE_URL': 'https://example.test/v1',
            'PYSCF_AGENT_LLM_MODEL': 'demo-model',
            'PYSCF_AGENT_LLM_STRUCTURED_OUTPUT': 'auto',
            'PYSCF_AGENT_LLM_API_KEY': '',
        })
        settings.start()
        self.addCleanup(settings.stop)
        support = mock.patch.dict(llm_request_builder._STRUCTURED_OUTPUT_SUPPORT, clear=True)
        support.start()
        self.addCleanup(support.stop)

    def test_json_extraction_requires_a_valid_outer_object(self):
        from pyscf_agent.request_builder.llm import _extract_json_object

        for note in ['literal }', 'literal {', 'quoted "} with a \\ path', '${U}']:
            with self.subTest(note=note):
                payload = {'notes': note, 'nested': {'value': 4}}
                text = 'Here is the draft:\n```json\n' + json.dumps(payload) + '\n```'
                self.assertEqual(_extract_json_object(text), payload)

        for text in ['No draft yet.', '', '{"name":', '{bad: {"name": "nested"}}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                _extract_json_object(text)

    def test_llm_endpoint_accepts_base_or_full_endpoint(self):
        from pyscf_agent.request_builder.llm import _llm_endpoint

        base = 'https://example.test/v1'
        for suffix in ('', '/chat/completions', '/responses'):
            with self.subTest(suffix=suffix):
                self.assertEqual(_llm_endpoint(base + suffix), base + '/chat/completions')

    def test_model_operation_builder_uses_registered_site_operation_contract(self):
        post = mock.Mock(return_value=_chat_response({
            'operations': [{
                'op': 'set_site_parameter',
                'site': 1,
                'parameter': 'epsilon',
                'value': -0.5,
            }],
            'summary': 'Set site 1 onsite energy.',
            'clarification_questions': [],
        }))
        result = build_model_hamiltonian_operations(
            'Set site 1 energy to -0.5.',
            {
                'model': 'hubbard',
                'sites': [
                    {'id': 0, 'epsilon': 0.0, 'U': 4.0},
                    {'id': 1, 'epsilon': 0.0, 'U': 4.0},
                ],
                'bonds': [],
            },
            http_post=post,
        )

        self.assertEqual(result['operations'][0]['parameter'], 'epsilon')
        body = post.call_args.args[1]
        prompt_payload = json.loads(body['messages'][1]['content'])
        self.assertIn(
            'set_site_parameter',
            prompt_payload['capability_contract']['operation_names'],
        )
        self.assertIn('epsilon', prompt_payload['capability_contract']['site_parameters'])
        self.assertEqual(prompt_payload['model_context']['sites'][1]['id'], 1)

    def test_system_prompt_uses_shared_capability_text(self):
        self.assertIn('supported_outputs', SYSTEM_PROMPT)
        self.assertIn('capability_rules', SYSTEM_PROMPT)
        self.assertIn('Clarification questions must be concise English', SYSTEM_PROMPT)
        self.assertNotIn('method currently supports', SYSTEM_PROMPT)
        self.assertNotIn('"hf" | "dft"', SYSTEM_PROMPT)

    def test_llm_payload_and_schema_use_registry_capabilities(self):
        from pyscf_agent.request_builder.llm import _build_llm_payload

        payload = _build_llm_payload([], None, structured_output=True)

        self.assertEqual(payload['messages'][0], {'role': 'system', 'content': SYSTEM_PROMPT})
        user_payload = json.loads(payload['messages'][1]['content'])
        schema_properties = payload['response_format']['json_schema']['schema']['properties']

        self.assertIn('casci', user_payload['supported_methods'])
        self.assertIn('molecular_dynamics', user_payload['supported_jobs'])
        self.assertIn('ccsd_t', user_payload['supported_methods'])
        self.assertIn('density_fitting_auxbasis_recommendations', user_payload)
        self.assertIn('capability_rules', user_payload)
        self.assertIn('molecular.active_space_audit', user_payload['supported_workflow_modules'])
        self.assertIn('block2_dmrg', user_payload['supported_active_space_solvers'])
        self.assertIn('block2_dmrg', user_payload['supported_embedding_impurity_solvers'])
        self.assertTrue(any(
            'solver.options.impurity_solver' in rule
            and 'block2_dmrg' in rule
            for rule in user_payload['capability_rules']
        ))
        self.assertEqual(schema_properties['method']['enum'], user_payload['supported_methods'] + [None])
        self.assertEqual(
            schema_properties['solver']['properties']['name']['enum'],
            user_payload['supported_active_space_solvers'],
        )
        self.assertEqual(schema_properties['job']['enum'], user_payload['supported_jobs'] + [None])
        self.assertEqual(
            schema_properties['molecular_dynamics']['properties']['ensemble']['enum'],
            ['nve'],
        )
        self.assertEqual(
            schema_properties['orbital_processing']['properties']['localization_method']['enum'],
            user_payload['supported_orbital_processing_methods'],
        )
        self.assertEqual(
            schema_properties['active_space']['properties']['selection_method']['enum'],
            user_payload['supported_active_space_selection_methods'],
        )
        self.assertEqual(
            schema_properties['post_cas']['properties']['sc_nevpt2']['required'],
            ['enabled', 'root', 'density_fit'],
        )
        root_schema = schema_properties['post_cas']['properties']['sc_nevpt2']['properties']['root']
        self.assertEqual(root_schema['minimum'], 0)
        self.assertEqual(root_schema['maximum'], 0)
        self.assertEqual(
            schema_properties['workflow']['properties']['modules']['items']['enum'],
            user_payload['supported_workflow_modules'],
        )

    def test_structured_seed_requires_geometry_and_basis(self):
        complete_seed = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf'}
        prepared = build_prepared_request([], task_spec=complete_seed)
        self.assertEqual(prepared['status'], 'ready')
        self.assertEqual(prepared['source'], 'structured_seed')
        self.assertIn('"basis": "sto-3g"', prepared['request_text'])

        for missing_field in ('atom', 'basis'):
            with self.subTest(missing_field=missing_field):
                seed = {key: value for key, value in complete_seed.items() if key != missing_field}
                prepared = build_prepared_request([], task_spec=seed)

                self.assertEqual(prepared['status'], 'needs_clarification')
                self.assertEqual(prepared['missing_fields'], [missing_field])
                self.assertTrue(prepared['clarification_questions'])
                self.assertFalse(prepared['execution_request_text'])

    def test_prose_only_b3lyp_draft_cannot_become_ready(self):
        prompt = (
            'Compute the B3LYP/6-31G DFT single-point energy of neutral singlet H2O. '
            'Use the exact Cartesian coordinates in angstroms: O 0 0 0; H 0 -0.757 0.587; '
            'H 0 0.757 0.587. Request only the total energy.'
        )
        prepared = build_prepared_request(
            [{'role': 'user', 'content': prompt}],
            http_post=_draft_post({
                'request_summary': 'B3LYP/6-31G single-point energy for neutral singlet H2O',
                'request': 'Use B3LYP/6-31G and the supplied Cartesian coordinates.',
            }),
        )

        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertEqual(set(prepared['missing_fields']), {'atom', 'basis', 'method'})
        self.assertNotIn('method', prepared['structured_request'])
        self.assertFalse(prepared['execution_request_text'])

    def test_draft_cannot_default_an_explicit_method_functional_or_reference(self):
        h2 = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g'}
        prompt = 'Calculate the single-point energy for H 0 0 0; H 0 0 0.74 with STO-3G.'
        unspecified = build_prepared_request(
            [{'role': 'user', 'content': prompt}], http_post=_draft_post(h2),
        )
        self.assertEqual(unspecified['status'], 'ready')
        self.assertEqual(unspecified['structured_request']['method'], 'hf')

        for message, seed, draft, missing in (
            (prompt + ' Use MP2.', None, h2, 'method'),
            ('Use PBE for the single-point energy.', dict(h2, basis='6-31g', method='dft'),
             {'method': 'dft'}, 'xc'),
            ('Use UHF for the single-point energy.', h2, {'method': 'hf'}, None),
        ):
            with self.subTest(message=message):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': message}], task_spec=seed, http_post=_draft_post(draft),
                )
                self.assertEqual(prepared['status'], 'needs_clarification')
                self.assertFalse(prepared['execution_request_text'])
                if missing:
                    self.assertEqual(prepared['missing_fields'], [missing])
                    self.assertNotIn(missing, prepared['structured_request'])

    def test_explicit_method_must_match_the_seed_when_the_draft_omits_it(self):
        seed = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': '6-31g'}
        messages = [{'role': 'user', 'content': 'Use B3LYP for the single-point energy.'}]
        stale = build_prepared_request(
            messages, task_spec={**seed, 'method': 'hf'},
            http_post=_draft_post({}),
        )
        matching = build_prepared_request(
            messages, task_spec={**seed, 'method': 'dft', 'xc': 'b3lyp'},
            http_post=_draft_post({}),
        )

        self.assertEqual(stale['status'], 'needs_clarification')
        self.assertIn('method', stale['missing_fields'])
        self.assertFalse(stale['execution_request_text'])
        self.assertEqual(matching['status'], 'ready')
        self.assertEqual(matching['structured_request']['method'], 'dft')
        self.assertEqual(matching['structured_request']['xc'], 'b3lyp')

    def test_revision_requires_the_requested_replacement(self):
        seed = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': '6-31g', 'method': 'dft', 'xc': 'b3lyp'}
        for prompt, field, target in (
            ('Change the functional from B3LYP to PBE.', 'xc', 'pbe'),
            ('Use PBE instead of B3LYP.', 'xc', 'pbe'),
            ('Do not use B3LYP. Use PBE.', 'xc', 'pbe'),
            ('Use PBE, not B3LYP.', 'xc', 'pbe'),
            ('Use B3LYP. Actually use PBE.', 'xc', 'pbe'),
            ('Use B3LYP, then switch to PBE.', 'xc', 'pbe'),
            ('Change the basis from 6-31G to cc-pVDZ and keep B3LYP.', 'basis', 'cc-pvdz'),
            ('Switch from 6-31G(d,p) to 6-31G* with cc-pVDZ-JKFIT.', 'basis', '6-31g*'),
        ):
            with self.subTest(prompt=prompt):
                messages = [{'role': 'user', 'content': prompt}]
                stale = build_prepared_request(
                    messages, task_spec=seed, http_post=_draft_post({}),
                )
                corrected = build_prepared_request(
                    messages, task_spec=seed, http_post=_draft_post({field: target}),
                )

                self.assertEqual(stale['status'], 'needs_clarification')
                self.assertIn(field, stale['missing_fields'])
                self.assertFalse(stale['execution_request_text'])
                self.assertEqual(corrected['status'], 'ready')
                self.assertEqual(json.loads(corrected['execution_request_text'])[field], target)

    def test_single_request_cannot_silently_choose_one_comparison_target(self):
        seed = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': '6-31g', 'method': 'dft', 'xc': 'b3lyp'}
        for prompt, draft, field in (
            ('Compare B3LYP and PBE.', {'xc': 'pbe'}, 'xc'),
            ('Compute both MP2 and CCSD.', {'method': 'ccsd'}, 'method'),
            ('Compare 6-31G and cc-pVDZ.', {'basis': 'cc-pvdz'}, 'basis'),
        ):
            with self.subTest(prompt=prompt):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': prompt}], task_spec=seed, http_post=_draft_post(draft),
                )
                self.assertEqual(prepared['status'], 'needs_clarification')
                self.assertIn(field, prepared['missing_fields'])
                self.assertFalse(prepared['execution_request_text'])

    def test_qh9_profiles_keep_their_scf_and_sampling_settings(self):
        for prompt, settings, tolerance, stride, offset in (
            ('Run QH9-compatible MD for this molecule.', {'profile': 'qh9_relaxed_scf'}, 1e-8, 10, 9),
            ('Use QH9 SCF tolerance 1e-13 and save all 100 frames.',
             {'profile': 'qh9', 'steps': 100, 'sample_stride': 1, 'sample_offset': 0}, 1e-13, 1, 0),
        ):
            with self.subTest(profile=settings['profile']):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': prompt}],
                    task_spec={'atom': 'H 0 0 0; H 0 0 0.74'},
                    http_post=_draft_post({
                        'job': 'molecular_dynamics', 'molecular_dynamics': settings,
                        'request_summary': 'QH9 H2 molecular dynamics', 'request': prompt,
                    }),
                )
                self.assertEqual(prepared['status'], 'ready')
                request = prepared['structured_request']
                self.assertEqual(request['conv_tol'], tolerance)
                md = request['molecular_dynamics']
                self.assertEqual(md['profile'], settings['profile'])
                self.assertEqual((md['sample_stride'], md['sample_offset']), (stride, offset))
                if settings['profile'] == 'qh9_relaxed_scf':
                    for key, expected in {
                        'job': 'molecular_dynamics', 'method': 'dft', 'xc': 'b3lyp',
                        'basis': 'def2-svp', 'outputs': ['trajectory'], 'conv_tol_grad': 3.16e-5,
                        'grid_level': 3, 'diis_space': 8,
                    }.items():
                        self.assertEqual(request[key], expected, key)

    def test_llm_draft_supports_json_text_and_parsed_responses(self):
        summary = 'Calculate the B3LYP/6-31G single-point energy of water.'
        draft = {
            'atom': 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
            'basis': '6-31g',
            'method': 'dft',
            'xc': 'b3lyp',
            'job': 'single_point',
            'outputs': ['energy'],
            'request_summary': summary,
            'request': 'Calculate the single-point energy of water.',
            'missing_fields': [],
            'clarification_questions': [],
        }
        for field, value in (('content', json.dumps(draft)), ('parsed', draft)):
            with self.subTest(field=field):
                post = mock.Mock(return_value={'choices': [{'message': {field: value}}]})
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': 'Use B3LYP/6-31G for a water single point.'}],
                    http_post=post,
                )

                post.assert_called_once()
                self.assertEqual(post.call_args.args[1]['response_format']['type'], 'json_schema')
                if field == 'parsed':
                    self.assertTrue(prepared['llm_cache_scope'].endswith(':supported'))
                self.assertEqual(prepared['status'], 'awaiting_approval')
                self.assertEqual(prepared['source'], 'llm')
                self.assertEqual(prepared['structured_request']['method'], 'dft')
                self.assertEqual(prepared['structured_request']['xc'], 'b3lyp')
                self.assertEqual(prepared['structured_request']['request_summary'], summary)
                self.assertEqual(prepared['approval']['type'], 'structure')

    def test_coupled_cluster_method_is_distinct_from_a_cc_basis(self):
        atom = 'H 0 0 0; H 0 0 0.74'
        for prompt, seed, method, basis in (
            ('calculate H2 with cc-pvdz', {'method': 'hf'}, 'hf', 'cc-pvdz'),
            ('calculate H2 with CCSD(T)', {'basis': 'sto-3g'}, 'ccsd_t', 'sto-3g'),
            ('Use CCSD(T), not CCSDT.', {'basis': 'sto-3g'}, 'ccsd_t', 'sto-3g'),
            ('Use CCSDT. Actually use CCSD(T).', {'basis': 'sto-3g', 'method': 'CCSDT'}, 'ccsd_t', 'sto-3g'),
        ):
            with self.subTest(prompt=prompt):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': prompt}], task_spec={'atom': atom, **seed},
                    http_post=_draft_post({
                        'atom': atom, 'basis': basis, 'method': method, 'xc': None,
                        'job': 'single_point', 'outputs': ['energy'],
                    }),
                )
                self.assertEqual(prepared['structured_request']['basis'], basis)
                self.assertEqual(prepared['structured_request']['method'], method)
                self.assertEqual(prepared['status'], 'ready')

        for prompt in ('Calculate H2 with CCSDT.', 'Compare CCSD(T), FCI and CCSDT.', 'Use CCSDT instead of CCSD(T).'):
            with self.subTest(prompt=prompt):
                post = _draft_post({'method': 'ccsd_t'})
                prepared = build_prepared_request(
                    [], request=prompt, task_spec={'atom': atom, 'basis': 'sto-3g'}, http_post=post,
                )
                post.assert_not_called()
                self.assertEqual(prepared['status'], 'needs_clarification')
                self.assertEqual(prepared['structured_request']['method'], 'CCSDT')
                self.assertIn('Unsupported method "CCSDT"', prepared['clarification_questions'][0])
                self.assertFalse(prepared['execution_request_text'])

        for method, history in (('CCSDT', []), ({'name': 'CCSDT'}, [{'role': 'user', 'content': 'Use CCSD(T).'}])):
            with self.subTest(seed_method=method):
                post = _draft_post({'method': 'ccsd_t', 'max_cycle': 80})
                seed = {'atom': atom, 'basis': 'sto-3g', 'method': method}
                result = build_prepared_request(history, request='Set max_cycle to 80.', task_spec=seed, http_post=post)
                post.assert_not_called()
                self.assertEqual(result['status'], 'needs_clarification')
                self.assertEqual(result['structured_request']['method'], method)
                self.assertFalse(result['execution_request_text'])

    def test_dmrg_casscf_routes_through_active_space_probe(self):
        prepared = build_prepared_request(
            [{
                'role': 'user',
                'content': 'calculate a hydrogen molecule with standard geometry, using sto-3g and DMRG-CASSCF',
            }],
            task_spec={
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
            },
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg'},
                'xc': None,
                'job': 'single_point',
                'outputs': ['energy'],
                'active_space': {
                    'enabled': True,
                    'selection_method': 'avas',
                    'ncas': 2,
                    'nelecas': 2,
                    'orbital_indices': [0, 1],
                    'approved': False,
                },
                'workflow': {
                    'modules': [
                        'solver.block2.dmrg',
                        'solver.block2.bond_dimension_planning',
                    ],
                    'module_config': {
                        'solver.block2.dmrg': {'preset': 'balanced'},
                        'solver.block2.bond_dimension_planning': {},
                    },
                },
            }),
        )

        request = prepared['structured_request']
        probe = prepared['probe_request']
        self.assertEqual(prepared['status'], 'ready')
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver']['name'], 'block2_dmrg')
        self.assertIn('solver.block2.dmrg', request['workflow']['modules'])
        self.assertEqual(request['active_space']['selection_method'], 'avas')
        self.assertFalse(request['active_space']['approved'])
        self.assertNotIn('target_method', request['active_space'])
        self.assertEqual(probe['method'], 'hf')
        self.assertNotIn('solver', probe)
        self.assertFalse(probe['restricted'])
        self.assertEqual(probe['active_space']['selection_method'], 'occupation_window')
        self.assertEqual(probe['active_space']['target_method'], 'casscf')
        self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')
        self.assertEqual(
            probe['workflow']['modules'],
            [
                'molecular.active_space_probe',
                'molecular.active_space_probe_refinement',
            ],
        )
        self.assertEqual(
            probe['workflow']['module_config']['molecular.active_space_probe'],
            {
                'requested_strategy': 'auto',
                'probe_method': 'hf',
                'refinement_method': 'mp2',
                'occupation_window': [0.02, 1.98],
                'follow_scf_instability': True,
            },
        )
        self.assertEqual(
            probe['workflow']['module_config']['molecular.active_space_probe_refinement'],
            {'initial_method': 'hf', 'refinement_method': 'mp2'},
        )
        self.assertEqual(json.loads(prepared['request_text'])['method'], 'casscf')
        self.assertEqual(json.loads(prepared['execution_request_text'])['method'], 'hf')

    def test_multiroot_dmrg_casscf_options_survive_active_space_probe(self):
        prepared = build_prepared_request(
            [{
                'role': 'user',
                'content': 'calculate H2 with 2-root DMRG-CASSCF weights=[0.7,0.3]',
            }],
            task_spec={
                'atom': 'H 0 0 0; H 0 0 1.5',
                'basis': '6-31g',
            },
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 1.5',
                'basis': '6-31g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'nroots': 2, 'state_average_weights': [0.7, 0.3]}},
                'xc': None,
                'job': 'single_point',
                'outputs': ['energy', 'excited_states'],
                'active_space': None,
            }),
        )

        request = prepared['structured_request']
        probe = prepared['probe_request']
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver']['name'], 'block2_dmrg')
        self.assertEqual(request['solver']['options'], {
            'nroots': 2,
            'state_average_weights': [0.7, 0.3],
        })
        self.assertEqual(probe['method'], 'hf')
        self.assertNotIn('solver', probe)
        self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')
        self.assertEqual(probe['active_space']['target_solver_options'], {
            'nroots': 2,
            'state_average_weights': [0.7, 0.3],
        })

    def test_dmrg_casscf_target_survives_standard_structure_approval(self):
        prepared = build_prepared_request(
            [{
                'role': 'user',
                'content': 'calculate a hydrogen molecule with standard geometry, using sto-3g and DMRG-CASSCF',
            }],
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg'},
                'xc': None,
                'job': 'single_point',
                'outputs': ['energy'],
                'active_space': None,
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['approval']['type'], 'structure')
        request = prepared['structured_request']
        probe = prepared['approval']['probe_request']
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver']['name'], 'block2_dmrg')
        self.assertEqual(probe['method'], 'hf')
        self.assertNotIn('solver', probe)
        self.assertEqual(probe['active_space']['selection_method'], 'occupation_window')
        self.assertEqual(probe['active_space']['target_method'], 'casscf')
        self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')

    def test_structured_casscf_seed_without_active_space_builds_probe(self):
        seed = {
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'casscf',
        }
        prepared = build_prepared_request([], task_spec=seed)
        request = prepared['structured_request']
        probe = prepared['probe_request']
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver']['name'], 'fci')
        self.assertEqual(request['active_space']['selection_method'], 'manual')
        self.assertEqual(probe['method'], 'hf')
        self.assertNotIn('solver', probe)
        self.assertEqual(probe['active_space']['selection_method'], 'occupation_window')
        self.assertEqual(probe['active_space']['target_method'], 'casscf')
        self.assertEqual(probe['active_space']['target_solver'], 'fci')

        for alias, expected in (('Full CI', 'fci'), ('DMRG', 'block2_dmrg')):
            with self.subTest(alias=alias):
                result = build_prepared_request([], task_spec={**seed, 'method': {'name': 'CAS-SCF'}, 'solver': alias})
                self.assertEqual(result['probe_request']['active_space']['target_solver'], expected)
        for field in ('method', 'solver'):
            with self.subTest(field=field):
                invalid = build_prepared_request([], task_spec={**seed, field: 'CCSDT'})
                self.assertEqual(invalid['status'], 'needs_clarification')
                self.assertIn(field, invalid['missing_fields'])
                self.assertEqual(invalid['structured_request'][field], 'CCSDT')
                self.assertFalse(invalid['execution_request_text'])

        invalid_seed = {**seed, 'solver': {'name': 'UnknownSolver'}}
        post = _draft_post({'solver': {'name': 'fci'}})
        unchanged = build_prepared_request([], request='Set max_cycle to 80.', task_spec=invalid_seed, http_post=post)
        post.assert_not_called()
        self.assertIn('solver', unchanged['missing_fields'])
        corrected = build_prepared_request([], request='Use FCI as the solver.', task_spec=invalid_seed, http_post=post)
        self.assertEqual(corrected['probe_request']['active_space']['target_solver'], 'fci')

    def test_llm_draft_cannot_approve_a_different_active_space(self):
        window = {'enabled': True, 'ncas': 2, 'nelecas': 2, 'orbital_indices': [6, 7], 'approved': True}
        seed = {'atom': 'N 0 0 0; N 0 0 1.1', 'basis': 'sto-3g', 'method': 'casscf', 'active_space': window}
        larger = {**window, 'ncas': 4, 'nelecas': 4, 'orbital_indices': [5, 6, 7, 8]}
        for draft, status in (
            ({'max_cycle': 100}, 'ready'),
            ({'max_cycle': 100, 'active_space': {**window, 'approved': False}}, 'ready'),
            ({'active_space': larger}, 'awaiting_approval'),
            ({'atom': 'N 0 0 0; N 0 0 1.3'}, 'awaiting_approval'),
        ):
            with self.subTest(draft=draft), mock.patch(
                'pyscf_agent.request_builder.prepare.llm_request_builder_is_configured', return_value=True,
            ), mock.patch('pyscf_agent.request_builder.prepare._call_llm', return_value=draft):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': 'Continue with these settings.'}], task_spec=seed,
                )
                self.assertEqual(prepared['status'], status)
                self.assertEqual(prepared['structured_request']['active_space']['approved'], status == 'ready')

    def test_structured_casscf_seed_with_unapproved_contract_opens_active_space_review(self):
        prepared = build_prepared_request([], task_spec={
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'casscf',
            'solver': {'name': 'block2_dmrg', 'options': {'preset': 'screening'}},
            'active_space': {
                'enabled': True,
                'selection_method': 'manual',
                'ncas': 2,
                'nelecas': 2,
                'orbital_indices': [0, 1],
                'approved': False,
            },
        })

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertIsNone(prepared['probe_request'])
        approval = prepared['approval']
        self.assertEqual(approval['type'], 'active_space')
        self.assertEqual(approval['source'], 'prepared_active_space_contract')
        self.assertEqual(approval['target_method'], 'casscf')
        self.assertEqual(approval['target_solver'], 'block2_dmrg')
        self.assertEqual(approval['active_space_contract']['ncas'], 2)
        self.assertEqual(approval['active_space_contract']['nelecas'], 2)
        self.assertFalse(approval['active_space_contract']['approved'])

    def test_generated_structure_approval_queues_explicit_active_space_review(self):
        prepared = build_prepared_request(
            [{
                'role': 'user',
                'content': 'draft H2 and calculate DMRG-CASSCF CAS(2,2)',
            }],
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg'},
                'job': 'single_point',
                'outputs': ['energy'],
                'active_space': {
                    'enabled': True,
                    'selection_method': 'manual',
                    'ncas': 2,
                    'nelecas': 2,
                    'orbital_indices': [0, 1],
                    'approved': False,
                },
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['approval']['type'], 'structure')
        self.assertEqual(prepared['approval']['next_approval']['type'], 'active_space')
        self.assertEqual(
            prepared['approval']['next_approval']['active_space_contract']['orbital_indices'],
            [0, 1],
        )
        self.assertIsNone(prepared['probe_request'])

    def test_structured_cas_method_and_solver_survive_probe_preparation(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'calculate the configured molecule'}],
            task_spec={
                'atom': 'N 0 0 0; N 0 0 1.1',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'nroots': 4}},
                'active_space': {
                    'enabled': True,
                    'selection_method': 'avas',
                    'avas_targets': ['N 2p'],
                    'approved': False,
                },
            },
            http_post=_draft_post({
                'atom': 'N 0 0 0; N 0 0 1.1',
                'basis': 'sto-3g',
                'method': 'casscf',
                'solver': {'name': 'block2_dmrg', 'options': {'nroots': 4}},
                'job': 'single_point',
                'outputs': ['energy'],
            }),
        )

        request = prepared['structured_request']
        probe = prepared['probe_request']
        self.assertEqual(request['method'], 'casscf')
        self.assertEqual(request['solver'], {
            'name': 'block2_dmrg',
            'options': {
                'nroots': 4,
                'state_average_weights': [0.25, 0.25, 0.25, 0.25],
            },
        })
        self.assertEqual(request['active_space']['selection_method'], 'avas')
        self.assertNotIn('target_method', request['active_space'])
        self.assertEqual(probe['method'], 'hf')
        self.assertNotIn('solver', probe)
        self.assertEqual(probe['active_space']['selection_method'], 'avas')
        self.assertEqual(probe['active_space']['target_method'], 'casscf')
        self.assertEqual(probe['active_space']['target_solver'], 'block2_dmrg')
        self.assertEqual(probe['active_space']['target_solver_options'], {
            'nroots': 4,
            'state_average_weights': [0.25, 0.25, 0.25, 0.25],
        })

    def test_build_prepared_request_preserves_density_fitting_option(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'calculate H2 with density fitting'}],
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'density_fitting': {
                    'enabled': True,
                    'auxbasis': None,
                    'apply_to': 'scf',
                },
                'outputs': ['energy'],
            }),
        )

        self.assertTrue(prepared['structured_request']['density_fitting']['enabled'])
        self.assertEqual(prepared['structured_request']['density_fitting']['apply_to'], 'scf')

    def test_unsupported_response_format_falls_back_and_is_cached(self):
        post = _draft_post({
            'atom': 'H 0 0 0; H 0 0 0.74',
            'basis': 'sto-3g',
            'method': 'hf',
            'job': 'single_point',
            'outputs': ['energy'],
            'request_summary': 'Calculate the HF single-point energy of H2.',
            'request': 'Calculate the single-point energy of H2.',
        })
        post.side_effect = [
            RuntimeError('LLM HTTP error 400: unsupported response_format json_schema'),
            mock.DEFAULT,
            mock.DEFAULT,
        ]
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Calculate the single-point energy of H2.'}],
            http_post=post,
        )
        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertTrue(prepared['llm_cache_scope'].endswith(':unsupported'))

        build_prepared_request(
            [{'role': 'user', 'content': 'Repeat the H2 calculation.'}],
            http_post=post,
        )
        self.assertEqual(
            ['response_format' in call.args[1] for call in post.call_args_list],
            [True, False, False],
        )

    def test_only_blocking_fields_prompt_for_clarification_without_authorization(self):
        questions = [
            'Please provide the molecular structure or atomic coordinates.',
            'Please specify a basis set, for example sto-3g, 6-31g, or cc-pvdz.',
        ]
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Calculate a single-point energy.'}],
            http_post=_draft_post({
                'request': 'Run a single-point energy calculation.',
                'missing_fields': ['atom', 'basis'],
                'clarification_questions': questions,
            }),
        )

        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertEqual(prepared['missing_fields'], ['atom', 'basis'])
        self.assertEqual(prepared['clarification_questions'], questions)
        self.assertEqual(prepared['structured_request']['method'], 'hf')
        self.assertTrue(any(item['field'] == 'outputs' for item in prepared['applied_defaults']))

    def test_empty_input_requests_a_calculation_goal(self):
        prepared = build_prepared_request([])

        question = 'Please provide the calculation goal, or fill in basic information such as structure and basis set first.'
        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertEqual(prepared['missing_fields'], ['atom', 'basis'])
        self.assertEqual(prepared['clarification_questions'], [question])
        self.assertEqual(prepared['messages'][0]['content'], question)

    def test_structure_generation_request_requires_coordinates_when_draft_is_missing(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Draft an initial water structure and wait for my approval before proceeding.'}],
            http_post=_draft_post({
                'request': 'Draft an initial structure for water.',
                'request_summary': 'Draft a water structure for user approval.',
                'missing_fields': ['atom'],
                'clarification_questions': ['Please provide the molecular structure or atomic coordinates.'],
            }),
        )

        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertIn('atom', prepared['missing_fields'])
        self.assertNotIn('atom', prepared['structured_request'])
        self.assertIn('Please provide the molecular structure or atomic coordinates.', prepared['clarification_questions'])

    def test_build_prepared_request_skips_approval_when_user_already_provided_coordinates(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587. Calculate the energy with STO-3G.'}],
            http_post=_draft_post({
                'atom': 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                'basis': 'sto-3g',
                'method': 'hf',
                'job': 'single_point',
                'outputs': ['energy'],
                'request': 'Calculate the energy.',
            }),
        )

        self.assertEqual(prepared['status'], 'ready')
        self.assertNotIn('approval', prepared)

    def test_build_prepared_request_applies_safe_defaults_with_authorization(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Calculate water using defaults for missing parameters and the structure.'}],
            http_post=_draft_post({
                'request': 'Calculate the single-point energy of water.',
                'request_summary': 'Run a calculation on water with default settings.',
                'atom': 'O 0 0 0; H 0 0 0.957; H 0.926 0 -0.24',
                'basis': 'sto-3g',
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['structured_request']['basis'], 'sto-3g')
        self.assertEqual(prepared['structured_request']['method'], 'hf')
        self.assertIn('O 0 0 0', prepared['structured_request']['atom'])
        self.assertNotIn('atom', prepared['approved_structured_request'])
        self.assertFalse(any(item['field'] == 'basis' for item in prepared['applied_defaults']))
        self.assertEqual(prepared['approval']['source'], 'llm_inferred_structure')
        self.assertEqual(prepared['approval']['type'], 'structure')
        self.assertTrue(prepared['approval']['can_run_immediately'])
        self.assertEqual(prepared['approval']['assumptions'], [])

    def test_build_prepared_request_uses_missing_fields_without_reclassifying_questions(self):
        questions = [
            'Please provide atomic coordinates for methane (e.g., in standard XYZ format with units).',
            'Specify unit for coordinates (default angstrom).',
            'Charge? (default 0)',
            'Spin multiplicity? (default 0 for closed-shell)',
            'Use symmetry? (default false)',
            'Restricted/unrestricted? (default restricted)',
            'Max cycles? (default 50)',
            'Convergence tolerance? (default 1e-8)',
            'Verbose level? (default 3)',
        ]
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Calculate the properties of methane.'}],
            http_post=_draft_post({
                'request': 'Calculate the properties of methane.',
                'request_summary': 'Calculate the properties of methane.',
                'missing_fields': ['atom', 'basis', 'unit', 'charge', 'spin', 'symmetry', 'restricted', 'max_cycle', 'conv_tol', 'verbose'],
                'clarification_questions': questions,
            }),
        )

        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertEqual(prepared['missing_fields'], ['atom', 'basis'])
        self.assertEqual(prepared['clarification_questions'], questions)
        applied_fields = {item['field'] for item in prepared['applied_defaults']}
        self.assertTrue({'symmetry', 'conv_tol'} <= applied_fields)

    def test_missing_geometry_and_basis_require_clarification(self):
        for instruction, molecule, questions, use_seed in (
            ('Generate everything for me.', 'methane',
             ['Please provide atomic coordinates for methane.', 'Please specify the basis set.'], True),
            ('Generate everything using standard bond lengths.', 'ethane',
             ['Could not generate a structure. Please provide ethane coordinates in XYZ format.'], True),
            ('Please calculate the properties of ethane.', 'ethane',
             ['Please provide atomic coordinates for ethane (e.g., in XYZ format).'], False),
        ):
            with self.subTest(instruction=instruction):
                summary = f'Calculate the properties of {molecule}.'
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': instruction}],
                    task_spec={'request_summary': summary} if use_seed else None,
                    http_post=_draft_post({
                        'request': summary, 'request_summary': summary,
                        'missing_fields': ['atom', 'basis'], 'clarification_questions': questions,
                    }),
                )
                self.assertEqual(prepared['status'], 'needs_clarification')
                self.assertNotIn('atom', prepared['structured_request'])
                self.assertNotIn('basis', prepared['structured_request'])
                self.assertIn(questions[0], prepared['clarification_questions'])
                self.assertTrue(any('basis set' in q for q in prepared['clarification_questions']))

    def test_generated_structure_still_requires_approval_and_a_basis_set(self):
        prepared = build_prepared_request(
            [
                {'role': 'user', 'content': 'calculate the properties of methane'},
                {'role': 'user', 'content': 'generate it'},
            ],
            http_post=_draft_post({
                'request': 'calculate the properties of methane',
                'request_summary': 'calculate the properties of methane',
                'atom': 'C 0 0 0; H 0.63 0.63 0.63; H -0.63 -0.63 0.63; H -0.63 0.63 -0.63; H 0.63 -0.63 -0.63',
                'missing_fields': ['basis'],
                'clarification_questions': ['Please specify the basis set.'],
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['approval']['source'], 'llm_inferred_structure')
        self.assertEqual(prepared['approval']['assumptions'], [])
        self.assertEqual(prepared['missing_fields'], ['basis'])
        self.assertIn('Please specify the basis set.', prepared['clarification_questions'])

    def test_build_prepared_request_requires_approval_for_llm_supplied_structure(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Prepare an H2 structure and immediately calculate its single-point energy.'}],
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'job': 'single_point',
                'outputs': ['energy'],
                'request_summary': 'Calculate the single-point energy of H2.',
                'request': 'Calculate the single-point energy of H2.',
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['approval']['source'], 'llm_inferred_structure')
        self.assertEqual(prepared['approval']['field'], 'atom')
        self.assertNotIn('atom', prepared['approved_structured_request'])
        self.assertIn('molecular identity, charge, and spin', prepared['approval']['system_message'])

    def test_build_prepared_request_requires_approval_for_general_modification_suggestions(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Suggest a better basis set and wait for my approval before proceeding.'}],
            task_spec={
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
            },
            http_post=_draft_post({
                'basis': '6-31g',
                'request': 'Suggest changing the basis set to 6-31g.',
                'request_summary': 'Suggest changing the basis set from sto-3g to 6-31g.',
            }),
        )

        self.assertEqual(prepared['status'], 'needs_clarification')
        self.assertEqual(prepared['structured_request']['basis'], '6-31g')
        self.assertTrue(any('Proposed changes' in question for question in prepared['clarification_questions']))
        self.assertTrue(any('Basis set: sto-3g -> 6-31g' in question for question in prepared['clarification_questions']))

    def test_build_prepared_request_asks_user_when_llm_output_is_unsupported(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Optimize the geometry and generate orbital plots.'}],
            http_post=_draft_post({
                'atom': 'H 0 0 0; H 0 0 0.74',
                'basis': 'sto-3g',
                'method': 'hf',
                'job': 'geometry_optimization',
                'outputs': ['energy', 'orbital_plot'],
                'request_summary': 'Optimize the geometry of H2 and generate orbital plots.',
                'request': 'Optimize the geometry and generate orbital plots.',
            }),
        )

        self.assertEqual(prepared['status'], 'awaiting_approval')
        self.assertEqual(prepared['approval']['type'], 'structure')
        self.assertIn('job', prepared['missing_fields'])
        self.assertIn('outputs', prepared['missing_fields'])
        questions = '\n'.join(prepared['clarification_questions'])
        self.assertIn('single_point', questions)
        self.assertIn('orbital_plot', questions)
        self.assertEqual(prepared['structured_request']['request_summary'], 'Optimize the geometry of H2 and generate orbital plots.')

    def test_build_prepared_request_preserves_existing_request_summary(self):
        prepared = build_prepared_request(
            [{'role': 'user', 'content': 'Change the basis set to 6-31g.'}],
            task_spec={
                'atom': 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
                'method': 'dft',
                'xc': 'b3lyp',
                'request_summary': 'Calculate the B3LYP single-point energy of water.',
            },
            http_post=_draft_post({
                'basis': '6-31g',
                'request': 'Change the basis set to 6-31g.',
            }),
        )

        self.assertEqual(prepared['status'], 'ready')
        self.assertEqual(prepared['structured_request']['basis'], '6-31g')
        self.assertEqual(prepared['structured_request']['request_summary'], 'Calculate the B3LYP single-point energy of water.')

    def test_hartree_fock_revisions_replace_dft_and_clear_the_functional(self):
        seed = {
            'atom': 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
            'basis': '6-31g',
            'method': 'dft',
            'xc': 'b3lyp',
            'outputs': ['energy'],
        }
        for prompt, update in (
            ('Change the method to Hartree-Fock.', {'method': 'Hartree-Fock', 'xc': None}),
            ('Hartree-Fock', {'method': 'hf'}),
            ('Use UHF', {'method': 'hf', 'restricted': False}),
            ('Use RHF', {'method': 'hf', 'restricted': True}),
        ):
            with self.subTest(prompt=prompt):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': prompt}],
                    task_spec=seed,
                    http_post=_draft_post({'request': prompt, **update}),
                )
                self.assertEqual(prepared['status'], 'ready')
                request = prepared['structured_request']
                self.assertEqual(request['method'], 'hf')
                self.assertNotIn('xc', request)
                if 'restricted' in update:
                    self.assertIs(request['restricted'], update['restricted'])

    def test_method_and_basis_revisions_survive_structure_approval(self):
        for prompt, atom, initial_basis, changes in (
            ('Generate a water structure and change the method to Hartree-Fock.',
             'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', '6-31g', {'method': 'hartree-fock'}),
            ('calculate the energy of benzene, using Hartree-fock and cc-pvdz',
             'C 1.397 0 0; C 0.699 1.210 0; C -0.699 1.210 0; C -1.397 0 0; C -0.699 -1.210 0; C 0.699 -1.210 0; H 2.481 0 0; H 1.241 2.149 0; H -1.241 2.149 0; H -2.481 0 0; H -1.241 -2.149 0; H 1.241 -2.149 0',
             'sto-3g', {'basis': 'cc-pvdz', 'method': 'hf'}),
        ):
            with self.subTest(prompt=prompt):
                prepared = build_prepared_request(
                    [{'role': 'user', 'content': prompt}],
                    task_spec={'basis': initial_basis, 'method': 'dft', 'xc': 'b3lyp', 'outputs': ['energy']},
                    http_post=_draft_post({'atom': atom, 'request': prompt, **changes}),
                )
                self.assertEqual(prepared['status'], 'awaiting_approval')
                self.assertNotIn('xc', prepared['structured_request'])
                self.assertEqual(prepared['approval']['structured_request']['method'], 'hf')
                for key in ('structured_request', 'approved_structured_request'):
                    self.assertEqual(prepared[key]['method'], 'hf')
                    self.assertEqual(prepared[key]['basis'], changes.get('basis', initial_basis))

    def test_build_execution_feedback_returns_assistant_message(self):
        post = mock.Mock(return_value=_chat_response(
            'The task failed. Add the missing basis-set information to the next request.'
        ))
        feedback = llm_request_builder.build_execution_feedback(
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g"}',
            {
                'execution_status': 'failed',
                'analysis_summary': 'Task failed: basis missing',
                'validation_errors': ['basis missing'],
                'messages': [{'role': 'assistant', 'content': 'Task failed: basis missing'}],
            },
            http_post=post,
        )

        self.assertEqual(feedback['role'], 'assistant')
        self.assertIn('basis-set', feedback['content'])
        messages = post.call_args.args[1]['messages']
        self.assertEqual(messages[0], {'role': 'system', 'content': EXECUTION_FEEDBACK_PROMPT})
        self.assertIn('Active Space approval panel', EXECUTION_FEEDBACK_PROMPT)
        self.assertIn('block2_dmrg', EXECUTION_FEEDBACK_PROMPT)
        feedback_payload = json.loads(messages[1]['content'])
        self.assertIn(
            'block2_dmrg',
            feedback_payload['registered_embedding_impurity_solvers'],
        )

    def test_periodic_basis_feedback_uses_only_backend_verified_replacements(self):
        validation_error = (
            'Periodic basis gth-szv is unavailable for element(s): Zn, Se. '
            'Verified compatible registered basis replacements for all structure elements: '
            'gth-szv-molopt-sr, gth-dzvp-molopt-sr.'
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            feedback = llm_request_builder.build_execution_feedback(
                '{"task_type": "periodic"}',
                {
                    'execution_status': 'blocked',
                    'validation_errors': [validation_error],
                    'errors': [],
                },
            )

        self.assertEqual(feedback['role'], 'assistant')
        self.assertEqual(
            feedback['content'],
            'The periodic basis set `gth-szv` is unavailable for Zn, Se; change `periodic.basis` to '
            '`gth-szv-molopt-sr` or `gth-dzvp-molopt-sr`. '
            'These replacements were verified against the installed PySCF data for every element in the structure.',
        )

    def test_build_execution_feedback_hides_non_actionable_internal_style_text(self):
        post = mock.Mock()
        feedback = llm_request_builder.build_execution_feedback(
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g"}',
            {
                'execution_status': 'succeeded',
                'analysis_summary': 'Task completed successfully',
                'structured_results': {
                    'solver': 'block2_dmrg',
                    'requested_outputs': ['energy', 'excited_states', 'symmetry_analysis'],
                    'missing_requested_outputs': [],
                    'requested_root_count': 2,
                    'computed_root_count': 2,
                    'targeted_roots_complete': True,
                },
            },
            http_post=post,
        )

        self.assertIsNone(feedback)
        post.assert_not_called()

    def test_compact_execution_report_uses_the_executed_model_solver(self):
        from pyscf_agent.request_builder.llm import _compact_execution_report

        compact = _compact_execution_report({
            'execution_status': 'succeeded',
            'task_spec': {
                'task_type': 'model_hamiltonian',
                'solver': {'name': 'block2_dmrg', 'options': {'nroots': 2}},
                'model_hamiltonian': {'spec': {'solver': 'fci', 'sites': [{}, {}]}},
            },
            'structured_results': {
                'task_type': 'model_hamiltonian',
                'solver': 'block2_dmrg',
                'requested_outputs': ['energy', 'excited_states'],
                'missing_requested_outputs': [],
            },
        })

        self.assertEqual(compact['task_spec']['solver']['name'], 'block2_dmrg')
        self.assertEqual(compact['task_spec']['solver']['options']['nroots'], 2)
        self.assertEqual(compact['task_spec']['model_hamiltonian']['spec']['solver'], 'block2_dmrg')

    def test_missing_dmrg_symmetry_output_uses_deterministic_feedback(self):
        post = mock.Mock()
        feedback = llm_request_builder.build_execution_feedback(
            '{"task_type": "model_hamiltonian"}',
            {
                'execution_status': 'succeeded',
                'structured_results': {
                    'solver': 'block2_dmrg',
                    'requested_outputs': ['energy', 'symmetry_analysis'],
                    'missing_requested_outputs': ['symmetry_analysis'],
                },
            },
            http_post=post,
        )

        self.assertIn('`symmetry_analysis`', feedback['content'])
        self.assertIn('output/provider issue', feedback['content'])
        self.assertNotIn('dmrg_spin_square', feedback['content'])
        post.assert_not_called()

    def test_result_analysis_preserves_formal_text_and_selects_output_contracts(self):
        report = (
            '1. Calculation Overview\nThe H2 single-point calculation completed.\n'
            '2. Key Results\nSCF converged with a total energy of -1.1 Ha.'
        )
        post = mock.Mock(return_value=_chat_response(report))
        analysis = llm_request_builder.build_result_analysis(
            '{"atom": "H 0 0 0; H 0 0 0.74", "basis": "sto-3g"}',
            {
                'execution_status': 'succeeded',
                'analysis_summary': 'Task completed successfully',
                'structured_results': {'converged': True, 'energy': -1.1},
            },
            http_post=post,
        )

        self.assertEqual(analysis, report)
        messages = post.call_args.args[1]['messages']
        self.assertEqual(messages[0], {'role': 'system', 'content': RESULT_ANALYSIS_PROMPT})
        user_payload = json.loads(messages[1]['content'])
        self.assertEqual(user_payload['response_language'], 'English')
        self.assertEqual(set(user_payload['registered_output_contracts']), {'energy'})

    def test_compact_execution_report_preserves_orbital_processing_outputs(self):
        from pyscf_agent.request_builder.llm import _compact_execution_report

        compact = _compact_execution_report({
            'execution_status': 'succeeded',
            'analysis_summary': 'Method=HF; orbital_localization=boys(completed)',
            'structured_results': {
                'converged': True,
                'energy': -1.1,
                'orbital_processing': {
                    'enabled': True,
                    'localization_method': 'boys',
                    'localization_status': 'completed',
                    'localized_orbital_shape': [2, 2],
                    'orbital_table': [
                        {'index': 0, 'energy': -0.5, 'occupation': 2.0},
                        {'index': 1, 'energy': 0.6, 'occupation': 0.0},
                    ],
                },
            },
            'artifacts': [
                {
                    'kind': 'orbital_processing',
                    'path': '/tmp/result-orbital-processing.json',
                    'mime_type': 'application/json; charset=utf-8',
                    'description': 'Orbital processing and localization summary',
                },
            ],
        })

        orbital = compact['structured_results']['orbital_processing']
        self.assertEqual(orbital['localization_method'], 'boys')
        self.assertEqual(orbital['localization_status'], 'completed')
        self.assertEqual(orbital['localized_orbital_shape'], [2, 2])
        self.assertEqual(orbital['orbital_table_row_count'], 2)
        self.assertEqual(compact['artifacts'][0]['kind'], 'orbital_processing')
        self.assertTrue(compact['artifacts'][0]['registered_output'])

    def test_compact_execution_report_preserves_observables_from_registry_contracts(self):
        from pyscf_agent.request_builder.llm import _compact_execution_report

        compact = _compact_execution_report({
            'execution_status': 'succeeded',
            'analysis_summary': 'Method=HF; Total energy=-1.1 Ha',
            'structured_results': {
                'task_type': 'molecular',
                'method': 'hf',
                'converged': True,
                'energy': -1.1,
                'reference_energy': -1.1,
                'homo': -0.5,
                'lumo': 0.2,
                'gap': 0.7,
                'dipole': [0.0, 0.0, 0.1],
            },
        })

        results = compact['structured_results']
        self.assertEqual(results['task_type'], 'molecular')
        self.assertEqual(results['energy'], -1.1)
        self.assertEqual(results['reference_energy'], -1.1)
        self.assertEqual(results['homo'], -0.5)
        self.assertEqual(results['lumo'], 0.2)
        self.assertEqual(results['gap'], 0.7)
        self.assertEqual(results['dipole'], [0.0, 0.0, 0.1])

    def test_result_and_feedback_prompts_keep_solver_guidance_separate_from_output_contracts(self):
        self.assertNotIn('Registered output contracts:', RESULT_ANALYSIS_PROMPT)
        self.assertNotIn('orbital_summary_table', RESULT_ANALYSIS_PROMPT)
        self.assertIn('verified compatible for all structure elements', RESULT_ANALYSIS_PROMPT)
        self.assertIn('valid nested `solver.options.impurity_solver`', EXECUTION_FEEDBACK_PROMPT)
        for prompt in (EXECUTION_FEEDBACK_PROMPT, RESULT_ANALYSIS_PROMPT):
            self.assertIn('requested low-energy FCI or DMRG roots', prompt)


if __name__ == '__main__':
    unittest.main()
