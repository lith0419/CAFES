from __future__ import annotations

import copy
import json
import unittest
from unittest import mock

from pyscf_agent.application import CalculationApplicationService
from pyscf_agent.web.api import handle_model_hamiltonian_preview_request


def ring_spec():
    return {
        'model': 'hubbard', 'dimension': 1, 'preset': 'ring', 'boundary': 'periodic',
        'nelec': [3, 1],
        'sites': [{'id': i, 'x': i, 'y': 0, 'epsilon': 0, 'U': 4} for i in range(4)],
        'bonds': [{'source': i, 'target': (i + 1) % 4, 't': -1, 'V': 0} for i in range(4)],
    }


class ModelPreviewSourcesTests(unittest.TestCase):
    def test_inline_and_file_previews_share_validation_without_mutating_input(self):
        spec = ring_spec()
        original = copy.deepcopy(spec)
        loader = mock.Mock(return_value=spec)
        service = CalculationApplicationService(model_spec_loader=loader)
        solver = {'name': 'dmet', 'options': {'impurity_shape': [2], 'reference': 'unrestricted'}}
        inline = service.preview_model_hamiltonian(model_spec=spec, solver=solver)
        loader.assert_not_called()
        from_file = service.preview_model_hamiltonian('model.py', solver=solver)
        self.assertEqual(inline, from_file)
        self.assertEqual(spec, original)
        self.assertTrue(inline['dmet_validation']['valid'])
        self.assertEqual(inline['dmet_validation']['spin_sector']['libdmet_sz'], 2)
        self.assertEqual(inline['dmet_validation']['execution_mode'], 'translational')

    def test_explicit_file_keeps_execution_source_precedence(self):
        loader = mock.Mock(return_value=ring_spec())
        preview = CalculationApplicationService(model_spec_loader=loader).preview_model_hamiltonian(
            ' selected.py ', model_spec={'sites': []},
        )
        loader.assert_called_once_with('selected.py')
        self.assertEqual(preview['site_count'], 4)

    def test_web_preview_accepts_wrapped_and_direct_inline_contracts(self):
        for model in ({'spec': ring_spec()}, ring_spec()):
            for provider in ('libdmet', 'libdmet2'):
                with self.subTest(wrapped='spec' in model, provider=provider):
                    status, _headers, body = handle_model_hamiltonian_preview_request(json.dumps({
                        'model_hamiltonian': model,
                        'solver': {'name': 'dmet', 'options': {'impurity_shape': [2]}},
                        'embedding': {'provider': provider},
                    }).encode())
                    self.assertEqual(status.value, 200, body)
                    preview = json.loads(body)['preview']
                    self.assertEqual(preview['site_count'], 4)
                    self.assertTrue(preview['dmet_validation']['valid'])

    def test_inline_invalid_dmet_configuration_remains_visible(self):
        status, _headers, body = handle_model_hamiltonian_preview_request(json.dumps({
            'model_hamiltonian': {'spec': ring_spec()},
            'solver': {'name': 'dmet', 'options': {'reference': 'restricted'}},
        }).encode())
        self.assertEqual(status.value, 200)
        validation = json.loads(body)['preview']['dmet_validation']
        self.assertFalse(validation['valid'])
        self.assertTrue(validation['errors'])

    def test_web_preview_uses_the_selected_dmet_bath_provider(self):
        for provider in ('libdmet', 'libdmet2'):
            with self.subTest(provider=provider):
                status, _, body = handle_model_hamiltonian_preview_request(json.dumps({
                    'model_hamiltonian': {'spec': ring_spec()},
                    'solver': {'name': 'dmet', 'options': {'impurity_shape': [2], 'interacting_bath': False,
                                                           'bath_construction': 'fixed_svd'}},
                    'embedding': {'provider': provider},
                }).encode())
                self.assertEqual(status.value, 200, body)
                validation = json.loads(body)['preview']['dmet_validation']
                self.assertEqual(validation['valid'], provider == 'libdmet2', validation['errors'])

    def test_missing_or_malformed_inline_source_is_a_client_error(self):
        for model in (None, [], {}, {'spec': {}}, {'spec': []}, {'spec': 'invalid'}):
            with self.subTest(model=model):
                status, _headers, body = handle_model_hamiltonian_preview_request(
                    json.dumps({'model_hamiltonian': model}).encode(),
                )
                self.assertEqual(status.value, 400, body)

    def test_malformed_file_source_does_not_silently_select_inline_model(self):
        for input_file in (3, [], {'path': 'model.py'}):
            with self.subTest(input_file=input_file):
                status, _headers, body = handle_model_hamiltonian_preview_request(json.dumps({
                    'model_hamiltonian_input_file': input_file,
                    'model_hamiltonian': {'spec': ring_spec()},
                }).encode())
                self.assertEqual(status.value, 400, body)
