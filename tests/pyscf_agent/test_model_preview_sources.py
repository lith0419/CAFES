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

        loader.reset_mock()
        preview = service.preview_model_hamiltonian(' selected.py ', model_spec={'sites': []})
        loader.assert_called_once_with('selected.py')
        self.assertEqual(preview['site_count'], 4)

    def test_web_preview_uses_the_selected_dmet_bath_provider(self):
        wrapped = {'spec': ring_spec()}
        fixed = {'interacting_bath': False, 'bath_construction': 'fixed_svd'}
        for provider in ('libdmet', 'libdmet2'):
            for model, options, valid in (
                (ring_spec(), {}, True),
                (wrapped, {}, True),
                (wrapped, fixed, provider == 'libdmet2'),
            ):
                with self.subTest(provider=provider, wrapped='spec' in model, options=options):
                    status, _, body = handle_model_hamiltonian_preview_request(json.dumps({
                        'model_hamiltonian': model,
                        'solver': {'name': 'dmet', 'options': {'impurity_shape': [2], **options}},
                        'embedding': {'provider': provider},
                    }).encode())
                    self.assertEqual(status.value, 200, body)
                    preview = json.loads(body)['preview']
                    self.assertEqual(preview['site_count'], 4)
                    validation = preview['dmet_validation']
                    self.assertEqual(validation['valid'], valid, validation['errors'])

    def test_inline_invalid_dmet_configuration_remains_visible(self):
        status, _, body = handle_model_hamiltonian_preview_request(json.dumps({
            'model_hamiltonian': {'spec': ring_spec()},
            'solver': {'name': 'dmet', 'options': {'reference': 'restricted'}},
        }).encode())
        self.assertEqual(status.value, 200)
        validation = json.loads(body)['preview']['dmet_validation']
        self.assertFalse(validation['valid'])
        self.assertTrue(validation['errors'])

    def test_malformed_source_is_a_client_error_even_with_valid_fallback(self):
        requests = [{'model_hamiltonian': model}
                    for model in (None, [], {}, {'spec': {}}, {'spec': []}, {'spec': 'invalid'})]
        requests.extend({'model_hamiltonian_input_file': path, 'model_hamiltonian': {'spec': ring_spec()}}
                        for path in (3, [], {'path': 'model.py'}))
        for request in requests:
            with self.subTest(request=request):
                status, _, body = handle_model_hamiltonian_preview_request(json.dumps(request).encode())
                self.assertEqual(status.value, 400, body)
