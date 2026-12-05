from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from pyscf import lib

from pyscf_agent.backend.artifacts import compact_structured_results
from pyscf_agent.backend.model_hamiltonian.lattice_resize import resize_periodic_lattice
from pyscf_agent.backend.model_hamiltonian.solver import run_model_hamiltonian_solver
from pyscf_agent.backend.parsing import spec_validator
from pyscf_agent.backend.state import default_state
from pyscf_agent.contracts import RuntimeSpec
from pyscf_agent.result_quality import evaluate_quality_checks


HONEYCOMB = Path(__file__).resolve().parents[2] / 'reproduction' / 'honeycomb'


def _model(u=2, v=6):
    spec = json.loads((HONEYCOMB / 'tdl.study-spec.json').read_text())['base_model_spec']
    for site in spec['sites']:
        site['U'] = u
    for bond in spec['bonds']:
        bond.update(V=v, effective_V=v)
    return spec


class ModelKUHFTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lib.num_threads, lib.num_threads())
        lib.num_threads(1)

    def _solve(self, spec, size, seed='af'):
        options = {'kmesh': list(size), 'reference_density_guess': seed}
        with patch('pyscf_agent.backend.model_hamiltonian.solver.build_model_hamiltonian_matrices') as dense:
            result = run_model_hamiltonian_solver(
                spec, 'kuhf', ['energy', 'mean_double_occupancy'],
                solver_options=options, runtime=RuntimeSpec(verbose=0),
            )
        dense.assert_not_called()
        return result

    def test_interacting_fock_and_both_seeds_match_archived_observables(self):
        reference = json.loads((HONEYCOMB / 'tdl-reference.json').read_text())
        for seed in ('af', 'cdw'):
            with self.subTest(seed=seed):
                archived, = [
                    case
                    for group in reference['archived_groups']
                    if (group['U'], group['V'], group['seed']) == (2, 6, seed)
                    for case in group['cases'] if case['size'] == [16, 16]
                ]
                result = self._solve(_model(), [16, 16], seed)
                for metric, tolerance in reference['verification_tolerances'].items():
                    self.assertAlmostEqual(result[metric], archived[metric], delta=tolerance)
                self.assertEqual(result['final_state'], archived['final_state'])
                self.assertTrue(result['converged'])
                self.assertTrue(evaluate_quality_checks(result['quality_checks'])['publication_eligible'])
                self.assertEqual(result['nelec'], [256, 256])
                self.assertEqual(result['site_count'], 512)
                self.assertEqual(result['bond_count'], 768)
                self.assertAlmostEqual(result['energy'], result['energy_per_site'] * 512)
                self.assertEqual(result['missing_requested_outputs'], [])
                self.assertEqual(result['kuhf_configuration']['max_cycle'], 500)
                self.assertEqual(result['kuhf_configuration']['energy_tolerance_per_primitive_cell'], 1e-10)
                self.assertEqual(result['kuhf_configuration']['orbital_gradient_tolerance'], 1e-8)
                compact = compact_structured_results(result)
                case_metrics = (
                    'lattice_shape', 'reference_initial_guess', 'final_state',
                    'absolute_charge_imbalance', 'absolute_staggered_magnetization',
                )
                self.assertEqual({key: compact[key] for key in case_metrics},
                                 {key: result[key] for key in case_metrics})
                self.assertNotIn('scf_history', compact)

    def test_mesh_override_preserves_signed_offsets_from_two_cell_template(self):
        spec = _model()
        resized_template = resize_periodic_lattice(spec, {'Lx': 2, 'Ly': 2})
        original = self._solve(spec, (4, 6), 'cdw')
        from_smaller_template = self._solve(resized_template, (4, 6), 'cdw')
        self.assertEqual(from_smaller_template['lattice_shape'], [4, 6])
        self.assertEqual(from_smaller_template['kuhf_configuration']['template_repetitions'], [2, 2])
        self.assertEqual(from_smaller_template['site_count'], 48)
        self.assertAlmostEqual(original['energy_per_site'], from_smaller_template['energy_per_site'], places=12)

    def test_task_validation_rejects_unsupported_kuhf_inputs(self):
        spec = _model()
        request = {
            'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
            'solver': {'name': 'kuhf'}, 'analysis': {'outputs': ['energy']},
        }

        def errors_for(options=None, model=None):
            state = default_state(request)
            state['task_spec'] = copy.deepcopy(request)
            if options is not None:
                state['task_spec']['solver']['options'] = options
            if model is not None:
                state['task_spec']['model_hamiltonian']['spec'] = model
            return spec_validator(state)['validation_errors']

        self.assertFalse(errors_for({'kmesh': [4, 6], 'reference_density_guess': 'cdw'}))
        self.assertTrue(any('equal spin populations' in issue for issue in errors_for(model={**spec, 'nelec': [16, 15]})))
        self.assertTrue(any('finite periodic' in issue for issue in errors_for(model={**spec, 'boundary': 'open'})))
        self.assertTrue(any('two integers' in issue for issue in errors_for({'kmesh': [True, 6]})))
        self.assertTrue(any('must be af or cdw' in issue for issue in errors_for({'reference_density_guess': 'fm'})))
