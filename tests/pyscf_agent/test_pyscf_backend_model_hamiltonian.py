from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyscf_agent.application.calculation_service import CalculationApplicationService
from pyscf_agent.contracts import ModelHamiltonianSpec, RuntimeSpec, TaskSpec
from pyscf_agent.backend.artifacts import retry_artifact_filename
from pyscf_agent.backend.execution import result_analyst
from pyscf_agent.backend.parsing import intent_parser, spec_builder, spec_validator
from pyscf_agent.backend.state import default_state
from pyscf_agent.backend.workflow import run_workflow_sequential
from pyscf_agent.backend.model_hamiltonian.solver import (
    _model_root_count,
    build_model_hamiltonian_matrices,
    _natural_occupation_summary_from_dm1,
    generate_model_hamiltonian_input_script,
    normalize_model_spec,
    normalize_solver_name,
    parse_model_spec_from_python_input,
    run_model_hamiltonian_solver,
    validate_model_hamiltonian_spec,
)
from pyscf_agent.backend.model_hamiltonian.bloch import build_bloch_hamiltonian
from pyscf_agent.backend.model_hamiltonian.operations import apply_model_operations
from pyscf_agent.backend.model_hamiltonian.observables import _compute_strong_correlation_diagnostics


def hubbard_dimer_spec():
    return {
        'schema': 'pyscf-agent.model-hamiltonian.v1',
        'model': 'hubbard',
        'dimension': 1,
        'preset': 'chain',
        'boundary': 'open',
        'nelec': [1, 1],
        'sites': [
            {'id': 0, 'x': 0, 'y': 0, 'epsilon': 0, 'U': 4},
            {'id': 1, 'x': 1, 'y': 0, 'epsilon': 0, 'U': 4},
        ],
        'bonds': [
            {'id': 0, 'source': 0, 'target': 1, 't': -1, 'V': 0, 'effective_t': -1},
        ],
    }


def open_shell_hubbard_trimer_spec():
    return {
        'schema': 'pyscf-agent.model-hamiltonian.v1',
        'model': 'hubbard',
        'dimension': 1,
        'preset': 'chain',
        'boundary': 'open',
        'nelec': [2, 1],
        'sites': [
            {'id': 0, 'x': 0, 'y': 0, 'epsilon': 0, 'U': 2},
            {'id': 1, 'x': 1, 'y': 0, 'epsilon': 0, 'U': 2},
            {'id': 2, 'x': 2, 'y': 0, 'epsilon': 0, 'U': 2},
        ],
        'bonds': [
            {'id': 0, 'source': 0, 'target': 1, 't': -1, 'V': 0, 'effective_t': -1},
            {'id': 1, 'source': 1, 'target': 2, 't': -1, 'V': 0, 'effective_t': -1},
        ],
    }


def hubbard_chain_spec(site_count=6, nalpha=3, nbeta=3, t=-1, u=4):
    return {
        'schema': 'pyscf-agent.model-hamiltonian.v1',
        'model': 'hubbard',
        'dimension': 1,
        'preset': 'chain',
        'boundary': 'open',
        'energy_unit': 'a.u.',
        'nelec': [nalpha, nbeta],
        'sites': [
            {'id': index, 'x': index, 'y': 0, 'epsilon': 0, 'U': u}
            for index in range(site_count)
        ],
        'bonds': [
            {
                'id': index,
                'source': index,
                'target': index + 1,
                't': t,
                'V': 0,
                'effective_t': t,
                'effective_V': 0,
            }
            for index in range(site_count - 1)
        ],
    }


def bloch_chain_spec(*, ssh=False, u=0):
    sites = [
        {'id': 0, 'x': 0, 'y': 0, 'epsilon': 0, 'U': u},
    ]
    bonds = [
        {
            'id': 0,
            'source': 0,
            'target': 0,
            't': -1,
            'V': 0,
            'cell_offset': [1],
            'add_hermitian_conjugate': True,
        },
    ]
    electrons_per_cell = 1
    if ssh:
        sites.append({'id': 1, 'x': 1, 'y': 0, 'epsilon': 0, 'U': u})
        bonds = [
            {
                'id': 0,
                'source': 0,
                'target': 1,
                't': -1.2,
                'V': 0,
                'cell_offset': [0],
                'add_hermitian_conjugate': True,
            },
            {
                'id': 1,
                'source': 0,
                'target': 1,
                't': -0.8,
                'V': 0,
                'cell_offset': [-1],
                'add_hermitian_conjugate': True,
            },
        ]
        electrons_per_cell = 2
    return {
        'schema': 'pyscf-agent.model-hamiltonian.v1',
        'model': 'hubbard',
        'representation': 'bloch',
        'solver': 'tight_binding',
        'dimension': 1,
        'preset': 'chain',
        'boundary': 'periodic',
        'energy_unit': 'a.u.',
        'lattice_vectors': [[2, 0] if ssh else [1, 0]],
        'occupation': {
            'mode': 'filling',
            'electrons_per_cell': electrons_per_cell,
            'spin_degeneracy': 2,
        },
        'reciprocal_space': {
            'kmesh': [100 if ssh else 101],
            'scheme': 'gamma_centered',
            'shift': [0],
            'path': {'mode': 'automatic', 'points_per_segment': 21},
            'dos': {'points': 101, 'sigma': None},
        },
        'sites': sites,
        'bonds': bonds,
    }


class ModelHamiltonianBackendTests(unittest.TestCase):
    def test_bond_scaling_uses_unique_ids_and_the_effective_hamiltonian(self):
        spec = bloch_chain_spec(ssh=True)
        first, second = spec['bonds']
        first['id'] = second['id']
        operations = [{'op': 'scale_bond_parameter', 'parameter': 't', 'factor': 2, 'selector': {'kind': 'all'}}]
        self.assertTrue(validate_model_hamiltonian_spec(spec))
        with self.assertRaisesRegex(ValueError, 'unique'):
            apply_model_operations(spec, operations)
        second.pop('id')
        second['effective_t'] = second.pop('t')
        scaled = apply_model_operations(spec, operations)
        self.assertEqual([bond['t'] for bond in scaled['bonds']], [-2.4, -1.6])
        self.assertAlmostEqual(build_bloch_hamiltonian(scaled, [0])[0, 1].real, -4.0)

    def test_finite_hopping_requires_an_explicit_or_implicit_reverse_term(self):
        spec = hubbard_dimer_spec()
        expected = build_model_hamiltonian_matrices(spec)[0]
        bond = spec['bonds'][0]
        bond['add_hermitian_conjugate'] = False
        with self.assertRaisesRegex(ValueError, 'Hermitian'):
            build_model_hamiltonian_matrices(spec)
        spec['bonds'].append(dict(bond, id=1, source=1, target=0))
        self.assertEqual(build_model_hamiltonian_matrices(spec)[0].tolist(), expected.tolist())
        spec['bonds'][0]['V'] = 1.0
        self.assertEqual(validate_model_hamiltonian_spec(spec), [])
        spec['bonds'][1]['V'] = 1.0
        self.assertIn('count twice', ' '.join(validate_model_hamiltonian_spec(spec)))

    def test_directed_and_undirected_bonds_give_the_same_edits_and_diagnostics(self):
        outputs = ['energy', 'spin_correlation', 'strong_correlation_diagnostics']
        undirected = hubbard_chain_spec(4, 2, 2)
        undirected['bonds'][0].update(t=-2, effective_t=-2)
        directed = copy.deepcopy(undirected)
        forward = directed['bonds'][0]
        forward['add_hermitian_conjugate'] = False
        directed['bonds'].append(dict(forward, id=3, source=1, target=0))
        for operation in (
            {'op': 'set_global_parameter', 'parameter': 'V', 'value': 0.5},
            {'op': 'shift_bond_parameter', 'bond': [1, 0], 'parameter': 'V', 'shift': 0.5},
            {'op': 'scale_bond_parameter', 'selector': {'kind': 'all_bonds'}, 'parameter': 't', 'factor': 1.5},
        ):
            with self.subTest(op=operation['op']):
                expected, actual = (
                    run_model_hamiltonian_solver(
                        apply_model_operations(spec, [operation]), solver_name='fci', outputs=outputs,
                    ) for spec in (undirected, directed)
                )
                self.assertAlmostEqual(actual['energy'], expected['energy'])
                self.assertAlmostEqual(actual['energy_over_abs_t'], expected['energy_over_abs_t'])
                for key in ('mean_abs_t', 'mean_abs_v', 'u_over_t'):
                    self.assertAlmostEqual(
                        actual['strong_correlation_diagnostics']['parameter_summary'][key],
                        expected['strong_correlation_diagnostics']['parameter_summary'][key],
                    )
        with self.assertRaisesRegex(ValueError, 'paramter'):
            apply_model_operations(undirected, [{'op': 'set_site_parameter', 'site': 1, 'paramter': 'U', 'value': 8}])

    def test_model_file_keeps_its_solver_options(self):
        spec = dict(hubbard_dimer_spec(), solver={'name': 'fci', 'options': {'nroots': 3}})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.json'
            path.write_text(json.dumps(spec))
            for source in ({'model_hamiltonian_input_file': str(path)}, {'model_hamiltonian': {'spec': spec}}):
                for solver, expected in (
                    ({}, {'name': 'fci', 'options': {'nroots': 3}}),
                    ({'solver': 'fci'}, {'name': 'fci', 'options': {'nroots': 3}}),
                    ({'solver': 'ccsd'}, {'name': 'ccsd', 'options': {}}),
                ):
                    with self.subTest(source=list(source), solver=solver):
                        checked = CalculationApplicationService().validate_task_spec(
                            {'task_type': 'model_hamiltonian', 'outputs': ['energy'], **source, **solver},
                        )
                        self.assertEqual(checked['errors'], [])
                        self.assertEqual(checked['task_spec']['solver'], expected)

    def test_malformed_bonds_and_ragged_lattice_vectors_are_validation_errors(self):
        malformed = dict(hubbard_dimer_spec(), bonds=2)
        self.assertTrue(validate_model_hamiltonian_spec(normalize_model_spec(malformed)))
        ragged = dict(bloch_chain_spec(), dimension=2, lattice_vectors=[[1, 0], [0, 1, 0]])
        errors = validate_model_hamiltonian_spec(normalize_model_spec(ragged))
        self.assertIn('same number of components', ' '.join(errors))

    def test_generated_script_preserves_literal_input_and_solver_options(self):
        text = 'ΔE MODEL_SPEC_JSON SOLVER_NAME OUTPUTS SOLVER_OPTIONS RUNTIME_OPTIONS """\ntrailing\\'
        spec = hubbard_dimer_spec()
        spec['label'] = text
        spec['sites'][0]['label'] = text
        options = {'note': text, 'nested': {'value': 'SOLVER_OPTIONS'}}
        script = generate_model_hamiltonian_input_script(spec, solver_name='ccsd', outputs=['energy'], solver_options=options)
        expected = normalize_model_spec(spec)
        expected['solver'] = 'ccsd'

        self.assertEqual(parse_model_spec_from_python_input(script), expected)
        with mock.patch(
            'pyscf_agent.backend.model_hamiltonian.solver.run_model_hamiltonian_solver',
            return_value={'energy': -1.},
        ) as run_solver, contextlib.redirect_stdout(io.StringIO()):
            exec(compile(script, '<generated-model-input>', 'exec'), {})
        self.assertEqual(run_solver.call_args.args[0], expected)
        self.assertEqual(run_solver.call_args.kwargs['solver_name'], 'ccsd')
        self.assertEqual(run_solver.call_args.kwargs['outputs'], ['energy'])
        self.assertEqual(run_solver.call_args.kwargs['solver_options'], options)

    def test_solver_normalization_uses_registry_without_ambiguous_guesses(self):
        self.assertEqual(normalize_solver_name('CCSD(T)'), 'ccsd_t')
        self.assertEqual(normalize_solver_name('CCSDT'), 'CCSDT')
        self.assertEqual(normalize_solver_name('exact diagonalization'), 'fci')
        self.assertEqual(normalize_solver_name('band'), 'band')
        self.assertEqual(normalize_solver_name('bands'), 'bands')
        self.assertEqual(normalize_solver_name('cc'), 'cc')

    def test_dmet_summary_reports_per_site_energy_without_reference_difference(self):
        analyzed = result_analyst({
            'locale': 'en',
            'execution_status': 'succeeded',
            'messages': [],
            'logs': [],
            'structured_results': {
                'task_type': 'model_hamiltonian',
                'solver': 'dmet',
                'model': 'hubbard',
                'energy': -25.6,
                'energy_per_site': -0.8,
                'energy_unit': 'a.u.',
                'reference_energy': -18.0,
                'correlation_energy': -7.6,
            },
        })

        summary = analyzed['analysis_summary']
        self.assertIn('energy=-25.6 a.u.', summary)
        self.assertIn('energy_per_site=-0.8 a.u./site', summary)
        self.assertNotIn('reference_energy', summary)
        self.assertNotIn('correlation_energy', summary)

    def test_model_spin_multiplicity_is_derived_and_validated(self):
        spec = open_shell_hubbard_trimer_spec()
        normalized = normalize_model_spec(spec)
        self.assertEqual(normalized['spin_multiplicity'], 2)
        self.assertEqual(validate_model_hamiltonian_spec(normalized), [])

        normalized['spin_multiplicity'] = 4
        errors = validate_model_hamiltonian_spec(normalized)
        self.assertTrue(any('spin_multiplicity must equal' in item for item in errors))

    def test_bloch_chain_cosine_dispersion_band_metrics_and_one_body_boundary(self):
        spec = bloch_chain_spec()

        gamma = build_bloch_hamiltonian(spec, [0.0])
        zone_edge = build_bloch_hamiltonian(spec, [0.5])

        self.assertAlmostEqual(float(gamma[0, 0].real), -2.0)
        self.assertAlmostEqual(float(zone_edge[0, 0].real), 2.0)
        self.assertAlmostEqual(float(gamma[0, 0].imag), 0.0)

        result = run_model_hamiltonian_solver(
            bloch_chain_spec(u=4),
            solver_name='tight_binding',
            outputs=['energy', 'strong_correlation_diagnostics'],
        )

        self.assertEqual(result['representation'], 'bloch')
        self.assertEqual(result['solver'], 'tight_binding')
        self.assertEqual(result['energy_kind'], 'noninteracting_band_energy_per_cell')
        self.assertAlmostEqual(result['energy'], -4.0 / 3.141592653589793, places=3)
        self.assertEqual(result['band_gap'], 0.0)
        self.assertTrue(result['is_metal'])
        self.assertEqual(result['electrons_per_cell'], 1.0)
        self.assertEqual(result['filling'], 1.0)
        self.assertEqual(result['kmesh'], [101])
        self.assertEqual(result['kpoint_count'], 101)
        self.assertEqual(result['interaction_treatment']['status'], 'recorded_not_applied')
        self.assertFalse(result['interaction_treatment']['interaction_terms_applied'])
        self.assertIn('does not evaluate strong-correlation diagnostics', result['strong_correlation_diagnostics_unavailable_reason'])
        self.assertEqual(len(result['bloch_band_structure']['energies']), 41)
        self.assertEqual(len(result['bloch_dos']['energy']), 101)
        self.assertEqual(len(result['bloch_kmesh']['occupations']), 101)

    def test_bloch_ssh_chain_reports_insulating_gap(self):
        result = run_model_hamiltonian_solver(bloch_chain_spec(ssh=True), solver_name='tight_binding')

        self.assertFalse(result['is_metal'])
        self.assertAlmostEqual(result['band_gap'], 0.8, places=6)
        self.assertAlmostEqual(result['direct_gap'], 0.8, places=6)
        self.assertEqual(result['fermi_energy_source'], 'valence_band_max')

    def test_honeycomb_automatic_path_passes_through_dirac_k_point(self):
        spec = bloch_chain_spec()
        spec.update({
            'dimension': 2,
            'preset': 'honeycomb',
            'lattice_vectors': [[3 ** 0.5, 0], [3 ** 0.5 / 2, 1.5]],
            'occupation': {'mode': 'filling', 'electrons_per_cell': 2, 'spin_degeneracy': 2},
            'reciprocal_space': {
                'kmesh': [30, 30],
                'scheme': 'gamma_centered',
                'shift': [0, 0],
                'path': {'mode': 'automatic', 'points_per_segment': 11},
                'dos': {'points': 51, 'sigma': None},
            },
            'sites': [
                {'id': 0, 'x': 0, 'y': 0, 'epsilon': 0, 'U': 0},
                {'id': 1, 'x': 0, 'y': 1, 'epsilon': 0, 'U': 0},
            ],
            'bonds': [
                {'id': 0, 'source': 0, 'target': 1, 't': -1, 'V': 0, 'cell_offset': [0, -1], 'add_hermitian_conjugate': True},
                {'id': 1, 'source': 0, 'target': 1, 't': -1, 'V': 0, 'cell_offset': [0, 0], 'add_hermitian_conjugate': True},
                {'id': 2, 'source': 0, 'target': 1, 't': -1, 'V': 0, 'cell_offset': [1, -1], 'add_hermitian_conjugate': True},
            ],
        })

        k_matrix = build_bloch_hamiltonian(spec, [1.0 / 3.0, -1.0 / 3.0])
        result = run_model_hamiltonian_solver(spec, solver_name='tight_binding')
        k_label = next(item for item in result['bloch_band_structure']['labels'] if item['label'] == 'K')
        k_energies = result['bloch_band_structure']['energies'][k_label['index']]

        self.assertAlmostEqual(abs(k_matrix[0, 1]), 0.0, places=12)
        self.assertAlmostEqual(k_energies[0], 0.0, places=12)
        self.assertAlmostEqual(k_energies[1], 0.0, places=12)

    def test_bloch_validation_requires_integer_cell_offsets_and_tight_binding(self):
        spec = bloch_chain_spec()
        spec['bonds'][0]['cell_offset'] = [0.5]

        errors = validate_model_hamiltonian_spec(spec, solver_name='fci')

        self.assertTrue(any('require the tight_binding solver' in message for message in errors))
        self.assertTrue(any('cell_offset[0] must be an integer' in message for message in errors))
        # A two-point mesh samples only k-points where a one-way hop looks Hermitian.
        spec = bloch_chain_spec()
        spec['reciprocal_space']['kmesh'] = [2]
        hop = spec['bonds'][0]
        hop['add_hermitian_conjugate'] = False
        self.assertIn('Non-Hermitian', ' '.join(validate_model_hamiltonian_spec(spec)))
        spec['bonds'].append(dict(hop, id=1, cell_offset=[-1]))
        self.assertEqual(validate_model_hamiltonian_spec(spec), [])

    def test_bloch_validation_rejects_oversized_reciprocal_requests(self):
        oversized_mesh = bloch_chain_spec()
        oversized_mesh['reciprocal_space']['kmesh'] = [50001]
        mesh_errors = validate_model_hamiltonian_spec(oversized_mesh, solver_name='tight_binding')

        oversized_path = bloch_chain_spec()
        oversized_path['reciprocal_space']['path']['points_per_segment'] = 10002
        path_errors = validate_model_hamiltonian_spec(oversized_path, solver_name='tight_binding')

        oversized_vertices = bloch_chain_spec()
        oversized_vertices['reciprocal_space']['path'] = {
            'mode': 'custom',
            'points_per_segment': 2,
            'points': [{'label': 'K{0}'.format(index), 'k': [index / 100.0]} for index in range(65)],
        }
        vertex_errors = validate_model_hamiltonian_spec(oversized_vertices, solver_name='tight_binding')

        oversized_dos = bloch_chain_spec()
        oversized_dos['reciprocal_space']['dos']['points'] = 4002
        dos_errors = validate_model_hamiltonian_spec(oversized_dos, solver_name='tight_binding')

        oversized_work = bloch_chain_spec()
        oversized_work['reciprocal_space']['kmesh'] = [50000]
        oversized_work['reciprocal_space']['dos']['points'] = 4001
        work_errors = validate_model_hamiltonian_spec(oversized_work, solver_name='tight_binding')

        self.assertTrue(any('current limit is 50000' in message for message in mesh_errors))
        self.assertTrue(any('path generates' in message for message in path_errors))
        self.assertTrue(any('current limit is 64' in message for message in vertex_errors))
        self.assertTrue(any('current limit of 4001' in message for message in dos_errors))
        self.assertTrue(any('Reduce kmesh' in message for message in work_errors))

    def test_bloch_workflow_writes_plotting_artifacts(self):
        spec = bloch_chain_spec(ssh=True)
        script = generate_model_hamiltonian_input_script(spec, solver_name='tight_binding')
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / 'input-builder-model-hamiltonian.py'
            input_path.write_text(script, encoding='utf-8')
            request = json.dumps({
                'task_type': 'model_hamiltonian',
                'model_hamiltonian_input_file': str(input_path),
                'outputs': ['energy'],
            })

            report = run_workflow_sequential(
                default_state(request, channel='test', locale='en', work_dir=tmpdir, run_id='bloch-run')
            )['task_report']

            self.assertEqual(report['execution_status'], 'succeeded')
            self.assertEqual(report['structured_results']['representation'], 'bloch')
            artifact_names = {Path(item['path']).name for item in report['artifacts']}
            self.assertIn('result-model-bloch-bands.json', artifact_names)
            self.assertIn('result-model-bloch-bands.tsv', artifact_names)
            self.assertIn('result-model-bloch-dos.json', artifact_names)
            self.assertIn('result-model-bloch-dos.tsv', artifact_names)
            self.assertIn('result-model-bloch-kmesh.json', artifact_names)
            self.assertIn('result-model-bloch-kmesh.tsv', artifact_names)
            self.assertIn('result-model-bloch-hamiltonian-samples.json', artifact_names)
            self.assertIn('representation=bloch', report['analysis_summary'])

    def test_malformed_bloch_settings_are_rejected_from_a_file_and_inline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for field, value in (('occupation', 0.5), ('occupation', {'electron_per_cell': 0.5}),
                                 ('reciprocal_space', [8]), ('reciprocal_space', {'dos': 5})):
                spec = {**bloch_chain_spec(), field: value}
                path = Path(tmpdir) / 'model.json'
                path.write_text(json.dumps(spec), encoding='utf-8')
                errors = []
                for source in ({'input_file': str(path)}, {'spec': spec}):
                    request = json.dumps({'task_type': 'model_hamiltonian', 'solver': 'tight_binding',
                                          'model_hamiltonian': source})
                    errors.append(spec_validator(spec_builder(intent_parser(default_state(request))))['validation_errors'])
                with self.subTest(field=field, value=value):
                    self.assertTrue(errors[0])
                    self.assertEqual(errors[0], errors[1])

    def test_retry_artifact_filename_omits_attempt_for_first_run(self):
        self.assertEqual(retry_artifact_filename('result-structured', 'json', 0), 'result-structured.json')
        self.assertEqual(retry_artifact_filename('result-structured', 'json', 1), 'result-structured-retry-1.json')

    def test_sequential_workflow_runs_hubbard_model_hamiltonian_from_file(self):
        spec = hubbard_dimer_spec()
        script = generate_model_hamiltonian_input_script(spec)
        parsed = parse_model_spec_from_python_input(script)
        self.assertEqual(parsed['model'], 'hubbard')
        self.assertEqual(parsed['nelec'], [1, 1])
        self.assertEqual(len(parsed['sites']), 2)
        graph = normalize_model_spec(spec)['graph']
        self.assertEqual(graph['representation'], 'site-bond graph')
        self.assertEqual(graph['nodes'][0]['id'], 0)
        self.assertEqual(graph['edges'][0]['endpoints'], [0, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / 'pyscf_model_hamiltonian_input.py'
            input_path.write_text(script, encoding='utf-8')
            request = json.dumps({
                'task_type': 'model_hamiltonian',
                'model_hamiltonian_input_file': str(input_path),
                'solver': 'fci',
                'outputs': ['energy', 'gap', 'strong_correlation_diagnostics'],
            })

            report = run_workflow_sequential(
                default_state(request, channel='test', locale='en', work_dir=tmpdir, run_id='model-run')
            )['task_report']

            self.assertEqual(report['execution_status'], 'succeeded')
            self.assertEqual(report['run_id'], 'model-run')
            result = report['structured_results']
            for field, value in (
                ('task_type', 'model_hamiltonian'), ('model', 'hubbard'), ('norb', 2),
                ('nelec', [1, 1]), ('energy_unit', 'a.u.'), ('energy_level_count', 4),
                ('many_body_basis_dimension', 4), ('energy_spectrum_method', 'fci'),
            ):
                self.assertEqual(result[field], value, field)
            self.assertIsInstance(result['energy'], float)
            self.assertIn('Model Hamiltonian FCI completed', report['analysis_summary'])
            self.assertIn('FCI_energy_levels=4 saved as artifacts', report['analysis_summary'])
            kinds = {item['kind'] for item in report['artifacts']}
            for kind in ('model_hamiltonian_spec', 'model_hamiltonian_energy_levels',
                         'model_hamiltonian_energy_levels_txt', 'strong_correlation_diagnostics'):
                self.assertIn(kind, kinds)
            completed_modules = {
                item.get('module_id')
                for item in report['module_runtime_observations']
                if item.get('status') == 'completed'
            }
            self.assertIn('model.correlation_diagnostics', completed_modules)
            with mock.patch('pyscf_agent.backend.model_hamiltonian.modules.get_runtime_context', return_value=None):
                skipped = run_workflow_sequential(
                    default_state(request, channel='test', work_dir=tmpdir, run_id='model-without-context')
                )['task_report']
            self.assertEqual(skipped['structured_results']['missing_requested_outputs'],
                             ['strong_correlation_diagnostics'])
            self.assertIn('solver context', skipped['structured_results']['missing_outputs_reason'])
            for artifact in report['artifacts']:
                self.assertTrue({'kind', 'path', 'size_bytes', 'mime_type', 'description'} <= set(artifact))
                self.assertNotIn('sha256', artifact)
            self.assertTrue(all('/model-run/' in item['path'] for item in report['artifacts']))
            artifact_names = {Path(item['path']).name for item in report['artifacts']}
            self.assertIn('input-generated-pyscf.py', artifact_names)
            self.assertIn('result-structured.json', artifact_names)
            self.assertIn('artifact-model-hamiltonian-spec.json', artifact_names)
            self.assertIn('result-model-energy-levels.json', artifact_names)
            self.assertIn('result-model-energy-levels.txt', artifact_names)
            self.assertIn('log-stdout.log', artifact_names)
            spectrum_artifact = next(item for item in report['artifacts'] if item['kind'] == 'model_hamiltonian_energy_levels')
            spectrum_payload = json.loads(Path(spectrum_artifact['path']).read_text(encoding='utf-8'))
            self.assertEqual(spectrum_payload['energy_level_count'], 4)
            self.assertEqual(spectrum_payload['schema'], 'pyscf-agent.model-energy-levels.v1')
            self.assertEqual(spectrum_payload['spectrum_method'], 'fci')
            self.assertEqual(spectrum_payload['energy_unit'], 'a.u.')
            self.assertEqual(len(spectrum_payload['levels']), 4)
            table_artifact = next(item for item in report['artifacts'] if item['kind'] == 'model_hamiltonian_energy_levels_txt')
            table_text = Path(table_artifact['path']).read_text(encoding='utf-8')
            self.assertTrue(table_text.startswith('index\tenergy\tunit\n'))
            self.assertIn('\ta.u.\n', table_text)
            diagnostics_artifact = next(
                item for item in report['artifacts']
                if item['kind'] == 'strong_correlation_diagnostics'
            )
            diagnostics_payload = json.loads(Path(diagnostics_artifact['path']).read_text(encoding='utf-8'))
            self.assertEqual(
                diagnostics_payload['schema'],
                'pyscf-agent.strong-correlation-diagnostics.v1',
            )

    def test_model_hamiltonian_input_file_overrides_stale_inline_spec(self):
        stale_spec = hubbard_chain_spec(u=4)
        current_spec = hubbard_chain_spec(u=8)
        script = generate_model_hamiltonian_input_script(current_spec)
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / 'pyscf_model_hamiltonian_input.py'
            input_path.write_text(script, encoding='utf-8')
            request = json.dumps({
                'task_type': 'model_hamiltonian',
                'model_hamiltonian_input_file': f' {input_path} ',
                'model_hamiltonian': {'spec': stale_spec},
                'solver': 'fci',
            })

            report = run_workflow_sequential(
                default_state(request, channel='test', locale='en', work_dir=tmpdir, run_id='model-run')
            )['task_report']

        self.assertEqual(report['execution_status'], 'succeeded')
        self.assertAlmostEqual(report['structured_results']['energy'], -1.7680987552612635)
        self.assertEqual(report['structured_results']['onsite_u_count'], 6)
        self.assertEqual(report['task_spec']['model_hamiltonian']['spec']['sites'][0]['U'], 8)

    def test_explicit_model_solver_replaces_builder_solver_metadata(self):
        spec = hubbard_dimer_spec()
        script = generate_model_hamiltonian_input_script(spec, solver_name='mp2')
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / 'pyscf_model_hamiltonian_input.py'
            input_path.write_text(script, encoding='utf-8')
            request = json.dumps({
                'task_type': 'model_hamiltonian',
                'model_hamiltonian_input_file': str(input_path),
                'solver': 'block2_dmrg',
                'outputs': ['energy'],
            })
            state = intent_parser(default_state(
                request,
                channel='test',
                locale='en',
                work_dir=tmpdir,
                run_id='solver-provenance',
            ))
            state = spec_builder(state)
            options_only = {**json.loads(request), 'solver': {'options': {}},
                            'model_hamiltonian': {'spec': dict(spec, solver='fci')}}
            inherited = spec_builder(intent_parser(default_state(json.dumps(options_only))))
            self.assertEqual(inherited['task_spec']['solver']['name'], 'mp2')
            typed = TaskSpec(
                task_type='model_hamiltonian',
                model_hamiltonian=ModelHamiltonianSpec(spec=dict(spec, solver='fci'), input_file=str(input_path)),
            )
            typed.analysis.outputs = ['energy']
            validated = CalculationApplicationService().validate_task_spec(typed)
            self.assertEqual(validated['errors'], [])
            self.assertEqual(validated['task_spec']['solver']['name'], 'mp2')

        self.assertEqual(state['task_spec']['solver']['name'], 'block2_dmrg')
        self.assertEqual(
            state['task_spec']['model_hamiltonian']['spec']['solver'],
            'block2_dmrg',
        )

    def test_model_task_solver_and_reference_are_resolved_together(self):
        request = {
            'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': hubbard_dimer_spec()},
            'method': 'MP2', 'solver': {'options': {}}, 'restricted': True,
        }
        with tempfile.TemporaryDirectory() as work_dir:
            state = run_workflow_sequential(default_state(json.dumps(request), work_dir=work_dir))
        result = state['task_report']['structured_results']
        self.assertEqual((result['solver'], result['reference']), ('mp2', 'rhf'))
        self.assertTrue(result['restricted_reference'])
        self.assertAlmostEqual(result['energy'], -1.0)
        # FCI does not depend on the reference, but its correlation energy does.
        rhf, uhf = (
            run_model_hamiltonian_solver(hubbard_dimer_spec(), solver_name='fci', restricted=restricted)
            for restricted in (True, None)
        )
        self.assertAlmostEqual(rhf['energy'], uhf['energy'])
        self.assertEqual((rhf['correlation_reference'], uhf['correlation_reference']), ('rhf', 'uhf'))
        self.assertGreater(rhf['reference_energy'], uhf['reference_energy'] + 1e-3)
        nested = {'name': 'fci', 'options': {'nroots': 2}}
        task = TaskSpec(
            task_type='model_hamiltonian',
            model_hamiltonian=ModelHamiltonianSpec(spec=dict(hubbard_dimer_spec(), solver=nested)),
        )
        task.analysis.outputs = ['energy']
        embedded = CalculationApplicationService().validate_task_spec(task)
        self.assertEqual(embedded['errors'], [])
        self.assertEqual(embedded['task_spec']['solver'], nested)
        for patch, error in (
            ({'solver': 'ccsd'}, 'conflicting_model_solver'),
            ({'model_hamiltonian': {'spec': dict(hubbard_dimer_spec(), solver=['ccsd'])}}, 'invalid_task_input'),
            ({'model_hamiltonian': {'spec': open_shell_hubbard_trimer_spec()}}, 'invalid_model_hamiltonian'),
        ):
            with self.subTest(error=error):
                state = default_state(json.dumps({**request, **patch}))
                checked = spec_validator(spec_builder(intent_parser(state)))
                self.assertIn(error, [item['code'] for item in checked['errors']])

    def test_model_hamiltonian_solvers_support_closed_shell(self):
        observable_outputs = [
            'energy',
            'gap',
            'density',
            'double_occupancy',
            'spin_correlation',
            'charge_correlation',
        ]
        for solver_name in ('mp2', 'ccsd', 'ccsd_t', 'fci'):
            with self.subTest(solver=solver_name):
                result = run_model_hamiltonian_solver(
                    hubbard_dimer_spec(),
                    solver_name=solver_name,
                    outputs=observable_outputs,
                )

                self.assertEqual(result['solver'], solver_name)
                self.assertEqual(result['nelec'], [1, 1])
                self.assertIsInstance(result['energy'], float)
                if solver_name == 'fci':
                    self.assertEqual(result['reference'], 'direct_spin1')
                    self.assertEqual(result['correlation_reference'], 'uhf')
                    self.assertFalse(result['restricted_reference'])
                    self.assertIsInstance(result['reference_energy'], float)
                    self.assertIsInstance(result['correlation_energy'], float)
                    self.assertEqual(result['energy_level_count'], 4)
                    self.assertEqual(result['energy_spectrum_method'], 'fci')
                    self.assertEqual(len(result['energy_levels']), 4)
                    self.assertAlmostEqual(result['gap'], result['energy_levels'][1] - result['energy_levels'][0])
                    for field, operator, total in (
                        ('density', 'n_i_up + n_i_down', 2.0),
                        ('double_occupancy', 'n_i_up n_i_down', 0.14644660940672624),
                    ):
                        vector = result[field]
                        self.assertEqual(vector['kind'], 'site_vector')
                        self.assertEqual(vector['operator'], operator)
                        self.assertEqual(vector['shape'], [2])
                        self.assertEqual(vector['site_ids'], [0, 1])
                        self.assertEqual(len(vector['values']), 2)
                        self.assertAlmostEqual(sum(vector['values']), total)
                        self.assertAlmostEqual(result[field + '_mean'], total / 2)
                    for field, operator, diagonal in (
                        ('spin_correlation', 'S_i dot S_j', 0.6401650429449551),
                        ('charge_correlation', '(n_i - <n_i>)(n_j - <n_j>)', 0.14644660940672627),
                    ):
                        matrix = result[field]
                        self.assertEqual(matrix['kind'], 'pair_matrix')
                        self.assertEqual(matrix['operator'], operator)
                        self.assertEqual(matrix['shape'], [2, 2])
                        self.assertEqual(matrix['site_ids'], [0, 1])
                        rows = matrix['values']
                        self.assertEqual(len(rows), 2)
                        for i, row in enumerate(rows):
                            self.assertEqual(len(row), 2)
                            for j, value in enumerate(row):
                                self.assertAlmostEqual(value, diagonal if i == j else -diagonal)
                        self.assertAlmostEqual(sum(map(sum, rows)), 0.0)
                else:
                    self.assertEqual(result['reference'], 'uhf')
                    self.assertFalse(result['restricted_reference'])
                    self.assertIsInstance(result['reference_energy'], float)
                    self.assertIsInstance(result['correlation_energy'], float)
                    if solver_name == 'ccsd_t':
                        self.assertIsInstance(result['triples_correction'], float)
                    self.assertNotIn('energy_levels', result)
                    self.assertIn('does not define a complete excited-state spectrum', result['energy_spectrum_unavailable_reason'])

    def test_model_fci_solver_requests_single_root(self):
        from pyscf import fci  # pylint: disable=import-outside-toplevel

        original_kernel = fci.direct_spin1.FCISolver.kernel
        requested_roots = []

        def wrapped_kernel(*args, **kwargs):
            requested_roots.append(kwargs.get('nroots'))
            return original_kernel(*args, **kwargs)

        with mock.patch.object(fci.direct_spin1.FCISolver, 'kernel', autospec=True, side_effect=wrapped_kernel):
            run_model_hamiltonian_solver(hubbard_dimer_spec(), solver_name='fci', outputs=['energy'])

        self.assertEqual(requested_roots, [1])

    def test_dmet_rejects_any_explicit_root_contract(self):
        for count in (1, 2):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'supported only by FCI and block2 DMRG'):
                _model_root_count('dmet', ['energy'], {'nroots': count})

    def test_model_fci_returns_default_and_explicit_targeted_roots(self):
        self.assertEqual(_model_root_count('fci', ['gap'], {'nroots': 1}), 1)
        with self.assertRaisesRegex(ValueError, 'at least two roots'):
            _model_root_count('block2_dmrg', ['gap'], {'nroots': 1})
        for count, extra, options in ((2, [], {}), (3, ['symmetry_analysis'], {'nroots': 3})):
            with self.subTest(options=options):
                result = run_model_hamiltonian_solver(
                    hubbard_dimer_spec(), solver_name='fci',
                    outputs=['energy', 'excited_states', *extra], solver_options=options,
                )
                self.assertEqual(result['requested_root_count'], count)
                self.assertEqual(result['computed_root_count'], count)
                self.assertTrue(result['targeted_roots_complete'])
                self.assertEqual(len(result['state_energies']), count)
                self.assertEqual(len(result['excitation_energies']), count)
                self.assertAlmostEqual(result['energy'], result['state_energies'][0])
                self.assertAlmostEqual(result['excitation_energies'][0], 0.0)
                if extra:
                    self.assertEqual(len(result['symmetry_analysis']['root_spin_square']), count)
                self.assertEqual(result['missing_requested_outputs'], [])
                self.assertNotIn('energy_levels', result)

    def test_model_fci_root_capacity_is_enforced_at_validation_and_execution(self):
        spec = hubbard_dimer_spec()
        outputs = ['energy', 'excited_states']
        for options, code, message in (
            ({'nroot': 2}, 'invalid_model_solver_options', 'nroot'),
            ({'nroots': 1}, 'excited_states_require_multiple_roots', 'at least two roots'),
            ({'nroots': 5}, 'model_nroots_exceeds_spin_sector', 'contains only 4 states'),
        ):
            request = json.dumps({
                'task_type': 'model_hamiltonian', 'model_hamiltonian': {'spec': spec},
                'solver': {'name': 'fci', 'options': options}, 'outputs': outputs,
            })
            state = intent_parser(default_state(request, channel='test', locale='en'))
            state = spec_validator(spec_builder(state))
            self.assertIn(code, {item.get('code') for item in state['errors']})
            with self.assertRaisesRegex(ValueError, message):
                run_model_hamiltonian_solver(spec, solver_name='fci', outputs=outputs, solver_options=options)

    def test_model_hamiltonian_ccsd_t_alias_returns_triples_correction(self):
        result = run_model_hamiltonian_solver(
            hubbard_dimer_spec(),
            solver_name='CCSD(T)',
            outputs=['energy'],
        )

        self.assertEqual(result['solver'], 'ccsd_t')
        self.assertIsInstance(result['triples_correction'], float)

    def test_model_hamiltonian_preserves_energy_unit_and_limits_optional_outputs(self):
        default_result = run_model_hamiltonian_solver(dict(hubbard_dimer_spec(), energy_unit='eV'), solver_name='fci')
        self.assertEqual(default_result['energy_unit'], 'eV')
        self.assertIn(' energy=', default_result['analysis_text'])
        self.assertIn(' eV', default_result['analysis_text'])
        requested_result = run_model_hamiltonian_solver(
            hubbard_dimer_spec(),
            solver_name='fci',
            outputs=['energy', 'density'],
        )

        self.assertIn('energy', default_result)
        self.assertNotIn('density', default_result)
        self.assertNotIn('spin_correlation', default_result)
        self.assertNotIn('energy_levels', default_result)
        self.assertNotIn('energy_spectrum_unavailable_reason', default_result)
        self.assertIn('density', requested_result)
        self.assertNotIn('spin_correlation', requested_result)
        self.assertNotIn('energy_levels', requested_result)

    def test_dmrg_distinguishes_targeted_roots_from_complete_spectra(self):
        for count, outputs in (
            (2, ['energy', 'gap', 'excited_states', 'symmetry_analysis']),
            (1, ['energy', 'energy_levels']),
        ):
            with self.subTest(outputs=outputs):
                solver_result = {
                    'solver': 'block2_dmrg', 'converged': True, 'energy': -1.0,
                    'dmrg_result': {'configuration': {'nroots': count}},
                    'state_energies': [-1.0, -0.8][:count],
                    'excitation_energies': [0.0, 0.2][:count],
                }
                if 'symmetry_analysis' in outputs:
                    solver_result['symmetry_analysis'] = {'spin_square': 0.0}
                with mock.patch(
                    'pyscf_agent.backend.model_hamiltonian.solver._run_model_post_hf_solver',
                    return_value=solver_result,
                ):
                    result = run_model_hamiltonian_solver(
                        hubbard_dimer_spec(), solver_name='block2_dmrg', outputs=outputs,
                    )
                if 'energy_levels' in outputs:
                    self.assertIn('does not define a complete excited-state spectrum',
                                  result['energy_spectrum_unavailable_reason'])
                    self.assertEqual(result['missing_requested_outputs'], ['energy_levels'])
                else:
                    self.assertEqual(result['requested_root_count'], 2)
                    self.assertEqual(result['computed_root_count'], 2)
                    self.assertTrue(result['targeted_roots_complete'])
                    self.assertAlmostEqual(result['gap'], 0.2)
                    self.assertEqual(result['missing_requested_outputs'], [])
                    self.assertNotIn('energy_spectrum_unavailable_reason', result)

    def test_model_hamiltonian_strong_correlation_diagnostics_are_requested(self):
        result = run_model_hamiltonian_solver(
            hubbard_dimer_spec(),
            solver_name='fci',
            outputs=['energy', 'strong_correlation_diagnostics'],
        )

        diagnostics = result['strong_correlation_diagnostics']
        self.assertEqual(diagnostics['kind'], 'strong_correlation_diagnostics')
        self.assertIn(diagnostics['level'], ('weak', 'moderate', 'strong'))
        self.assertIsInstance(diagnostics['score'], float)
        self.assertIn('method_recommendation', diagnostics)
        self.assertIn('u_over_t', [item['name'] for item in diagnostics['diagnostics']])
        interpretations = {
            item['name']: item.get('interpretation', '')
            for item in diagnostics['diagnostics']
        }
        self.assertIn('0/1 in each spin channel', interpretations['natural_orbital_occupations'])
        self.assertIn('Connected charge correlations measure correlated density fluctuations', interpretations['nearest_neighbor_charge_correlation'])
        self.assertNotIn('charge-ordering tendency', interpretations['nearest_neighbor_charge_correlation'])
        for key in ('gap', 'density', 'double_occupancy', 'spin_correlation', 'charge_correlation', 'natural_occupations'):
            self.assertTrue(diagnostics['internal_quantities'][key])
        self.assertFalse(diagnostics['internal_quantities']['mean_field_gap'])
        self.assertFalse(diagnostics['internal_quantities']['frontier_orbital_degeneracy'])
        self.assertFalse(diagnostics['internal_quantities']['max_double_excitation_amplitude'])
        self.assertIn('strong_correlation=', result['analysis_text'])
        self.assertNotIn('gap', result)
        self.assertNotIn('energy_levels', result)
        self.assertNotIn('density', result)
        self.assertNotIn('double_occupancy', result)
        self.assertNotIn('spin_correlation', result)
        self.assertNotIn('charge_correlation', result)

    def test_many_body_gap_distinguishes_complete_and_targeted_manifolds(self):
        for solver, spectrum, classification in (
            ('fci', {'spectrum': {'levels': [-2.0, -2.0, -1.8]}}, 'numerically_degenerate'),
            ('block2_dmrg', {'state_energies': [-2.0, -1.99]}, 'near_degenerate'),
        ):
            with self.subTest(solver=solver):
                diagnostics = _compute_strong_correlation_diagnostics(
                    hubbard_dimer_spec(), dict(spectrum, solver=solver, converged=True),
                )
                item = next(entry for entry in diagnostics['diagnostics'] if entry['name'] == 'many_body_gap')
                self.assertEqual(item['value']['classification'], classification)
                if solver == 'fci':
                    self.assertEqual(item['value']['ground_state_count_within_numerical_tolerance'], 2)
                    self.assertEqual(item['value']['spectrum_scope'], 'complete_fixed_particle_spin_projection_sector')
                    self.assertIn('single-root expectation value is not a unique description', item['interpretation'])
                    self.assertTrue(diagnostics['internal_quantities']['low_energy_manifold'])
                else:
                    self.assertTrue(item['value']['manifold_may_extend_beyond_computed_roots'])
                    self.assertIn('increase nroots', item['interpretation'])

    def test_model_solver_nonconvergence_is_strong_solver_stress(self):
        diagnostics = _compute_strong_correlation_diagnostics(
            hubbard_dimer_spec(),
            {'solver': 'ccsd', 'converged': False},
        )

        self.assertEqual(diagnostics['level'], 'strong')
        self.assertEqual(diagnostics['level_reason'], 'solver_nonconvergence')
        self.assertEqual(diagnostics['solver_stress_level'], 'strong')
        self.assertEqual(diagnostics['physics_level'], 'unknown')
        self.assertIsNone(diagnostics['physics_score'])

    def test_model_hamiltonian_mp2_strong_correlation_screening_quantities(self):
        result = run_model_hamiltonian_solver(
            hubbard_dimer_spec(),
            solver_name='mp2',
            outputs=['energy', 'strong_correlation_diagnostics'],
        )

        self.assertEqual(result['solver'], 'mp2')
        self.assertEqual(result['reference'], 'uhf')
        self.assertIsInstance(result['mean_field_gap'], float)
        self.assertIsInstance(result['mean_field_homo'], float)
        self.assertIsInstance(result['mean_field_lumo'], float)
        self.assertIsInstance(result['natural_occupations'], list)
        self.assertIsInstance(result['natural_occupation_fractionality'], float)
        self.assertIsInstance(result['max_double_excitation_amplitude'], float)
        diagnostics = result['strong_correlation_diagnostics']
        diagnostic_names = {item['name'] for item in diagnostics['diagnostics']}
        self.assertIn('mean_field_homo_lumo_gap', diagnostic_names)
        self.assertIn('frontier_orbital_degeneracy', diagnostic_names)
        self.assertIn('natural_orbital_occupations', diagnostic_names)
        self.assertIn('max_double_excitation_amplitude', diagnostic_names)
        self.assertTrue(diagnostics['internal_quantities']['mean_field_gap'])
        self.assertTrue(diagnostics['internal_quantities']['frontier_orbital_degeneracy'])
        self.assertTrue(diagnostics['internal_quantities']['natural_occupations'])
        self.assertTrue(diagnostics['internal_quantities']['max_double_excitation_amplitude'])
        self.assertFalse(diagnostics['internal_quantities']['gap'])
        self.assertFalse(diagnostics['internal_quantities']['density'])
        self.assertEqual(result['mean_field_homo_lumo']['frontier_degeneracy']['status'], 'available')

    def test_natural_occupation_fractionality_uses_average_not_single_maximum(self):
        summary = _natural_occupation_summary_from_dm1([
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])

        self.assertEqual(summary['max_fractionality'], 1.0)
        self.assertAlmostEqual(summary['average_fractionality'], 0.25)

        fci_like_summary = _natural_occupation_summary_from_dm1([
            [1.813012, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.186988],
        ])
        self.assertEqual(fci_like_summary['fractional_orbital_count'], 4)

    def test_periodic_half_filled_hubbard_uses_converged_broken_symmetry_reference(self):
        spec = hubbard_chain_spec(site_count=4, nalpha=2, nbeta=2, t=-1, u=4)
        spec['boundary'] = 'periodic'
        spec['bonds'].append({
            'id': 3,
            'source': 3,
            'target': 0,
            't': -1,
            'V': 0,
            'effective_t': -1,
            'effective_V': 0,
        })

        result = run_model_hamiltonian_solver(
            spec,
            solver_name='fci',
            outputs=['energy', 'strong_correlation_diagnostics'],
        )

        self.assertTrue(result['reference_converged'])
        self.assertLess(result['reference_energy'], 0.0)
        self.assertIn('antiferromagnetic', result['reference_initial_guess'])
        self.assertEqual(result['fractional_natural_orbital_count'], 4)

    def test_model_hamiltonian_solvers_support_open_shell(self):
        for solver_name in ('mp2', 'ccsd', 'fci'):
            with self.subTest(solver=solver_name):
                result = run_model_hamiltonian_solver(open_shell_hubbard_trimer_spec(), solver_name=solver_name, outputs=['energy', 'gap'])

                self.assertEqual(result['solver'], solver_name)
                self.assertEqual(result['nelec'], [2, 1])
                self.assertIsInstance(result['energy'], float)
                if solver_name == 'fci':
                    self.assertEqual(result['reference'], 'direct_spin1')
                    self.assertEqual(result['energy_spectrum_method'], 'fci')
                    self.assertIn('energy_levels', result)
                else:
                    self.assertEqual(result['reference'], 'uhf')
                    self.assertFalse(result['restricted_reference'])
                    self.assertNotIn('energy_levels', result)

    def test_unsupported_model_solvers_are_rejected_before_execution(self):
        for solver in ('cisd', 'CCSDT'):
            with self.subTest(solver=solver):
                reason = 'Unsupported Model Hamiltonian solver: ' + solver
                self.assertIn(reason, validate_model_hamiltonian_spec(hubbard_dimer_spec(), solver_name=solver))
                with self.assertRaisesRegex(ValueError, reason):
                    run_model_hamiltonian_solver(hubbard_dimer_spec(), solver_name=solver)
                request = json.dumps({
                    'task_type': 'model_hamiltonian', 'method': solver,
                    'model_hamiltonian': {'spec': {**hubbard_dimer_spec(), 'solver': 'fci'}},
                })
                state = spec_validator(spec_builder(intent_parser(default_state(request))))
                self.assertIn(reason, state['validation_errors'])

    def test_holstein_hubbard_is_blocked_for_now(self):
        spec = hubbard_dimer_spec()
        spec['model'] = 'holstein_hubbard'
        spec['phonons'] = {
            'enabled': True,
            'cutoff': 4,
            'local_modes': [
                {'site': 0, 'omega': 1, 'g': 0.5},
                {'site': 1, 'omega': 1, 'g': 0.5},
            ],
        }

        errors = validate_model_hamiltonian_spec(spec)

        self.assertTrue(any('Holstein-Hubbard' in message for message in errors))
        self.assertTrue(any('design_only' in message for message in errors))
        self.assertTrue(any('phonon Hilbert spaces' in message for message in errors))


class ModelConsistencyTests(unittest.TestCase):
    """A changed or reported model property must match the Hamiltonian that is solved."""

    def test_boundary_and_spin_changes_reach_the_solved_hamiltonian(self):
        from pyscf_agent.backend.model_hamiltonian.operations import set_boundary, set_spin_multiplicity

        chain = hubbard_chain_spec(4, 2, 2)
        ring = json.loads(json.dumps(chain))
        ring['boundary'] = 'periodic'
        ring['bonds'].append({'id': 99, 'source': 3, 'target': 0, 't': -1, 'V': 0, 'effective_t': -1,
                              'periodic': True, 'offset': {'x': 4, 'y': 0}})
        opened, triplet, direct = json.loads(json.dumps(ring)), json.loads(json.dumps(chain)), hubbard_chain_spec(4, 3, 1)
        set_boundary(opened, 'open')
        set_spin_multiplicity(triplet, 3)

        def energy(spec):
            return run_model_hamiltonian_solver(normalize_model_spec(spec), 'fci', ['energy'])['energy']

        self.assertAlmostEqual(energy(opened), energy(chain), places=8)
        self.assertAlmostEqual(energy(triplet), energy(direct), places=8)
        # An open declaration with a closing bond is an error, and opening the model repairs it.
        contradiction = {**json.loads(json.dumps(ring)), 'boundary': 'open'}
        self.assertTrue(any('boundary=open contradicts' in error
                            for error in validate_model_hamiltonian_spec(contradiction, 'fci')))
        set_boundary(contradiction, 'open')
        self.assertAlmostEqual(energy(contradiction), energy(chain), places=8)
        self.assertGreater(energy(chain) - energy(ring), 0.1)
        for change, value in ((set_boundary, 'periodic'), (set_spin_multiplicity, 2), (set_spin_multiplicity, 7)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                change(json.loads(json.dumps(chain)), value)

    def test_model_values_that_no_solver_reads_are_rejected(self):
        spec = hubbard_dimer_spec()
        bare = {**spec, 'sites': [{'id': 0}, {'id': 1}]}
        for field, broken in (
            ('hubbard_u', {**bare, 'hubbard_u': 4}),
            ('UU', {**spec, 'sites': [{'id': 0, 'UU': 4}, {'id': 1, 'UU': 4}]}),
            ('hopping', {**spec, 'bonds': [{'source': 0, 'target': 1, 'hopping': -1}]}),
            ('globals.U', {**bare, 'globals': {'U': 4}}),
            ('nsites', {**spec, 'nsites': 3}),
        ):
            with self.subTest(field=field):
                self.assertIn(field, ' '.join(validate_model_hamiltonian_spec(normalize_model_spec(broken), 'fci')))
        annotated = {**spec, 'nsites': 2, 'notes': 'dimer', 'globals': {'U': 4, 't': -1, 'V': 0}}
        self.assertEqual(validate_model_hamiltonian_spec(normalize_model_spec(annotated), 'fci'), [])

    def test_impossible_electron_counts_are_rejected(self):
        for nelec in ([1.9, 1], [3, 0], [True, 1]):
            with self.subTest(nelec=nelec):
                self.assertTrue(validate_model_hamiltonian_spec({**hubbard_dimer_spec(), 'nelec': nelec}, 'fci'))

    def test_bloch_text_and_null_values_mean_the_same_as_typed_values(self):
        def as_text(value):
            if isinstance(value, dict):
                return {key: as_text(item) for key, item in value.items()}
            if isinstance(value, list):
                return [as_text(item) for item in value]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return value
            return str(float(value))

        typed = bloch_chain_spec(ssh=True)
        text = as_text(typed)
        self.assertEqual(normalize_model_spec(text), normalize_model_spec(typed))
        for bond in text['bonds']:
            bond['add_hermitian_conjugate'] = None
        self.assertEqual(validate_model_hamiltonian_spec(text, 'tight_binding'), [])
        results = [run_model_hamiltonian_solver(spec, 'tight_binding', ['energy']) for spec in (text, typed)]
        self.assertEqual(results[0]['energy'], results[1]['energy'])
        for field, value in (('kmesh', ['8.5']), ('kmesh', [True]), ('shift', ['nan'])):
            with self.subTest(field=field, value=value):
                broken = json.loads(json.dumps(typed))
                broken['reciprocal_space'][field] = value
                self.assertTrue(validate_model_hamiltonian_spec(broken, 'tight_binding'))

    def test_text_values_mean_the_same_as_typed_values(self):
        from pyscf_agent.backend.model_hamiltonian.operations import apply_model_operations

        typed = hubbard_chain_spec(4, 2, 2)
        typed['boundary'] = 'periodic'
        typed['bonds'] = [{**bond, 'periodic': False, 'add_hermitian_conjugate': True} for bond in typed['bonds']]
        typed['bonds'].append({'id': 3, 'source': 3, 'target': 0, 't': -1, 'V': 0, 'effective_t': -1, 'effective_V': 0,
                               'periodic': True, 'add_hermitian_conjugate': True})
        text = {**typed, 'nelec': [str(count) for count in typed['nelec']]}
        for name in ('sites', 'bonds'):
            text[name] = [{key: str(value).lower() for key, value in item.items()} for item in typed[name]]
        self.assertEqual(validate_model_hamiltonian_spec(text, 'fci'), [])
        for operations in ([], [{'op': 'change_boundary', 'boundary': 'open'}],
                           [{'op': 'set_global_parameter', 'parameter': 'spin_multiplicity', 'value': 3}]):
            with self.subTest(operations=operations):
                results = [
                    normalize_model_spec(apply_model_operations(spec, operations) if operations else spec)
                    for spec in (typed, text)
                ]
                self.assertEqual(results[0]['bonds'], results[1]['bonds'])
                energies = [run_model_hamiltonian_solver(spec, 'fci', ['energy'])['energy'] for spec in results]
                self.assertAlmostEqual(energies[0], energies[1], places=9)
        for name, field, value in (('bonds', 'periodic', 'maybe'), ('sites', 'U', 'large'), ('bonds', 'source', 0.5)):
            invalid = json.loads(json.dumps(typed))
            invalid[name][0][field] = value
            with self.subTest(field=field):
                self.assertIn(field, ' '.join(validate_model_hamiltonian_spec(invalid, 'fci')))

    def test_geometric_selectors_need_site_positions(self):
        from pyscf_agent.backend.model_hamiltonian.operations import apply_model_operations

        chain = hubbard_chain_spec(4, 2, 2)
        chain['sites'] = [{key: value for key, value in site.items() if key != 'y'} for site in chain['sites']]
        operation = {'op': 'set_site_parameter', 'selector': {'kind': 'boundary_sites'}, 'parameter': 'U', 'value': 9}
        changed = apply_model_operations(chain, [operation])
        self.assertEqual([site['id'] for site in changed['sites'] if site['U'] == 9], [0, 3])
        for site in chain['sites']:
            del site['x']
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            apply_model_operations(chain, [operation])

    def test_fci_reports_the_settings_it_used(self):
        for max_cycle, conv_tol in ((17, 1e-8), (400, 1e-12)):
            result = run_model_hamiltonian_solver(
                hubbard_dimer_spec(), 'fci', ['energy'], runtime=RuntimeSpec(max_cycle=max_cycle, conv_tol=conv_tol))
            used = result['fci_solver_settings']
            with self.subTest(max_cycle=max_cycle):
                self.assertEqual(used, {'max_cycle': max(100, max_cycle), 'conv_tol': min(1e-10, conv_tol)})

    def test_correlation_on_an_unconverged_reference_is_not_converged(self):
        spec = hubbard_chain_spec()
        spec['sites'][0]['epsilon'] = 0.3
        for method in ('mp2', 'ccsd'):
            for max_cycle, expected in ((1, False), (50, True)):
                with self.subTest(method=method, max_cycle=max_cycle):
                    result = run_model_hamiltonian_solver(
                        normalize_model_spec(spec), method, ['energy'], runtime=RuntimeSpec(max_cycle=max_cycle))
                    self.assertEqual(result['converged'], expected)

    def test_task_report_names_every_requested_output_the_solver_did_not_return(self):
        from pyscf_agent.backend.workflow import execute_request

        site_outputs = ['density', 'double_occupancy']
        for solver, outputs, status, missing in (
            ('fci', None, 'succeeded', []), ('fci', site_outputs, 'succeeded', []),
            ('mp2', site_outputs, 'succeeded', site_outputs), ('fci', ['dipole'], 'blocked', None),
        ):
            request = {'task_type': 'model_hamiltonian', 'solver': solver,
                       'model_hamiltonian': {'spec': hubbard_dimer_spec()}}
            if outputs is not None:
                request['outputs'] = ['energy', *outputs]
            with self.subTest(solver=solver, outputs=outputs):
                report = execute_request(json.dumps(request), channel='test')['task_report']
                self.assertEqual(report['execution_status'], status)
                self.assertEqual((report['structured_results'] or {}).get('missing_requested_outputs'), missing)


if __name__ == '__main__':
    unittest.main()
