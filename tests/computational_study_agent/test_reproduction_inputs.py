from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.lattice_size_convergence import normalize_policy, summarize
from reproduction import check
from reproduction.lutein.prepare import _checkpoint_manifest, prepare


ROOT = Path(__file__).resolve().parents[2] / 'reproduction'


class ReproductionInputTests(unittest.TestCase):
    def test_existing_reports_do_not_require_study_specs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            afm, cdw = root / 'afm-report.json', root / 'cdw-report.json'
            afm.write_text('{"name": "AFM original report"}')
            cdw.write_text('{"name": "CDW original report"}')
            argv = ['check.py', 'honeycomb', '--report', str(afm), '--report', str(cdw)]
            with (
                patch('sys.argv', argv),
                patch.object(check, 'HERE', root),
                patch.object(check, 'check_honeycomb', return_value=[]) as compare,
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(check.main(), 0)
            self.assertEqual(compare.call_args_list, [
                call({'name': 'AFM original report'}, 'afm'),
                call({'name': 'CDW original report'}, 'cdw'),
            ])
            self.assertIn(str(afm), output.getvalue())
            self.assertIn(str(cdw), output.getvalue())

    def test_honeycomb_checks_preserve_full_study_inputs(self):
        references = json.loads((ROOT / 'honeycomb' / 'round0-reference.json').read_text())
        service = StudyApplicationService()
        for seed, initial_density in (('afm', 'af'), ('cdw', 'cdw')):
            with self.subTest(seed=seed):
                full = json.loads((ROOT / 'honeycomb' / f'{seed}.study-spec.json').read_text())
                reduced = json.loads((ROOT / 'honeycomb' / f'{seed}-round0.study-spec.json').read_text())
                self.assertEqual(reduced['base_task'], full['base_task'])
                self.assertEqual(reduced['base_model_spec'], full['base_model_spec'])
                self.assertEqual(reduced['case_design'], full['case_design'])
                self.assertEqual(reduced['grid_refinement'], {})
                self.assertEqual(full['grid_refinement']['max_local_round'], 3)
                model = full['base_model_spec']
                self.assertEqual((len(model['sites']), len(model['bonds']), model['nelec']), (512, 768, [256, 256]))
                options = full['base_task']['solver']['options']
                self.assertEqual(options['reference_density_guess'], initial_density)
                self.assertEqual(options['bath_construction'], 'fixed_svd')
                plan, issues = service.validate_plan(service.build_plan(reduced))
                self.assertEqual(issues, [])
                self.assertEqual([case.variables for case in plan.cases], [ref['variables'] for ref in references[seed]])

    def test_shipped_study_specs_produce_valid_plans(self):
        root = ROOT.parent
        paths = [path for path in ROOT.glob('*/*.study-spec.json') if not path.name.startswith(('afm', 'cdw'))]
        paths += (root / 'computational_study_agent' / 'examples').glob('*.json')
        self.assertGreater(len(paths), 4)
        service = StudyApplicationService()
        for path in paths:
            with self.subTest(path=path.relative_to(root).as_posix()):
                _, issues = service.validate_plan(service.build_plan(json.loads(path.read_text())))
                self.assertEqual(issues, [])

    def test_local_runs_ignore_a_saved_slurm_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            service = StudyApplicationService()
            report = service.run_study({
                'name': 'local', 'objective': 'run without a scheduler', 'system_type': 'molecular',
                'base_task': {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'hf'},
                'observables': ['energy'], 'resource_policy': {'resource_profile': 'standard', 'approved': True,
                    'memory_limit_source': 'slurm_profile', 'memory_limit_mb': 1},
            }, work_dir=folder)
        self.assertEqual(report.status, 'succeeded')
        self.assertEqual(report.execution['unused_resource_profile'], 'standard')
        spec = {
            'name': 'memory', 'objective': 'bind local limits', 'system_type': 'molecular',
            'base_task': {'atom': 'N 0 0 0; N 0 0 1.4', 'basis': 'sto-3g', 'method': 'casscf',
                          'active_space': {'ncas': 6, 'nelecas': 6, 'approved': True},
                          'solver': {'name': 'block2', 'options': {'bond_dimensions': [1000]}}},
            'observables': ['energy'],
        }
        for source, cap, blocked in [('slurm_profile', 64000, False), ('slurm_profile', 1, False), ('user', 1, True)]:
            with self.subTest(source=source, cap=cap):
                policy = dict(resource_profile='standard', memory_limit_source=source, memory_limit_mb=cap)
                cost = service.build_plan(dict(spec, resource_policy=policy)).cost_estimate
                self.assertTrue(cost['approval_required'])
                self.assertEqual(cost['resource_limit_exceeded'], blocked)

    def test_honeycomb_tdl_archived_selection_with_and_without_override(self):
        fixture = json.loads((ROOT / 'honeycomb' / 'tdl-reference.json').read_text())
        study = json.loads((ROOT / 'honeycomb' / 'tdl.study-spec.json').read_text())
        settings = study['lattice_size_convergence']
        cases = []
        for archived in fixture['archived_groups']:
            point = {key: archived[key] for key in ('U', 'V', 'seed')}
            for case in archived['cases']:
                lx, ly = case['size']
                cases.append({
                    'variables': {**point, 'Lx': lx, 'Ly': ly},
                    'task_report': {
                        'execution_status': 'succeeded',
                        'structured_results': {
                            **case, 'lattice_shape': [lx, ly], 'reference_initial_guess': point['seed'],
                        },
                    },
                })
        self.assertEqual(len(cases), 136)
        policy = normalize_policy(settings)
        findings = summarize(policy, cases)
        self.assertEqual(findings['selected_size'], [16, 16])
        self.assertEqual(findings['provenance']['tolerance_overrides'], {'energy_per_site': 5e-4})
        report = {'cases': cases, 'lattice_size_convergence': findings}
        self.assertEqual(check.check_honeycomb_tdl(report), [])

        default_policy = normalize_policy({key: value for key, value in settings.items() if key != 'tolerances'})
        self.assertEqual(default_policy['tolerances']['energy_per_site'], 1e-4)
        self.assertEqual(summarize(default_policy, cases)['selected_size'], [64, 64])

        findings['selected_size'] = [64, 64]
        findings['groups'][0]['scan_series'][0]['reference_size'] = [64, 64]
        errors = check.check_honeycomb_tdl(report)
        self.assertEqual(len(errors), 2)
        self.assertRegex(errors[0], 'common square under the reproduction tolerance')
        self.assertRegex(errors[1], 'wrong Figure S5 reference')

    def test_lutein_plan_stages_preserve_recorded_continuation(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'input'
            archive = Path(folder) / 'archive'
            prepare(archive, output, check_files=False)
            paths = (output / 'study-specs.txt').read_text().splitlines()
            specs = [json.loads(Path(path).read_text()) for path in paths]
        rows = [spec['case_design']['cases'] for spec in specs]
        self.assertEqual([len(stage) for stage in rows], [23, 3, 10, 10])
        self.assertEqual([item['label'] for item in rows[1]], ['point03', 'point17', 'point23'])
        completed = set()
        for stage in rows[1:]:
            for item in stage:
                options = item['request_updates']['solver']['options']
                if 'restart_manifest' in options:
                    self.assertTrue(Path(options['restart_manifest']).is_relative_to(archive))
                    self.assertIn(options['restart_provenance']['source_geometry_index'], completed)
                else:
                    self.assertIn('orbital_restart_manifest', options)
            completed.update(int(item['label'].removeprefix('point')) for item in stage)
        self.assertEqual(completed, set(range(1, 24)))

    def test_checkpoint_archive_needs_mps_only_for_joint_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / 'archive'
            scratch = archive / 'benchmarks' / 'case' / 'checkpoint'
            scratch.mkdir(parents=True)
            manifest = scratch.parent / 'manifest.json'
            manifest.write_text(json.dumps({
                'scratch_directory': '/scratch/archived/benchmarks/case/checkpoint',
                'orbital_context': {'orbital_file': {'relative_path': 'orbitals.npy'}},
                'files': [{'relative_path': 'mps.dat'}, {'relative_path': 'F0.PART.DMRG.LEFT.5'}],
            }))
            (scratch / 'orbitals.npy').touch()
            output = root / 'remapped.json'
            reference = 'source://cluster/benchmarks/case/manifest.json'
            _checkpoint_manifest(reference, archive, output, require_mps=False)
            with self.assertRaisesRegex(FileNotFoundError, 'mps.dat'):
                _checkpoint_manifest(reference, archive, output, require_mps=True)
            (scratch / 'mps.dat').touch()
            _checkpoint_manifest(reference, archive, output, require_mps=True)
            self.assertEqual(json.loads(output.read_text())['scratch_directory'], str(scratch))
