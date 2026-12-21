"""Source-checkout examples load through the ordinary saved-Study API."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from computational_study_agent.application import StudyApplicationService
from computational_study_agent.application import example_studies
from computational_study_agent.web_api import handle_example_study_request


class ExampleStudiesTests(unittest.TestCase):
    def test_web_import_opens_all_examples_and_generates_current_figures(self):
        service = StudyApplicationService()
        with tempfile.TemporaryDirectory() as folder, patch(
                'computational_study_agent.web_api.get_study_application_service', return_value=service):
            status, _, body = handle_example_study_request(b'{}', action='list')
            self.assertEqual(status, 200)
            examples = json.loads(body)['examples']
            self.assertEqual(len(examples), 4)
            for item in examples:
                with self.subTest(study=item['study_id']):
                    status, _, body = handle_example_study_request(json.dumps({
                        'study_id': item['study_id'], 'work_dir': folder,
                    }).encode(), action='import')
                    self.assertEqual(status, 200, body)
                    imported = json.loads(body)
                    self.assertEqual(imported['execution_target'], 'local')
                    saved = service.open_study(imported['study_id'], work_dir=imported['work_dir'])
                    report = saved['report']
                    self.assertEqual(len(report['comparison_table']), item['cases'])
                    self.assertEqual(Path(report['work_dir']), Path(folder).resolve() / item['study_id'])
                    self.assertTrue((Path(report['work_dir']) / 'study-plan.json').is_file())
                    self.assertFalse((Path(report['work_dir']) / 'study-plan.template.json').exists())
                    plots = [a for a in report['artifacts'] if a['kind'] == 'postprocess-plot']
                    self.assertTrue(plots)
                    for plot in plots:
                        self.assertTrue(service.read_artifact(report, plot['path']).content.startswith(b'\x89PNG'))
                        spec_path = Path(report['work_dir']) / Path(plot['path']).with_suffix('.spec.json')
                        self.assertEqual(json.loads(spec_path.read_text())['dpi'], 600)
                    self.assertEqual(report['postprocessing']['status'], 'succeeded')
                    if report['grid_refinement']:
                        self.assertTrue(report['grid_refinement']['cells'])

    def test_import_preserves_local_edits_and_refuses_unrelated_directories(self):
        service = StudyApplicationService()
        study_id = service.list_examples()[0]['study_id']
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / study_id
            destination.mkdir()
            with self.assertRaisesRegex(ValueError, 'unrelated Study'):
                service.import_example(study_id, work_dir=folder)
            destination.rmdir()
            service.import_example(study_id, work_dir=folder)
            report_path = destination / 'study-report.json'
            report = json.loads(report_path.read_text())
            report['summary'] = 'User annotation'
            report['comparison_table'][0]['S0_Ha'] = -1700.0
            custom = {'kind': 'user-note', 'path': 'note.txt'}
            report['artifacts'].append(custom)
            (destination / 'note.txt').write_text('Keep this note')
            plot_path = destination / 'postprocessing/plot-S0-energy.png'
            plot_path.write_bytes(b'stale image')
            report_path.write_text(json.dumps(report))
            service.import_example(study_id, work_dir=folder)
            refreshed = json.loads(report_path.read_text())
            self.assertEqual(refreshed['summary'], 'User annotation')
            self.assertIn(custom, refreshed['artifacts'])
            self.assertEqual((destination / 'note.txt').read_text(), 'Keep this note')
            self.assertTrue(plot_path.read_bytes().startswith(b'\x89PNG'))
            data = json.loads(plot_path.with_suffix('.data.json').read_text())
            row = next(row for row in data['rows'] if row['case_id'] == 'point01')
            self.assertEqual(row['S0_Ha_numeric'], -1700.0)
            paths = [item['path'] for item in refreshed['artifacts']]
            self.assertEqual(len(paths), len(set(paths)))
            with self.assertRaisesRegex(ValueError, 'Unknown bundled example'):
                service.import_example('../outside', work_dir=folder)

    def test_import_needs_no_bundled_images_or_derived_plot_data(self):
        study_id = 'example-lutein-gs'
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'examples'
            source.mkdir()
            shutil.copy2(example_studies.EXAMPLES_ROOT / 'manifest.json', source / 'manifest.json')
            shutil.copytree(example_studies.EXAMPLES_ROOT / 'studies' / study_id,
                            source / 'studies' / study_id,
                            ignore=shutil.ignore_patterns('*.png', '*.data.json', '*.data.tsv'))
            with patch.object(example_studies, 'EXAMPLES_ROOT', source):
                StudyApplicationService().import_example(study_id, work_dir=str(Path(folder) / 'runs'))
            plot = Path(folder) / 'runs' / study_id / 'postprocessing/plot-S0-energy.png'
            self.assertTrue(plot.read_bytes().startswith(b'\x89PNG'))

    def test_render_failure_does_not_publish_or_replace_an_example(self):
        study_id = 'example-lutein-gs'
        def fail_after_writing(report, **kwargs):
            output = Path(report['work_dir']) / 'postprocessing'
            output.mkdir(exist_ok=True)
            (output / 'plot-S0-energy.png').write_bytes(b'incomplete')
            raise ValueError('Rendering failed')

        failing = StudyApplicationService(postprocessor=fail_after_writing)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / study_id
            with self.assertRaisesRegex(ValueError, 'Rendering failed'):
                failing.import_example(study_id, work_dir=folder)
            self.assertFalse(destination.exists())
            StudyApplicationService().import_example(study_id, work_dir=folder)
            report_path = destination / 'study-report.json'
            plot_path = destination / 'postprocessing/plot-S0-energy.png'
            before = (report_path.read_bytes(), plot_path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Rendering failed'):
                failing.import_example(study_id, work_dir=folder)
            self.assertEqual(before, (report_path.read_bytes(), plot_path.read_bytes()))
            self.assertEqual(list(Path(folder).iterdir()), [destination])

    def test_examples_are_found_from_a_subdirectory_of_the_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            checkout = Path(folder).resolve()
            (checkout / 'examples').mkdir()
            (checkout / 'examples' / 'manifest.json').write_text('{"studies": []}')
            workshop = checkout / 'workshop' / 'executed'
            workshop.mkdir(parents=True)
            self.assertEqual(example_studies._find_examples_root(workshop), checkout / 'examples')
            self.assertEqual(example_studies._find_examples_root(checkout), checkout / 'examples')

    def test_wheel_without_source_examples_returns_an_empty_catalog(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
                example_studies, 'EXAMPLES_ROOT', Path(folder)):
            self.assertEqual(StudyApplicationService().list_examples(), [])
