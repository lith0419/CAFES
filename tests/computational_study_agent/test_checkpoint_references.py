import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from computational_study_agent.study_state import checkpoint_payload, load_checkpoint
from pyscf_agent.artifacts import default_artifact_repository


class CheckpointReferenceTests(unittest.TestCase):
    def test_reuse_unchanged_reports_across_reload_and_revise_only_changed_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'study-state.json'
            state = {
                'schema': 'pyscf-agent.study-state.v1', 'study_id': 'test',
                'cases': {'a': {
                    'attempt_count': 1,
                    'task_report': {'run_id': 'a', 'execution_status': 'succeeded'},
                    'candidate_runs': [{'attempt_count': 1, 'task_report': {'run_id': 'b'}}],
                }},
            }
            repository = default_artifact_repository().with_reference_root(path.parent.resolve())
            with patch.object(default_artifact_repository(), 'with_reference_root', return_value=repository), \
                    patch.object(repository, 'write_json', wraps=repository.write_json) as write:
                first = checkpoint_payload(path, state)
                path.write_text(json.dumps(first))
                state = load_checkpoint(path, 'test')
                saved = checkpoint_payload(path, state)
                self.assertEqual(write.call_count, 2)
                state['cases']['a']['task_report']['message'] = 'updated'
                revised = checkpoint_payload(path, state)
                self.assertEqual(write.call_count, 3)
            old = saved['cases']['a']
            new = revised['cases']['a']
            self.assertEqual(new['candidate_runs'], old['candidate_runs'])
            self.assertNotEqual(new['task_report_ref'], old['task_report_ref'])
            self.assertNotIn('message', load_checkpoint(path, 'test')['cases']['a']['task_report'])

    def test_copied_and_moved_results_stay_with_the_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            original = root / 'original' / 'scan'
            path = original / 'study-state.json'
            saved = checkpoint_payload(path, {
                'schema': 'pyscf-agent.study-state.v1', 'study_id': 'scan',
                'cases': {'a': {'attempt_count': 1, 'task_report': {
                    'run_id': 'a', 'execution_status': 'succeeded', 'value': 'local',
                }}},
            })
            ref = saved['cases']['a']['task_report_ref']
            relative = Path(ref['path'])
            self.assertEqual(relative.parent, Path('case-reports'))
            path.write_text(json.dumps(saved))
            copied = shutil.copytree(original, root / 'copy' / 'scan')
            duplicate = copied / path.name
            source = original / relative
            source.write_text(json.dumps({'run_id': 'a', 'execution_status': 'succeeded', 'value': 'original'}))

            for spelling in (str(relative), str(source)):
                ref['path'] = spelling
                duplicate.write_text(json.dumps(saved))
                loaded = load_checkpoint(duplicate, 'scan')
                self.assertEqual(loaded['cases']['a']['task_report']['value'], 'local')
                self.assertEqual(checkpoint_payload(duplicate, loaded)['cases']['a']['task_report_ref']['path'],
                                 str(relative))
                self.assertEqual(json.loads(duplicate.read_text()), saved)

            held = (copied / relative).rename(copied / 'held.json')
            with self.assertRaisesRegex(ValueError, 'Cannot read Study execution record'):
                load_checkpoint(duplicate, 'scan')
            held.rename(copied / relative)
            path.write_text(json.dumps(saved))
            moved = original.rename(root / 'moved')
            self.assertEqual(load_checkpoint(moved / path.name, 'scan')['cases']['a']['task_report']['value'],
                             'original')
            for bad in (root / 'other-study' / relative, root / 'scan' / 'external' / relative.name,
                        Path('..') / 'scan' / relative):
                ref['path'] = str(bad)
                duplicate.write_text(json.dumps(saved))
                with self.subTest(path=bad), self.assertRaises(ValueError):
                    load_checkpoint(duplicate, 'scan')

            ref['path'] = str(source)
            duplicate.write_text(json.dumps(saved))
            (copied / relative).unlink()
            (copied / relative).symlink_to(moved / relative)
            with self.assertRaises(ValueError):
                load_checkpoint(duplicate, 'scan')


    def test_loads_existing_file_backed_report_with_run_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'report.json').write_text(json.dumps({'run_id':'case-0001','execution_status':'succeeded'}))
            payload={'schema':'pyscf-agent.study-state.v1','study_id':'old-study','cases':{'case-0001':{'attempt_count':1,'task_report_ref':{'path':'report.json'},'task_summary':{'run_id':'case-0001','execution_status':'succeeded'},'execution':{'run_id':'case-0001','pending':False,'attempt_count':1}}}}
            (root/'study-state.json').write_text(json.dumps(payload))
            loaded=load_checkpoint(root/'study-state.json','old-study')
            self.assertEqual(loaded['cases']['case-0001']['task_report']['execution_status'],'succeeded')
            self.assertNotIn('task_report_ref',loaded['cases']['case-0001'])
            self.assertEqual(json.loads((root/'study-state.json').read_text()),payload)
