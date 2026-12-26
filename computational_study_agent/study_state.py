"""One Study checkpoint owns its tasks and their current runs."""

from __future__ import annotations

from pyscf_agent.schema_contracts import TASK_REPORT_SCHEMA
from pyscf_agent.serialization import json_fingerprint

import copy
import json
import threading
from pathlib import Path
from typing import Any, Dict, Iterable

from .case_runs import is_pending, run_count, validate_history, validate_result


REPORT_LOCK = threading.RLock()


def result_revision(cases: Dict[str, Dict[str, Any]]) -> str:
    """Identify the same set of task results in a compact checkpoint or a public report."""
    results = {}
    for case_id, case in cases.items():
        task = case.get('task_summary') or case.get('task_report') or {}
        # During a retry the last result remains visible until the new run finishes.
        results[case_id] = (case.get('attempt_count'), task.get('run_id'),
                            'pending' if is_pending(case) else task.get('execution_status'))
    revision: str = json_fingerprint(results)
    return revision


def mark_still_to_run(state: Dict[str, Any], case_ids: Iterable[str]) -> None:
    """Record the scope of the current invocation by the runs its cases had before it."""
    cases = state.get('cases') or {}
    state['submission']['runs_before'] = {case_id: run_count(cases.get(case_id)) for case_id in sorted(case_ids)}


def cases_still_to_run(directory: Path, state: Dict[str, Any]) -> set[str]:
    """Cases the running invocation has not reached yet: their saved results are from an earlier one.

    Once the invocation stops, the saved results stand again.
    """
    from .locking import study_is_locked

    cases = state.get('cases') or {}
    before = (state.get('submission') or {}).get('runs_before') or {}
    waiting = {case_id for case_id, count in before.items() if run_count(cases.get(case_id)) <= count}
    return waiting if waiting and study_is_locked(directory) else set()


def checkpoint_artifact(checkpoint: Dict[str, Any], kind: str) -> Dict[str, Any] | None:
    """Retries append artifacts in execution order. Never fall back to stale evidence."""
    report = checkpoint.get('task_report') if isinstance(checkpoint, dict) else None
    artifacts = report.get('artifacts') if isinstance(report, dict) else None
    if not isinstance(artifacts, list):
        return None
    for artifact in reversed(artifacts):
        if isinstance(artifact, dict) and artifact.get('kind') == kind:
            path = artifact.get('path')
            return copy.deepcopy(artifact) if isinstance(path, str) and path.strip() else None
    return None


def case_index(records: Any, label: str) -> Dict[str, Dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError('{0} must be a case list'.format(label))
    result = {}
    for record in records:
        case_id = record.get('case_id') if isinstance(record, dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or case_id in result:
            raise ValueError('{0} has a missing or duplicate case_id'.format(label))
        result[case_id] = record
    return result


def read_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError('Cannot read Study execution record: {0}'.format(path)) from exc
    if not isinstance(payload, dict):
        raise ValueError('Invalid Study execution record: {0}'.format(path))
    return payload


def local_path(directory: Path, relative: str) -> Path:
    """Check the destination, including any symlinks, before touching a file."""
    if '..' in Path(relative).parts:
        raise ValueError('Invalid relative Study path')
    target = (directory / relative).resolve()
    target.relative_to(directory)
    return target


def local_array_inputs(record: Dict[str, Any], directory: Path) -> None:
    """Rebase Study-owned input arrays on a fresh read, never submitted job evidence."""
    from pyscf_agent.artifacts.arrays import array_references, is_managed_array_name

    for key in ('request', 'definition', 'overrides', 'prepared_task'):
        for ref in array_references(record.get(key)):
            path = Path(ref.get('path') or '')
            if (path.is_absolute() and path.parent.name == 'arrays'
                    and path.parent.parent.name == directory.name and is_managed_array_name(path.name)):
                target = local_path(directory, 'arrays/' + path.name)
                if target.name != path.name:
                    raise ValueError('Study array name differs from its reference.')
                ref['path'] = str(target)


def local_task_report(report: Dict[str, Any], directory: Path, study_id: str) -> Dict[str, Any]:
    """Rebase local case outputs on read, keeping the submitted inputs and job handles intact."""
    raw = report.get('work_dir')
    if not isinstance(raw, str):
        return report
    work = Path(raw)
    if not work.is_absolute() or work.name != 'cases' or work.is_relative_to(directory):
        return report
    original = next((parent for parent in work.parents if parent.name == study_id), None)
    if original is None:
        return report
    view = {**report, 'work_dir': str(local_path(directory, str(work.relative_to(original))))}
    if report.get('artifacts'):
        artifacts = []
        for item in report['artifacts']:
            path = Path(item.get('path') or '')
            if path.is_relative_to(original):
                item = {**item, 'path': str(local_path(directory, str(path.relative_to(original))))}
            artifacts.append(item)
        view['artifacts'] = artifacts
    return view


def _receipt_paths(record: Dict[str, Any], directory: Path, study_id: str, *, saving: bool) -> None:
    """Keep receipt associations portable without changing scheduler handles."""
    for field in (None, 'execution', 'previous_execution'):
        entry = record.get(field) if field else record
        if not isinstance(entry, dict) or not entry.get('receipt_path'):
            continue
        path = Path(entry['receipt_path'])
        if path.name != 'execution-receipt.json' or '..' in path.parts:
            raise ValueError('Invalid Study receipt path')
        if path.is_absolute():
            if path.is_relative_to(directory):
                path = path.relative_to(directory)
            elif study_id in path.parts:
                # Resolve a legacy absolute receipt under the opened copy only.
                path = path.relative_to(next(parent for parent in path.parents if parent.name == study_id))
            else:
                # Imported pre-0.3.1 child runs can belong to a sibling Study.
                # Collection checks that checkpoint's parent and task identity.
                path.relative_to(directory.parent)
                continue
        value = str(path) if saving else str(local_path(directory, str(path)))
        if field:
            record[field] = {**entry, 'receipt_path': value}
        else:
            entry['receipt_path'] = value


def _report_reference(reference: Dict[str, Any], directory: Path, study_id: str) -> Dict[str, Any]:
    """Relocate only the old, revision-addressed layout. Never probe the old root."""
    raw = reference.get('path')
    if not isinstance(raw, str) or not raw.strip() or '..' in Path(raw).parts:
        raise ValueError('Invalid Study task report path')
    path = Path(raw)
    if path.is_absolute():
        if path.is_relative_to(directory):
            path = path.relative_to(directory)
        elif (path.parts[-3:-1] == (study_id, 'case-reports')
              and path.suffix == '.json'):
            path = Path('case-reports', path.name)
        else:
            raise ValueError('Task report path does not belong to this Study')
    return {**reference, 'path': path.as_posix()}


class _StoredReport(dict[str, Any]):
    """Keep the file association off the wire and out of report comparisons."""

    def attach(self, directory: Path, reference: Dict[str, Any]) -> None:
        self.directory = directory
        self.reference = reference
        self.digest = json_fingerprint(self)

    def unchanged(self, directory: Path) -> bool:
        return (
            getattr(self, 'directory', None) == directory
            and self.digest == json_fingerprint(self)
            and local_path(directory, self.reference['path']).is_file()
        )


def _hydrate_record(record: Dict[str, Any], directory: Path, study_id: str, *, include_reports: bool) -> None:
    local_array_inputs(record, directory)
    # The compatibility view repeats the inputs of the current run.
    attempt = (record.get('execution') or {}).get('attempt')
    if isinstance(attempt, dict):
        local_array_inputs(attempt, directory)
    _receipt_paths(record, directory, study_id, saving=False)
    reference = record.get('task_report_ref')
    if isinstance(reference, dict):
        reference = _report_reference(reference, directory, study_id)
        if include_reports and record.get('task_report') is None:
            payload = read_json(local_path(directory, reference['path']))
            report = _StoredReport(local_task_report(payload, directory, study_id))
            report.attach(directory, reference)
            record['task_report'] = report
            record.pop('task_report_ref')
            record.pop('task_summary', None)
        else:
            record['task_report_ref'] = reference
    elif include_reports and isinstance(record.get('task_report'), dict):
        record['task_report'] = local_task_report(record['task_report'], directory, study_id)
    # The current result is loaded once through the case-level projection.
    for run in record.get('runs') or []:
        _hydrate_record(run, directory, study_id, include_reports=False)
    for candidate in record.get('candidate_runs') or []:
        _hydrate_record(candidate, directory, study_id, include_reports=include_reports)
    previous = (record.get('execution') or {}).get('previous')
    if previous:
        _hydrate_record(previous, directory, study_id, include_reports=include_reports)


def checkpoint_payload(path: Path, state: Dict[str, Any]) -> Dict[str, Any]:
    """Write each result first; the checkpoint contains only its ref and status."""
    from pyscf_agent.artifacts import default_artifact_repository
    from pyscf_agent.artifacts.task_storage import compact_task_payload

    directory = path.parent.resolve()
    repository = default_artifact_repository().with_reference_root(directory)

    def compact_record(case_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
        entry = dict(record)
        _receipt_paths(entry, directory, state['study_id'], saving=True)
        report = entry.pop('task_report', None)
        if 'runs' in entry:
            # Older runs usually already have immutable refs. Only the current
            # result is hydrated and can need a new revision on this write.
            runs = entry['runs']
            index = entry['current_result']
            if index is not None and report is not None:
                runs[index]['task_report'] = report
            entry['runs'] = [compact_record(case_id, run) for run in runs]
            if index is not None and report is not None:
                record['task_report'] = runs[index]['task_report']
                result = entry['runs'][index]
                entry['task_report_ref'] = result['task_report_ref']
                entry['task_summary'] = result['task_summary']
            validate_history(entry)
            report = None
        if isinstance(report, dict):
            if not isinstance(report, _StoredReport) or not report.unchanged(directory):
                folder = local_path(directory, 'case-reports')
                report = _StoredReport(compact_task_payload(report, folder))
                report.setdefault('schema', TASK_REPORT_SCHEMA)
                # Never replace the result still referenced by the previous index.
                revision = json_fingerprint([case_id, entry.get('attempt_count'), report])
                target = local_path(folder, revision + '.json')
                reference = repository.register_existing(
                    target, kind='task-report', mime_type='application/json; charset=utf-8',
                )
                if reference is None:
                    reference = repository.write_json(target, report, kind='task-report')
                report.attach(directory, reference)
                record['task_report'] = report
            entry['task_report_ref'] = dict(report.reference)
            entry['task_summary'] = {
                'run_id': report.get('run_id'),
                'execution_status': report.get('execution_status'),
            }
        elif isinstance(entry.get('task_report_ref'), dict):
            entry['task_report_ref'] = _report_reference(entry['task_report_ref'], directory, state['study_id'])
        if 'candidate_runs' in entry:
            entry['candidate_runs'] = [compact_record(case_id, candidate) for candidate in entry['candidate_runs']]
        execution = entry.get('execution') or {}
        if execution.get('previous'):
            entry['execution'] = {**execution, 'previous': compact_record(case_id, execution['previous'])}
        return entry

    cases = {case_id: compact_record(case_id, record) for case_id, record in state['cases'].items()}
    return {**state, 'cases': cases}


def load_checkpoint(path: Path, study_id: str, *, include_reports: bool = True) -> Dict[str, Any]:
    """Validate and normalize persisted execution data at the loading boundary."""
    directory = path.parent.resolve()
    try:
        payload = read_json(local_path(directory, path.name))
    except ValueError as exc:
        raise ValueError('Unreadable study checkpoint: {0}'.format(path)) from exc
    if payload.get('schema') != 'pyscf-agent.study-state.v1':
        raise ValueError('Invalid study checkpoint schema: {0}'.format(path))
    if payload.get('study_id') != study_id:
        raise ValueError('Study checkpoint belongs to a different study')
    cases = payload.get('cases')
    if not isinstance(cases, dict):
        raise ValueError('Invalid study checkpoint cases: {0}'.format(path))
    for case_id, checkpoint in cases.items():
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('attempt_count'), int):
            raise ValueError('Invalid case checkpoint: {0}'.format(case_id))
        if checkpoint.setdefault('case_id', case_id) != case_id:
            raise ValueError('Checkpoint case identity differs from its key')
        if any(key in checkpoint for key in ('runs', 'current_result', 'current_run')):
            validate_history(checkpoint)
        execution = checkpoint.get('execution')
        if execution is not None and (
            not isinstance(execution, dict) or not isinstance(execution.get('pending'), bool)
            or not isinstance(execution.get('run_id'), str) or not execution['run_id']
            or not isinstance(execution.get('attempt_count'), int) or execution['attempt_count'] < 1
        ):
            raise ValueError('Invalid execution association: {0}'.format(case_id))
        _hydrate_record(checkpoint, directory, study_id, include_reports=include_reports)
        if include_reports and 'runs' in checkpoint and checkpoint['current_result'] is not None:
            result = checkpoint['runs'][checkpoint['current_result']]
            result.pop('task_report_ref', None)
            result.pop('task_summary', None)
            result['task_report'] = checkpoint.get('task_report')
            validate_result(result, result['task_report'], case_id)
        report = checkpoint.get('task_report')
        if report is None and isinstance(checkpoint.get('task_report_ref'), dict):
            report = checkpoint.get('task_summary')
        if not (execution or {}).get('pending'):
            if not isinstance(report, dict):
                raise ValueError('Case checkpoint has neither a result nor a pending execution: {0}'.format(case_id))
            previous = checkpoint.get('previous_execution')
            if previous is not None:
                if execution or report.get('execution_status') != 'blocked':
                    raise ValueError('Invalid dependency block: ' + case_id)
                if (
                    not isinstance(previous, dict) or previous.get('pending') is not False
                    or not previous.get('run_id') or previous.get('attempt_count') != checkpoint['attempt_count']
                ):
                    raise ValueError('Invalid previous execution: ' + case_id)
            if execution:
                if report.get('run_id') is None:
                    report['run_id'] = execution['run_id']
                if report['run_id'] != execution['run_id']:
                    raise ValueError('TaskReport does not match the current task run: {0}'.format(case_id))
    return payload
