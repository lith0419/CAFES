"""Per-case run history. Only an in-flight run can change its outcome.

Indexes, rather than scheduler IDs, also identify decisions that launched no
job. While a retry is in flight the preceding result remains available. The
v1 case fields are projections for reports, progress readers and old clients.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal, Mapping, TypedDict

from pyscf_agent.serialization import json_fingerprint, same_json

if TYPE_CHECKING:
    from pyscf_agent.executors.contracts import BatchTask, JobHandle
    from .schema import StudyCase


Document = dict[str, Any]
RunStatus = Literal[
    'prepared', 'submission_unknown', 'pending', 'retired',
    'blocked', 'not_executed', 'succeeded', 'failed', 'unconverged',
]


class RunBinding(TypedDict, total=False):
    definition: Document
    overrides: Document


class CaseRun(RunBinding, total=False):
    """A partial view also represents an empty history or a retired v1 receipt."""
    status: RunStatus
    attempt_count: int
    run_id: str | None
    receipt_path: str | None
    job_id: str
    backend_job_id: str | None
    legacy_report_only: bool
    legacy_case_fingerprint: str
    request: Document | None
    submitted_request: Document
    changed_parameters: list[str]
    label: str
    variables: Document
    operations: list[Document]
    model_spec: Document
    task_report: Document
    task_summary: Document
    task_report_ref: Document


class _RunInputs(TypedDict):
    execution_case: StudyCase
    checkpoint: Document | None
    previous_attempts: int


class RunContext(_RunInputs, total=False):
    attempt: RunBinding


_IN_FLIGHT: frozenset[RunStatus] = frozenset({'prepared', 'submission_unknown', 'pending'})
_HISTORY = {'runs', 'current_run', 'current_result'}
_RESULT = ('task_report', 'task_summary', 'task_report_ref')
_INPUT = ('label', 'variables', 'operations', 'request', 'model_spec')


def _fields(record: Mapping[str, Any], keys: tuple[str, ...]) -> Document:
    return {key: record[key] for key in keys if key in record}


def _copy_inputs(run: CaseRun, checkpoint: Document) -> None:
    if 'label' in checkpoint:
        run['label'] = checkpoint['label']
    if 'variables' in checkpoint:
        run['variables'] = checkpoint['variables']
    if 'operations' in checkpoint:
        run['operations'] = checkpoint['operations']
    if 'request' in checkpoint:
        run['request'] = checkpoint['request']
    if 'model_spec' in checkpoint:
        run['model_spec'] = checkpoint['model_spec']


def _copy_result(run: CaseRun, checkpoint: Document) -> None:
    if 'task_report' in checkpoint:
        run['task_report'] = checkpoint['task_report']
    if 'task_summary' in checkpoint:
        run['task_summary'] = checkpoint['task_summary']
    if 'task_report_ref' in checkpoint:
        run['task_report_ref'] = checkpoint['task_report_ref']


def _copy_receipt(run: CaseRun, execution: Document, *, retired: bool = False) -> None:
    if 'run_id' in execution:
        run['run_id'] = execution['run_id']
    if retired and 'attempt_count' in execution:
        run['attempt_count'] = execution['attempt_count']
    if 'receipt_path' in execution:
        run['receipt_path'] = execution['receipt_path']


def _legacy_runs(checkpoint: Document | None) -> list[CaseRun]:
    """Read v1 without modifying a saved revision or inventing lost results."""
    if not checkpoint:
        return []
    execution = checkpoint.get('execution') or {}
    prior = execution.get('previous')
    runs = _runs(prior) if prior else []
    retired = checkpoint.get('previous_execution')
    if retired:
        prior_run: CaseRun = {}
        _copy_receipt(prior_run, retired, retired=True)
        prior_run['status'] = 'retired'
        runs.append(prior_run)
    report = checkpoint.get('task_report') or checkpoint.get('task_summary') or {}
    pending = execution.get('pending')
    run: CaseRun = {}
    _copy_inputs(run, checkpoint)
    run['status'] = 'pending' if pending else (
        report['execution_status'] if 'execution_status' in report else 'not_executed'
    )
    run['attempt_count'] = execution['attempt_count'] if 'attempt_count' in execution else checkpoint.get('attempt_count', 0)
    _copy_receipt(run, execution)
    if 'case_fingerprint' in checkpoint:
        run['legacy_case_fingerprint'] = checkpoint['case_fingerprint']
    if pending:
        # The case level still holds the previous result until collection.
        run['request'] = execution.get('pending_request')
    else:
        _copy_result(run, checkpoint)
        if not execution and report.get('run_id') and run['status'] not in ('blocked', 'not_executed'):
            run['run_id'] = report['run_id']
            run['legacy_report_only'] = True
    return [*runs, run]


def _runs(checkpoint: Document | None) -> list[CaseRun]:
    if checkpoint and 'runs' in checkpoint:
        history: list[CaseRun] = checkpoint['runs']
        return history
    return _legacy_runs(checkpoint)


def used_run_id(checkpoint: Document | None, run_id: str) -> bool:
    return any(run.get('run_id') == run_id for run in _runs(checkpoint))


def current_run(checkpoint: Document | None) -> CaseRun:
    if not checkpoint:
        return {}
    if 'runs' in checkpoint:
        return _runs(checkpoint)[checkpoint['current_run']]
    return _legacy_runs(checkpoint)[-1]


def is_pending(checkpoint: Document | None) -> bool:
    return current_run(checkpoint).get('status') in _IN_FLIGHT


def run_count(checkpoint: Document | None) -> int:
    """Every run and every dependency block adds one entry; only a run costs an attempt."""
    return len(_runs(checkpoint))


def restore_pending_request(checkpoint: Document, case: StudyCase) -> Document:
    """Bind a v1 pending run to its saved case before changing its status."""
    runs = _legacy_runs(checkpoint)
    run = runs[-1]
    if 'legacy_case_fingerprint' in run:
        contract = {key: getattr(case, key) for key in ('request', 'variables', 'operations', 'model_spec')}
        if run['legacy_case_fingerprint'] != json_fingerprint(contract):
            raise ValueError('Saved inputs differ from the pending execution: ' + case.case_id)
    run['request'] = case.request
    return _project(checkpoint, runs)


def matches_submission(run: CaseRun, receipt: Document, case_id: str, evidence: object) -> bool:
    """Require comparable evidence of the submitted inputs on both sides."""
    run_ids = receipt.get('run_ids')
    if not run.get('run_id') or (run_ids is not None and (
            not isinstance(run_ids, dict) or run_ids.get(case_id) != run['run_id'])):
        return False
    if 'submitted_request' in run:
        if (not isinstance(evidence, dict) or not isinstance(evidence.get('request'), str)
                or evidence.get('run_id') != run['run_id']):
            return False
        return bool(same_json(json.loads(evidence['request']), run['submitted_request']))
    tasks = receipt.get('task_fingerprints')
    if not isinstance(tasks, dict) or not isinstance(evidence, str) or not evidence or tasks.get(case_id) != evidence:
        return False
    cases = receipt.get('case_fingerprints')
    if cases and (not isinstance(cases, dict) or not run.get('legacy_case_fingerprint')
                  or cases.get(case_id) != run['legacy_case_fingerprint']):
        return False
    return True


def _binding(run: CaseRun) -> RunBinding | None:
    if not run.get('definition'):
        return None
    binding: RunBinding = {'definition': run['definition']}
    if 'overrides' in run:
        binding['overrides'] = run['overrides']
    return binding


def run_binding(checkpoint: Document | None) -> RunBinding | None:
    return _binding(current_run(checkpoint))


def report_case(checkpoint: Document) -> Document:
    """Public reports contain one result, never the submitted history."""
    return {key: value for key, value in checkpoint.items() if key not in _HISTORY}


def _association(run: CaseRun) -> Document | None:
    if not run.get('run_id') or run.get('legacy_report_only'):
        return None
    execution: Document = {
        **_fields(run, ('run_id', 'attempt_count', 'receipt_path')),
        'pending': run['status'] in _IN_FLIGHT,
    }
    binding = _binding(run)
    if binding:
        execution['attempt'] = binding
    return execution


def _project(previous: Document, runs: list[CaseRun]) -> Document:
    """Derive the current task and result indexes together with the v1 view."""
    run = runs[-1]
    index = len(runs) - 1
    result = index - 1 if run['status'] in _IN_FLIGHT else index
    source: CaseRun = runs[result] if result >= 0 else {}
    view: Document = {
        **_fields(previous, ('case_id', 'candidate_runs', 'execution_source')),
        **_fields(source, _INPUT + _RESULT),
        'runs': runs, 'current_run': index, 'current_result': result if result >= 0 else None,
        'attempt_count': run['attempt_count'],
    }
    if run['status'] in ('prepared', 'submission_unknown'):
        view['attempt_count'] = source.get('attempt_count', 0)
    execution = _association(run)
    if execution:
        view['execution'] = execution
    return view


def _changed_parameters(before: Document, after: Document, prefix: str = '') -> Iterator[str]:
    """Locate effective edits, including fields changed outside a retry action."""
    for key in sorted(before.keys() | after.keys()):
        path = prefix + key
        if isinstance(before.get(key), dict) and isinstance(after.get(key), dict):
            yield from _changed_parameters(before[key], after[key], path + '.')
        elif key not in before or key not in after or before[key] != after[key]:
            yield path


def _copy_binding(run: CaseRun, binding: RunBinding | None) -> None:
    if binding and 'definition' in binding:
        run['definition'] = copy.deepcopy(binding['definition'])
    if binding and 'overrides' in binding:
        run['overrides'] = copy.deepcopy(binding['overrides'])


def prepare_run(context: RunContext, task: BatchTask, receipt_path: Path | None) -> Document:
    case = context['execution_case']
    previous = context['checkpoint'] or {'case_id': case.case_id}
    run: CaseRun = {
        'run_id': task.run_id, 'status': 'prepared',
        'receipt_path': str(receipt_path) if receipt_path else None,
        'attempt_count': context['previous_attempts'] + 1,
        'request': copy.deepcopy(case.request),
        'submitted_request': json.loads(task.request),
        'overrides': {},
    }
    _copy_binding(run, context.get('attempt'))
    runs = _runs(context['checkpoint'])
    last = next((r['submitted_request'] for r in reversed(runs) if 'submitted_request' in r), None)
    if last is not None:
        run['changed_parameters'] = list(_changed_parameters(last, run['submitted_request']))
    return _project(previous, [*runs, run])


def update_submission(
    checkpoint: Document, *, job: JobHandle | None = None, unknown_path: Path | None = None,
) -> Document:
    runs = _runs(checkpoint)
    run = runs[-1].copy()
    run['status'] = 'pending'
    if unknown_path:
        run['status'] = 'submission_unknown'
        run['receipt_path'] = str(unknown_path)
    if job:
        if job.run_id != run['run_id'] or run.get('job_id', job.job_id) != job.job_id:
            raise ValueError('Submitted handle does not match the current execution')
        run['job_id'] = job.job_id
        run['backend_job_id'] = job.backend_job_id
    return _project(checkpoint, [*runs[:-1], run])


def discard_unsubmitted(checkpoint: Document) -> Document | None:
    """An unsubmitted intent costs no attempt and owns no result."""
    previous = _runs(checkpoint)[:-1]
    return _project(checkpoint, previous) if previous else None


def _record_result(
    previous: Document | None, checkpoint: Document, runs: list[CaseRun], run: CaseRun,
) -> Document:
    from .dmet_branches import preserve_candidates

    _copy_inputs(run, checkpoint)
    _copy_result(run, checkpoint)
    run['status'] = checkpoint['task_report']['execution_status']
    preserve_candidates(previous or {}, checkpoint)
    return _project(checkpoint, [*runs, run])


def finish_run(previous: Document, checkpoint: Document) -> Document:
    runs = _runs(previous)
    if not is_pending(previous) or runs[-1]['run_id'] != checkpoint['task_report']['run_id']:
        raise ValueError('No matching pending run to finish')
    return _record_result(previous, checkpoint, runs[:-1], runs[-1].copy())


def record_blocked(previous: Document | None, checkpoint: Document, binding: RunBinding | None) -> Document:
    """Keep the dependency decision without consuming a scheduler attempt."""
    run: CaseRun = {'run_id': None, 'attempt_count': checkpoint['attempt_count'], 'overrides': {}}
    _copy_binding(run, binding)
    return _record_result(previous, checkpoint, _runs(previous), run)


def retired_receipt(checkpoint: Document, path: Path, run_id: str) -> bool:
    """A blocked case can retain several older completed receipts."""
    prior = _runs(checkpoint)[:-1]
    for run in prior:
        if run.get('receipt_path') == str(path) or run.get('run_id') == run_id:
            return run.get('receipt_path') == str(path) and run.get('run_id') == run_id
    # A legacy block recorded only the latest retired association.
    return any(run['status'] == 'retired' for run in prior)


def validate_result(run: Mapping[str, object], report: object, case_id: str) -> None:
    if (not isinstance(report, dict) or report.get('execution_status') != run['status']
            or (run.get('run_id') and report.get('run_id') != run['run_id'])):
        raise ValueError('TaskReport does not match its saved run: ' + case_id)


def validate_history(checkpoint: Document) -> None:
    """Reject a torn index before using a run ID to collect or resubmit."""
    runs = checkpoint.get('runs')
    index = checkpoint.get('current_run')
    case_id = checkpoint['case_id']
    if (not isinstance(runs, list) or not runs or type(index) is not int or index != len(runs) - 1):
        raise ValueError('Invalid current run index: ' + case_id)
    seen: set[str] = set()
    for i, run in enumerate(runs):
        if (not isinstance(run, dict) or not isinstance(run.get('status'), str)
                or type(run.get('attempt_count')) is not int or run['attempt_count'] < 0
                or not isinstance(run.get('overrides', {}), dict)
                or ('submitted_request' in run and not isinstance(run['submitted_request'], dict))
                or (run.get('definition') and not isinstance(run.get('request'), dict))
                or (i == index and run['status'] == 'retired')
                or (i != index and run['status'] in _IN_FLIGHT)):
            raise ValueError('Invalid run history: ' + case_id)
        run_id = run.get('run_id')
        if run['status'] in _IN_FLIGHT:
            if not run_id or any(key in run for key in _RESULT):
                raise ValueError('Invalid pending run: ' + case_id)
        elif run['status'] != 'retired':
            ref = run.get('task_report_ref')
            if 'task_report' not in run and (not isinstance(ref, dict) or not ref.get('path')):
                raise ValueError('Missing result for run: ' + case_id)
            validate_result(run, run.get('task_report') or run.get('task_summary'), case_id)
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id or run_id in seen:
                raise ValueError('Invalid or repeated run ID: ' + case_id)
            seen.add(run_id)
    expected = _project(checkpoint, runs)
    if checkpoint.get('execution') != expected.get('execution'):
        raise ValueError('Execution association is missing or inconsistent: ' + case_id)
    if ('current_result' not in checkpoint
            or (checkpoint['current_result'] is not None and type(checkpoint['current_result']) is not int)
            or any(checkpoint.get(key) != expected.get(key) for key in
                   ('current_result', 'attempt_count', 'task_report_ref', 'task_summary', 'request'))):
        raise ValueError('Result does not match its run: ' + case_id)
