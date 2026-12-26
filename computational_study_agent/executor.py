from __future__ import annotations

from pyscf_agent.serialization import json_fingerprint, same_json


import copy
import json
import time
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from uuid import uuid4
from typing import Any, Dict, Iterable, List, Optional, Set

from pyscf_agent.artifacts import default_artifact_repository
from pyscf_agent.paths import resolve_work_dir
from pyscf_agent.executors import (
    BatchExecutionResult,
    BatchTask,
    BatchTaskExecutor,
    ExecutorContractError,
    JobConflictError,
    SubmissionIncompleteError,
    SubmissionRejectedError,
    TaskExecutor,
    get_local_executor,
)
from pyscf_agent.lifecycle import (
    begin_study_execution,
    complete_study_execution,
    synchronize_study_report_lifecycle,
    transition_lifecycle,
)
from pyscf_agent.workflow_gates import gate_artifact_documents

from .case_runs import (
    current_run, discard_unsubmitted, finish_run, is_pending, prepare_run,
    matches_submission, record_blocked, report_case, restore_pending_request, retired_receipt,
    run_binding, update_submission, used_run_id,
)
from .locking import study_lock
from .planner import build_study_plan
from .study_state import REPORT_LOCK, case_index, load_checkpoint, local_array_inputs, mark_still_to_run, read_json, checkpoint_payload
from .case_dependencies import (
    blocked_dependency_report, resolve_case_initial_state as _resolve_case_initial_state,
    case_dependencies, live_dependencies,
)
from .reports import merge_case_records, update_study_report
from .study_store import StudyStore
from .case_summary import case_summary as _case_summary, comparison_table_text, observable_artifact_payload, study_summary
from .costing import (
    CostApprovalRequired, bind_execution_resources, check_retry_budget, ensure_plan_cost_estimate,
)
from .execution_receipts import (
    StudyExecutionInterrupted,
    StudyExecutionBusy as StudyExecutionBusy,
    batches_from_receipt,
    checkpointed_collection,
    discover_receipts,
    executor_identity,
    inspect_receipt,
    jobs_from_receipt,
    load_receipt,
    new_receipt,
    receipt_path,
    receipt_subset,
    same_executor,
    write_receipt,
)
from .gates.runtime import evaluate_study_gates
from .gates.presentation import build_report_workflow_from_gate_decisions
from .postprocessing import run_postprocessing
from .schema import StudyCase, StudyPlan, StudyReport
from .normalization import normalize_system_type
from computational_study_agent.datasets.hamiltonian.finalize import finalize_hamiltonian_dataset


STUDY_STATE_SCHEMA = 'pyscf-agent.study-state.v1'
AWAITING_RESULTS_SUMMARY = 'Awaiting updated task results.'
RETRYABLE_CASE_STATUSES = {'failed', 'unconverged'}
def _serialized_execution(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        plan = args[0]
        if not isinstance(plan, StudyPlan):
            plan = build_study_plan(plan)
            args = (plan, *args[1:])
        root = resolve_work_dir(kwargs.get('work_dir')).resolve()
        directory = (root / plan.study_id).resolve()
        directory.relative_to(root)
        if directory == root:
            raise ValueError('Study must have its own directory')
        with study_lock(directory, wait_seconds=30.0 if kwargs.get('collect_only') else 0.0):
            return function(*args, **kwargs)
    return guarded


def _same_case(case, record) -> bool:
    """Compare the saved computational inputs, not the display label."""
    return isinstance(record.get('request'), dict) and all(
        same_json(getattr(case, key), record[key])
        for key in ('request', 'variables', 'operations') if key in record
    )


def _dependency_block(checkpoint):
    """The reason a case was blocked before it could be submitted."""
    run = current_run(checkpoint)
    if run.get('status') != 'blocked' or run.get('run_id'):
        return None
    return ((checkpoint.get('task_report') or {}).get('validation_errors') or [None])[0]


def bound_case_request(case, checkpoint, attempt):
    """Recover the exact submitted inputs while the case definition is unchanged."""
    if not attempt or not same_json(attempt['definition'], case.request):
        return None
    return replace(case, request=current_run(checkpoint)['request'])


def _sanitize_run_token(value: str) -> str:
    token = ''.join(
        character if character.isascii() and character.isalnum() or character in ('-', '_') else '-'
        for character in value
    )
    token = token.strip('-_')
    return token or 'case'


def _case_run_id(case_id: str) -> str:
    """A directory name for one case, with room for an attempt suffix."""
    token = _sanitize_run_token(case_id)
    if len(token) <= 80 and case_id.isascii():
        return token
    # Distinct names must stay distinct after shortening or transliteration.
    return '{0}-{1}'.format(token[:71].rstrip('-_'), json_fingerprint(case_id)[:8])


def _write_json(
    path: Path,
    payload: Any,
    *,
    kind: Optional[str] = None,
    description: str = '',
) -> Dict[str, Any]:
    artifact_kind = kind or path.stem
    return default_artifact_repository().write_json(
        path,
        payload,
        kind=artifact_kind,
        description=description,
    )


def _write_json_atomic(
    path: Path,
    payload: Any,
    *,
    kind: str,
    description: str = '',
) -> Dict[str, Any]:
    """Persist checkpoints atomically so an interrupted study has a valid prior state."""
    if kind == 'study-state':
        payload = checkpoint_payload(path, payload)
    return default_artifact_repository().write_json(
        path,
        payload,
        kind=kind,
        description=description,
        atomic=True,
    )


def _load_study_state(path: Path, plan: StudyPlan, *, initial_cases=None) -> Dict[str, Any]:
    default = {
        'schema': STUDY_STATE_SCHEMA,
        'study_id': plan.study_id,
        'orbital_storage': 'artifacts',
        'lifecycle': copy.deepcopy(plan.lifecycle),
        'cases': initial_cases or {},
    }
    if not path.is_file():
        if initial_cases is None and ((path.parent / 'study-report.json').exists() or discover_receipts(path.parent)):
            raise ValueError('Study checkpoint is missing for an existing execution: {0}'.format(path))
        return default
    payload = load_checkpoint(path, plan.study_id)
    if payload.get('parent_study'):
        raise ValueError('Historical child execution is read-only; resume tasks under the original Study')
    # RC8 left pending inputs in the saved plan. Recover them before either
    # reconciliation or collection can materialize a run without its request.
    missing = [key for key, case in payload['cases'].items()
               if 'runs' not in case and is_pending(case) and current_run(case).get('request') is None]
    if missing:
        from .grid.execution import execution_case, grid_overrides

        saved = StudyPlan.from_dict(StudyStore(path.parent).load_plan(plan.study_id))
        stored = {case.case_id: case for case in saved.cases}
        overrides = grid_overrides(saved, path.parent)
        for key in missing:
            if key not in stored:
                raise ValueError('No saved definition for pending execution: ' + key)
            base = execution_case(stored[key], saved.grid_refinement, overrides)
            resolved, error = _resolve_case_initial_state(base, payload)
            if error:
                raise ValueError('Cannot recover pending execution: ' + error)
            payload['cases'][key] = restore_pending_request(payload['cases'][key], resolved)
    payload.pop('study_fingerprint', None)
    if not isinstance(payload.get('lifecycle'), dict):
        payload['lifecycle'] = copy.deepcopy(plan.lifecycle)
    return payload


def _bind_stored_request(case, stored):
    """Recover an unchanged case's original spelling without relaxing its identity."""
    if not stored or same_json(case.request, stored.get('request')):
        return case
    original = StudyCase.from_dict(stored)
    if (_same_case(replace(case, request=original.request), stored)
            and same_json(case.inputs, original.inputs)):
        return replace(case, request=original.request, prepared_task=original.prepared_task)
    return case


def _study_context(study_dir, plan, supplied_report, *, review_kind, collect_only, retry=False):
    """Load one Study and keep its complete task plan across subset executions."""
    if supplied_report is not None and supplied_report.get('study_id') != plan.study_id:
        raise ValueError('The reviewed plan and report must belong to the same Study')
    store = StudyStore(study_dir)
    adaptive_path = store.adaptive_report_path
    report_path = store.report_path(supplied_report)
    persisted = report_path.is_file()
    previous = store.load_report(plan.study_id) if persisted else copy.deepcopy(supplied_report or {})
    if previous and (previous.get('study_id') != plan.study_id or previous.get('system_type') != plan.system_type):
        raise ValueError('Saved report belongs to a different Study or system type')
    previous_cases = case_index(previous.get('cases') or [], 'Study report')
    if not persisted and any(
        (case.get('task_report') or {}).get('execution_status') not in (None, 'blocked', 'not_executed')
        for case in previous_cases.values()
    ):
        raise ValueError('Historical results require saved execution evidence; the supplied report is read-only')
    saved = store.load_plan(plan.study_id) if store.plan_path.is_file() else None
    probe = ((saved or {}).get('workflow_provenance') or {}).get('direct_active_space_probe')
    if review_kind and probe:
        # The probe ran only the cases that needed orbital evidence. The review covers the whole Study.
        saved['cases'] = merge_case_records(probe['target_cases'], saved['cases'])
    known = case_index(saved['cases'] if saved else list(previous_cases.values()), 'Stored Study plan')
    if saved and not retry and not review_kind:
        plan.cases = [_bind_stored_request(case, known.get(case.case_id)) for case in plan.cases]
    selected = case_index([case.to_dict() for case in plan.cases], 'Execution plan')
    if review_kind and known and not set(selected).issubset(known):
        raise ValueError('Review contains tasks outside the Study')
    full = copy.deepcopy(saved or plan.to_dict())
    base_cases = saved['cases'] if saved else [
        StudyCase.from_dict(case).to_dict() for case in previous_cases.values()
    ]
    if retry:
        # An approved retry describes one attempt, never a new Study definition.
        if not saved or not set(selected).issubset(known):
            raise ValueError('Retry requires a saved Study containing every selected case')
    elif collect_only and saved:
        # The persisted plan defines the work already submitted. A subset is a view, not a new plan.
        if any(key not in known or not _same_case(StudyCase.from_dict(case), known[key])
               for key, case in selected.items()):
            raise ValueError('Collect inputs differ from the executed plan')
    else:
        full['cases'] = merge_case_records(base_cases, list(selected.values()))
        full['observables'] = list(dict.fromkeys((full.get('observables') or []) + plan.observables))
        if len(full['cases']) == len(selected):
            full['resource_policy'] = copy.deepcopy(plan.resource_policy)
            full['cost_estimate'] = copy.deepcopy(plan.cost_estimate)
    full_plan = StudyPlan.from_dict(full)

    # Import completed pre-existing stage/child results once, without submitting or moving runs.
    state_path = study_dir / 'study-state.json'
    initial_cases = {} if persisted and not state_path.exists() and (
        report_path == adaptive_path or (not previous_cases and not discover_receipts(study_dir))
    ) else None
    loaded = {}
    for key, case in previous_cases.items():
        reference = case.pop('task_reference', None)
        source = Path(reference['checkpoint']).resolve() if reference else state_path
        if source != state_path:
            source.relative_to(study_dir.resolve().parent)
            if source not in loaded:
                loaded[source] = load_checkpoint(source, reference['study_id'])
            state = loaded[source]
            owner = state.get('parent_study') or {}
            if owner and owner.get('study_id') != plan.study_id:
                raise ValueError('Historical execution belongs to a different Study')
            case = copy.deepcopy(state['cases'].get(key) or {})
            if not case or is_pending(case):
                raise ValueError('Collect the historical execution before migrating its tasks')
            initial_cases = initial_cases or {}
        if initial_cases is not None:
            case = copy.deepcopy(case)
            case.pop('task_reference', None)
            case.setdefault('attempt_count', 1 if case.get('task_report') else 0)
            case.setdefault('task_report', {'execution_status': 'not_executed', 'structured_results': {}})
            initial_cases[key] = case
    if initial_cases:
        # Historical retries may have changed the request as well as the result.
        known.update({key: {**known.get(key, {}), **case} for key, case in initial_cases.items()})
        full_plan.cases = [
            StudyCase.from_dict(known[case.case_id])
            if case.case_id in initial_cases and (collect_only or case.case_id not in selected)
            else case
            for case in full_plan.cases
        ]
    return previous, full_plan, initial_cases, known


def _complete_task_view(plan, state, updated_cases, previous, study_dir):
    """Project every task's current run; retain annotations on unchanged results."""
    changed = {case['case_id']: case for case in updated_cases}
    old_cases = {case['case_id']: case for case in previous.get('cases') or []}
    old_rows = {row['case_id']: row for row in previous.get('comparison_table') or []}
    cases, comparison = [], []
    for case in plan.cases:
        key = case.case_id
        record = copy.deepcopy(report_case(changed.get(key) or state['cases'].get(key) or case.to_dict()))
        record.pop('task_reference', None)
        execution = record.get('execution') or {}
        if execution.get('pending') or not record.get('task_report'):
            record['task_report'] = {
                'execution_status': 'pending' if execution.get('pending') else 'not_executed',
                'structured_results': {},
            }
        unchanged = record.get('task_report') == old_cases.get(key, {}).get('task_report')
        row = copy.deepcopy(old_rows.get(key, {})) if unchanged else {}
        row.update(_case_summary(
            case, record['task_report'], plan.observables, study_dir,
            execution_source=record.get('execution_source') or 'resumed',
            attempt_count=record.get('attempt_count', 0),
        ))
        cases.append(record)
        comparison.append(row)
    return cases, comparison


def _normalize_case_ids(values: Optional[Iterable[Any]]) -> Set[str]:
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {
        str(value).strip()
        for value in values
        if str(value).strip()
    }


def _normalize_statuses(values: Optional[Iterable[Any]]) -> Set[str]:
    if not isinstance(values, (list, tuple, set)):
        return set()
    return {
        str(value).strip().lower()
        for value in values
        if str(value).strip()
    }


def _non_negative_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _checkpoint_case_report(
    case,
    task_report: Dict[str, Any],
    *,
    attempt_count: int,
    execution_source: str,
) -> Dict[str, Any]:
    return {
        'case_id': case.case_id,
        'label': case.label,
        'variables': copy.deepcopy(case.variables),
        'operations': copy.deepcopy(case.operations),
        'request': copy.deepcopy(case.request),
        'task_report': copy.deepcopy(task_report),
        'attempt_count': int(attempt_count),
        'execution_source': execution_source,
    }


def _supports_independent_batch(executor: TaskExecutor) -> bool:
    return (
        getattr(executor, 'supports_independent_batch', None) is True
        and isinstance(executor, BatchTaskExecutor)
    )


def _case_execution_context(
    case: Any,
    study_state: Dict[str, Any],
    *,
    resume: bool,
    selected_case_ids: Set[str],
    selected_statuses: Set[str],
    max_case_attempts: int,
) -> Dict[str, Any]:
    execution_case, dependency_error = _resolve_case_initial_state(case, study_state)
    checkpoint = study_state['cases'].get(case.case_id)
    same_inputs = (
        isinstance(checkpoint, dict)
        and isinstance(checkpoint.get('task_report'), dict)
        and _dependency_block(checkpoint) == dependency_error
        # A blocked case saves its definition because its donor is unresolved.
        and _same_case(case if dependency_error else execution_case, checkpoint)
    )
    checkpoint_matches = resume and same_inputs
    previous_status = str(
        (checkpoint.get('task_report') or {}).get('execution_status')
        if isinstance(checkpoint, dict)
        else ''
    ).strip().lower()
    previous_attempts = (
        _non_negative_int(checkpoint.get('attempt_count'))
        if isinstance(checkpoint, dict)
        else 0
    )
    explicitly_selected = (
        case.case_id in selected_case_ids
        or previous_status in selected_statuses
    )
    should_execute = not checkpoint_matches or not resume or explicitly_selected
    execution_source = 'executed'
    if checkpoint_matches and not explicitly_selected:
        if previous_status in ('succeeded', 'blocked'):
            should_execute = False
            execution_source = 'resumed'
        elif (
            previous_status in RETRYABLE_CASE_STATUSES
            and previous_attempts >= max_case_attempts
        ):
            should_execute = False
            execution_source = 'attempt_limit_reached'
        elif previous_status in RETRYABLE_CASE_STATUSES:
            should_execute = True
        elif previous_status == 'not_executed':
            should_execute = True
        else:
            should_execute = False
            execution_source = 'resumed'
    if (selected_case_ids or selected_statuses) and not explicitly_selected:
        should_execute = False
        execution_source = 'resumed'
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('task_report'), dict):
            raise ValueError('Unselected case has no result to retain: {0}'.format(case.case_id))
    return {
        'execution_case': execution_case,
        'dependency_error': dependency_error,
        'same_inputs': same_inputs,
        'checkpoint': checkpoint,
        'checkpoint_matches': checkpoint_matches,
        'previous_attempts': previous_attempts,
        'should_execute': should_execute,
        'execution_source': execution_source,
    }


def _supports_recoverable_batch(executor: TaskExecutor) -> bool:
    return (
        getattr(executor, 'supports_recoverable_batch', False) is True
        and all(callable(getattr(executor, name, None)) for name in (
        'submit_independent_tasks',
        'wait_for_independent_tasks',
        'collect_independent_tasks',
        ))
    )


def _supports_process_submission(executor):
    return executor_identity(executor).get('location') == 'child_process'


def _execution_receipt_artifact(path: Path) -> Dict[str, Any]:
    reference = default_artifact_repository().register_existing(
        path,
        kind='execution-receipt',
        mime_type='application/json; charset=utf-8',
        description=(
            'Submitted scheduler handles used to inspect and collect this study '
            'without resubmitting completed tasks'
        ),
    )
    if reference is None:
        raise FileNotFoundError('Execution receipt is unavailable: {0}'.format(path))
    return reference


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    with REPORT_LOCK:
        _write_json_atomic(path, state, kind='study-state',
                           description='Per-case results and current execution association')


def _check_receipt_job(checkpoint, job):
    run = current_run(checkpoint)
    if (not job or run.get('run_id') != job.run_id
            or run.get('job_id', job.job_id) != job.job_id
            or run.get('backend_job_id', job.backend_job_id) != job.backend_job_id):
        raise ValueError('Execution receipt does not match the current task run')


def _collect_receipt(executor, path: Path, state, contexts, state_path, *, wait: bool) -> BatchExecutionResult:
    receipt = load_receipt(path)
    jobs = jobs_from_receipt(receipt) if receipt else {}
    if not jobs or set(jobs) != set(receipt.get('task_ids') or jobs):
        raise ValueError('Submission outcome is unknown; reconcile the existing execution before retrying: {0}'.format(path))
    if receipt.get('study_id') != state['study_id']:
        raise ValueError('Execution receipt belongs to a different study')
    # Validate the target before querying or fetching a persisted handle.
    if not same_executor(receipt.get('executor'), executor):
        raise ValueError('Execution receipt belongs to a different executor')
    recovered = {}
    for context in contexts:
        key = context['execution_case'].case_id
        checkpoint = state['cases'][key]
        _check_receipt_job(checkpoint, jobs.get(key))
        # A crash can leave the submitted receipt durable before its job IDs
        # reached the checkpoint. Repair that association without resubmission.
        if 'runs' in checkpoint and not current_run(checkpoint).get('job_id'):
            recovered[key] = update_submission(checkpoint, job=jobs[key])
    if recovered:
        state['cases'].update(recovered)
        _save_state(state_path, state)
    batches = batches_from_receipt(receipt)
    if not wait and receipt.get('status') != 'collected':
        inspected = inspect_receipt(receipt, executor)
        if inspected.get('status') != 'results_available':
            raise StudyExecutionInterrupted('Execution results are not all available yet; inspect and collect later.', inspected)
    try:
        if batches:
            if wait:
                executor.wait_for_independent_tasks(batches)
            result = executor.collect_independent_tasks(batches)
        else:
            if wait:
                for handle in jobs.values():
                    while not executor.status(handle).terminal:
                        time.sleep(0.1)
            result = BatchExecutionResult(reports={key: executor.fetch(handle) for key, handle in jobs.items()}, batches=[])
        result = _finish_cases(state, contexts, result, state_path,
                               expected_runs={key: handle.run_id for key, handle in jobs.items()})
    except Exception as exc:
        try:
            receipt = inspect_receipt(receipt, executor)
        except Exception:
            receipt = copy.deepcopy(receipt)
        receipt['status'] = 'connection_interrupted'
        receipt['last_error'] = '{0}: {1}'.format(type(exc).__name__, exc)
        write_receipt(path, receipt)
        raise StudyExecutionInterrupted('Collect the persisted execution without resubmitting tasks.', receipt) from exc
    if receipt.get('status') != 'collected':
        # Record how each job ended while the scheduler still knows it.
        receipt['status_summary'] = inspect_receipt(receipt, executor).get('status_summary')
    receipt['status'] = 'collected'
    receipt['last_error'] = None
    receipt['collected_task_ids'] = sorted(result.reports)
    write_receipt(path, receipt)
    result.artifacts.append(_execution_receipt_artifact(path))
    return result


def _finish_cases(state, contexts, result, state_path, *, expected_runs=None):
    """Accept a complete result batch once, before changing any case checkpoint."""
    if isinstance(result, dict):
        result = BatchExecutionResult.from_dict(result)
    if not isinstance(result, BatchExecutionResult):
        raise ExecutorContractError('Batch executor must return a BatchExecutionResult')
    current = {
        c['execution_case'].case_id: current_run(state['cases'][c['execution_case'].case_id])['run_id']
        for c in contexts
    }
    expected = expected_runs if expected_runs is not None else current
    if any(expected.get(key) != run_id for key, run_id in current.items()):
        raise ExecutorContractError('Submitted handle does not match the current execution')
    if set(result.reports) != set(expected):
        raise ExecutorContractError('Batch executor omitted expected TaskReports or returned unexpected cases')
    for case_id, report in result.reports.items():
        if not isinstance(report, dict) or not report.get('execution_status'):
            raise ExecutorContractError('Executor returned an invalid TaskReport')
        if report.get('run_id') not in (None, expected[case_id]) or report.get('case_id') not in (None, case_id):
            raise ExecutorContractError('TaskReport identity does not match the submitted execution')
        # Normalize older adapters at this boundary; downstream code sees a run ID.
        report['run_id'] = report.get('run_id') or expected[case_id]
    for context in contexts:
        case = context['execution_case']
        previous = state['cases'][case.case_id]
        checkpoint = _checkpoint_case_report(
            case, result.reports[case.case_id],
            attempt_count=current_run(previous)['attempt_count'], execution_source='executed',
        )
        state['cases'][case.case_id] = finish_run(previous, checkpoint)
    _save_state(state_path, state)
    return result


def _settle_submission(receipt, path, state, state_path, *, submitted, unknown):
    """Separate the outcomes of one incomplete submission.

    Accepted jobs keep the receipt and can be collected. Tasks with an unknown
    outcome move to their own receipt and stay blocked. All others were never
    submitted, so their cases return to the state before this attempt.
    """

    submitted, unknown = set(submitted), set(unknown)
    unknown_path = path
    if unknown and submitted:
        unknown_path = path.parent / 'execution-receipts' / ('batch-' + uuid4().hex) / 'execution-receipt.json'
    if unknown:
        blocked = receipt_subset(receipt, unknown)
        blocked.update(status='submission_unknown', batches=[])
        blocked.pop('jobs', None)
        write_receipt(unknown_path, blocked)
    if submitted:
        accepted = receipt_subset(receipt, submitted)
        accepted.update(status='submitted')
        write_receipt(path, accepted)
    jobs = jobs_from_receipt(receipt)
    for case_id in receipt['task_ids']:
        checkpoint = state['cases'][case_id]
        if case_id in submitted:
            updated = update_submission(checkpoint, job=jobs[case_id])
        elif case_id in unknown:
            updated = update_submission(checkpoint, unknown_path=unknown_path)
        else:
            updated = discard_unsubmitted(checkpoint)
        if updated:
            state['cases'][case_id] = updated
        else:
            del state['cases'][case_id]
    _save_state(state_path, state)
    if not submitted and not unknown:
        path.unlink(missing_ok=True)
    return accepted if submitted else blocked if unknown else None


def _raise_incomplete_submission(message, receipt, *, submitted, unknown, unsubmitted):
    if receipt is None:
        raise ValueError('No job was submitted: {0}'.format(message))
    parts = ['{0} submitted'.format(len(submitted))] if submitted else []
    parts += ['{0} with an unknown outcome'.format(len(unknown))] if unknown else []
    parts += ['{0} not submitted'.format(len(unsubmitted))] if unsubmitted else []
    raise StudyExecutionInterrupted(
        'Submission stopped early ({0}): {1}. {2}'.format(
            ', '.join(parts), str(message).rstrip('.'),
            'Reconcile the unknown submission before starting another execution.' if unknown
            else 'Run the Study again to collect these jobs and submit the rest.',
        ), receipt)


def _execute_contexts(plan, executor, contexts, study_work_dir, state, *, locale,
                      resource_profile, independent):
    from .provider_preflight import runs_locally, unavailable_provider_issues
    from .task_input import resolve_study_task

    state_path = study_work_dir / 'study-state.json'
    system_type = normalize_system_type(plan.system_type)
    tasks = []
    for context in contexts:
        case = context['execution_case']
        attempt = context['previous_attempts'] + 1
        run_id = _case_run_id(case.case_id)
        if (attempt > 1 or used_run_id(context['checkpoint'], run_id)
                or (study_work_dir / 'cases' / run_id).exists() or any(run_id == task.run_id for task in tasks)):
            run_id += '-attempt-{0}-{1}'.format(attempt, uuid4().hex[:8])
        resolved = resolve_study_task(case, system_type, reuse_compiled=True)
        if resolved.errors or resolved.deferred or resolved.task_spec is None:
            message = '; '.join(error['message'] for error in resolved.errors)
            raise ValueError('{0}: {1}'.format(case.case_id, message or 'Unresolved task dependency'))
        tasks.append(BatchTask(task_id=case.case_id, request=_request_text(resolved.task_spec),
                               channel='study', locale=locale,
                               work_dir=str(study_work_dir / 'cases'), run_id=run_id))
    if runs_locally(executor):
        issues = unavailable_provider_issues(context['execution_case'] for context in contexts)
        if issues:
            raise ValueError('; '.join(issue.message for issue in issues))
    recoverable_batch = _supports_recoverable_batch(executor)
    recoverable = recoverable_batch or _supports_process_submission(executor)
    path = None
    if recoverable:
        path = (receipt_path(study_work_dir) if independent else
                study_work_dir / 'execution-receipts' / tasks[0].run_id / 'execution-receipt.json')
        if path.exists():
            path = study_work_dir / 'execution-receipts' / ('batch-' + uuid4().hex) / 'execution-receipt.json'
        if not state_path.exists():
            _save_state(state_path, state)
    for context, task in zip(contexts, tasks):
        state['cases'][task.task_id] = prepare_run(context, task, path)
    kwargs = {'resource_profile': resource_profile} if resource_profile else {}
    if recoverable:
        receipt = new_receipt(
            study_id=plan.study_id, task_ids=[task.task_id for task in tasks],
            executor=executor, batches=[], resource_profile=resource_profile,
        )
        # Publish a recoverable intent before publishing its checkpoint link.
        # Only a prepared receipt proves we never crossed the transport boundary.
        receipt['status'] = 'prepared'
        receipt['run_ids'] = {task.task_id: task.run_id for task in tasks}
        write_receipt(path, receipt)
        _save_state(state_path, state)
        receipt['status'] = 'submission_unknown'
        write_receipt(path, receipt)
        try:
            if recoverable_batch:
                batches = list(executor.submit_independent_tasks(tasks, **kwargs))
                if not batches:
                    raise ExecutorContractError('Submission returned no batch handles')
                receipt['batches'] = [batch.to_dict() for batch in batches]
            else:
                receipt['jobs'] = {}
                for index, task in enumerate(tasks):
                    try:
                        handle = executor.submit_task(task.request, channel=task.channel, locale=task.locale,
                                                      work_dir=task.work_dir, run_id=task.run_id, **kwargs)
                    except (ValueError, TypeError, JobConflictError, SubmissionRejectedError) as exc:
                        # The local executor raises these only when no process was started.
                        raise SubmissionIncompleteError(
                            str(exc), unsubmitted=[item.task_id for item in tasks[index:]],
                        ) from exc
                    receipt['jobs'][task.task_id] = handle.to_dict()
                    write_receipt(path, receipt)
        except SubmissionIncompleteError as exc:
            receipt['last_error'] = str(exc)
            if exc.submitted:
                receipt['batches'] = [batch.to_dict() for batch in exc.submitted]
            outcome = {'submitted': list(jobs_from_receipt(receipt)), 'unknown': exc.unknown}
            settled = _settle_submission(receipt, path, state, state_path, **outcome)
            _raise_incomplete_submission(exc, settled, unsubmitted=exc.unsubmitted, **outcome)
        except Exception as exc:
            receipt['last_error'] = '{0}: {1}'.format(type(exc).__name__, exc)
            write_receipt(path, receipt)
            for task in tasks:
                state['cases'][task.task_id] = update_submission(state['cases'][task.task_id], unknown_path=path)
            _save_state(state_path, state)
            raise StudyExecutionInterrupted(
                'Submission outcome is unknown. Reconcile the existing job before starting another execution.',
                receipt,
            ) from exc
        receipt['status'] = 'submitted'
        write_receipt(path, receipt)
    jobs = jobs_from_receipt(receipt) if recoverable else {}
    for task in tasks:
        state['cases'][task.task_id] = update_submission(state['cases'][task.task_id], job=jobs.get(task.task_id))
    _save_state(state_path, state)
    if recoverable:
        result = _collect_receipt(executor, path, state, contexts, state_path, wait=True)
    else:
        if independent:
            result = executor.execute_independent_tasks(tasks, **kwargs)
        else:
            task = tasks[0]
            result = BatchExecutionResult(reports={task.task_id: executor.execute_task(
                task.request, channel=task.channel, locale=task.locale,
                work_dir=task.work_dir, run_id=task.run_id, **kwargs)}, batches=[])
        result = _finish_cases(state, contexts, result, state_path)
    return result


def _recover_prepared_receipt(receipt, path, state, study_work_dir):
    """Discard a pre-transport intent, restoring prior attempts as a unit."""
    path.resolve().relative_to(study_work_dir.resolve())
    if jobs_from_receipt(receipt) or not receipt.get('run_ids'):
        raise ValueError('Invalid prepared submission receipt')
    linked = {
        key: case['execution'] for key, case in state['cases'].items()
        if (case.get('execution') or {}).get('receipt_path') == str(path)
    }
    if not linked:
        # Interrupted after writing intent but before indexing any pending cases.
        path.unlink(missing_ok=True)
        return
    if (set(linked) != set(receipt['task_ids']) or any(
        not entry['pending'] or entry['run_id'] != receipt['run_ids'].get(key)
        for key, entry in linked.items()
    )):
        raise ValueError('Prepared receipt does not match its pending attempts')
    _settle_submission(receipt, path, state, study_work_dir / 'study-state.json',
                       submitted=[], unknown=[])


def _adopt_legacy_receipts(plan, executor, state, study_work_dir, stored_cases):
    changed = False
    for path in discover_receipts(study_work_dir):
        receipt = load_receipt(path)
        if receipt.get('study_id') != plan.study_id:
            continue
        if receipt.get('status') == 'prepared':
            _recover_prepared_receipt(receipt, path, state, study_work_dir)
            continue
        recovered = checkpointed_collection(path, receipt, state)
        if recovered and same_executor(receipt.get('executor'), executor):
            path.resolve().relative_to(study_work_dir.resolve())
            receipt = write_receipt(path, recovered)
        handles = jobs_from_receipt(receipt)
        for case in plan.cases:
            checkpoint = state['cases'].get(case.case_id) or {}
            if checkpoint.get('execution') or case.case_id not in handles:
                continue
            # A dependency block records a decision without launching a Run.
            # Its retired receipt must never be adopted as the current result.
            if current_run(checkpoint).get('status') == 'blocked':
                if receipt.get('status') != 'collected' or not retired_receipt(
                    checkpoint, path, handles[case.case_id].run_id,
                ):
                    raise ValueError('Execution receipt conflicts with a blocked task: ' + case.case_id)
                continue
            if state.get('execution_associations_version') == 1:
                raise ValueError('Execution association is missing for a persisted receipt')
            # A complete v1 checkpoint remains usable without inventing a retry.
            resolved, error = _resolve_case_initial_state(case, state)
            finished = isinstance(checkpoint.get('task_report'), dict)
            if not finished and (error or not _same_case(case, stored_cases.get(case.case_id) or {})
                                 or not same_executor(receipt.get('executor'), executor)):
                raise ValueError('Legacy pending receipt does not match the execution request')
            attempt = checkpoint.get('attempt_count', 1)
            checkpoint.update(case_id=case.case_id, attempt_count=attempt)
            for key in ('request', 'variables', 'operations') if finished else ():
                checkpoint.setdefault(key, copy.deepcopy(getattr(resolved, key)))
            checkpoint['execution'] = {'run_id': handles[case.case_id].run_id,
                                       'receipt_path': str(path), 'pending': not finished,
                                       'attempt_count': attempt}
            if not finished:
                checkpoint = restore_pending_request(checkpoint, resolved)
            state['cases'][case.case_id] = checkpoint
            changed = True
    if changed:
        _save_state(study_work_dir / 'study-state.json', state)
    state['execution_associations_version'] = 1


def _verify_collected_association(study_dir, study_id, case_id, checkpoint, executor):
    """Check the receipt owner, including completed runs imported from earlier stages."""
    execution = checkpoint['execution']
    receipt_file = Path(execution['receipt_path']).resolve()
    root = study_dir.resolve()
    if len(receipt_file.relative_to(root.parent).parts) < 2:
        raise ValueError('Execution receipt is outside the Study directory')
    # Nested adaptive stages and legacy siblings both own their own receipts.
    # Resolve the closest checkpoint without leaving the runs directory.
    owner = receipt_file.parent
    while owner != root.parent and not (owner / 'study-state.json').is_file():
        owner = owner.parent
    if owner == root.parent:
        raise ValueError('Execution receipt has no owning Study checkpoint')
    if owner != root:
        study_id = owner.name
        source_path = (owner / 'study-state.json').resolve()
        source_path.relative_to(owner)
        original = load_checkpoint(source_path, study_id, include_reports=False)
        parent = original.get('parent_study') or {}
        if parent and parent.get('study_id') != root.name:
            raise ValueError('Historical execution belongs to a different Study')
        source = original['cases'].get(case_id) or {}
        origin = source.get('execution') or {}
        if (origin.get('pending') or origin.get('run_id') != execution['run_id']
                or origin.get('receipt_path') != execution['receipt_path']
                or not same_json(source.get('request'), checkpoint.get('request'))):
            raise ValueError('Execution receipt does not match the historical run')
    receipt = load_receipt(receipt_file)
    if not receipt or receipt.get('study_id') != study_id:
        raise ValueError('Execution receipt missing or belongs to a different study')
    if receipt.get('status') != 'collected' and not same_executor(receipt.get('executor'), executor):
        raise ValueError('Collection target differs from the submitted execution')
    handle = jobs_from_receipt(receipt).get(case_id)
    _check_receipt_job(checkpoint, handle)


def _resume_pending_cases(plan, executor, state, study_work_dir, *, collect_only):
    results = BatchExecutionResult(reports={}, batches=[])
    pending = {}
    for case in plan.cases:
        checkpoint = state['cases'].get(case.case_id) or {}
        if not is_pending(checkpoint):
            continue
        execution = current_run(checkpoint)
        case_resolved, error = _resolve_case_initial_state(case, state)
        if error or not same_json(execution.get('request'), case_resolved.request):
            raise ValueError('A pending execution has different inputs; collect its original plan first')
        path = execution.get('receipt_path')
        if not path:
            raise ValueError('Interrupted local execution has no recoverable handle; reconcile its TaskReport before retrying')
        path = Path(path).resolve()
        path.relative_to(study_work_dir.resolve())
        pending.setdefault(path, []).append({'execution_case': case_resolved})
    for path, contexts in pending.items():
        result = _collect_receipt(executor, path, state, contexts,
                                  study_work_dir / 'study-state.json', wait=not collect_only)
        results.reports.update({c['execution_case'].case_id: result.reports[c['execution_case'].case_id] for c in contexts})
        results.batches.extend(result.batches)
        results.artifacts.extend(result.artifacts)
    return results


def _write_text(path: Path, content: str, *, kind: str, description: str = '') -> Dict[str, Any]:
    return default_artifact_repository().write_text(
        path,
        content,
        kind=kind,
        description=description,
    )


def _request_text(request: Dict[str, Any]) -> str:
    return json.dumps(request, ensure_ascii=False)


def _write_case_observable_artifacts(case, task_report: Dict[str, Any], observables: List[str], study_work_dir: Path) -> List[Dict[str, Any]]:
    structured = task_report.get('structured_results') or {}
    artifacts: List[Dict[str, Any]] = []
    for observable in observables:
        if observable == 'correlation_energy':
            continue
        payload = observable_artifact_payload(structured, observable)
        if payload is None:
            continue
        artifact_path = study_work_dir / 'observables' / case.case_id / '{0}.json'.format(observable)
        artifact = _write_json(
            artifact_path,
            {
                'case_id': case.case_id,
                'observable': observable,
                'payload': payload,
            },
            kind='observable-{0}'.format(observable),
            description='Structured {0} output for study case {1}'.format(
                observable,
                case.case_id,
            ),
        )
        artifacts.append(artifact)
    return artifacts


def _finalize_hamiltonian_dataset_study(
    plan: StudyPlan,
    case_reports: List[Dict[str, Any]],
    study_work_dir: Path,
) -> Dict[str, Any]:
    comparison = plan.comparison if isinstance(plan.comparison, dict) else {}
    if comparison.get('mode') != 'hamiltonian_dataset_assembly':
        return {}
    dataset_spec = comparison.get('dataset_spec')
    if not isinstance(dataset_spec, dict):
        raise ValueError(
            'Hamiltonian dataset studies require comparison.dataset_spec.'
        )
    manifest = finalize_hamiltonian_dataset(
        {
            'study_id': plan.study_id,
            'work_dir': str(study_work_dir),
            'cases': case_reports,
        },
        dataset_spec,
        study_work_dir / 'dataset',
    )
    return manifest.to_dict()


def _dataset_manifest_artifacts(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    artifact_paths = manifest.get('artifacts') if isinstance(manifest, dict) else None
    if not isinstance(artifact_paths, dict):
        return []
    specifications = (
        (
            'sample_index',
            'hamiltonian_sample_index',
            'application/x-ndjson; charset=utf-8',
            'Accepted QH9-compatible Hamiltonian sample index',
        ),
        (
            'rejection_index',
            'hamiltonian_rejection_index',
            'application/x-ndjson; charset=utf-8',
            'Rejected or missing Hamiltonian sample index',
        ),
        (
            'dataset_manifest',
            'hamiltonian_dataset_manifest',
            'application/json; charset=utf-8',
            'QH9-compatible dataset completion, split, and artifact manifest',
        ),
    )
    references = []
    for key, kind, mime_type, description in specifications:
        path = artifact_paths.get(key)
        if not path:
            continue
        reference = default_artifact_repository().register_existing(
            path,
            kind=kind,
            mime_type=mime_type,
            description=description,
        )
        if reference is not None:
            references.append(reference)
    return references


def run_study(
    plan_or_spec: Any,
    *,
    work_dir: str = None,
    locale: str = 'en',
    postprocess: bool = False,
    postprocess_specs: List[Dict[str, Any]] = None,
    resume: bool = True,
    rerun_case_ids: Optional[List[str]] = None,
    rerun_statuses: Optional[List[str]] = None,
    max_case_attempts: int = 2,
    task_executor: Optional[TaskExecutor] = None,
    batch_independent: bool = True,
    resource_profile: Optional[str] = None,
    study_report: Optional[Dict[str, Any]] = None,
    review_kind: Optional[str] = None,
    retry_guard: Optional[Dict[str, Any]] = None,
    grid_round_target: Optional[int] = None,
) -> StudyReport:
    plan = plan_or_spec if isinstance(plan_or_spec, StudyPlan) else build_study_plan(plan_or_spec)
    from computational_study_agent.grid.refinement import normalize_policy
    grid_policy = normalize_policy(plan.grid_refinement)
    runner = _run_grid_study if grid_policy and not (rerun_case_ids or rerun_statuses or review_kind) else _run_study
    extra = {}
    if grid_round_target is not None:
        if runner is not _run_grid_study:
            raise ValueError('grid_round_target requires a grid refinement Study')
        extra['grid_round_target'] = grid_round_target
    return runner(
        plan, work_dir=work_dir, locale=locale, postprocess=postprocess,
        postprocess_specs=postprocess_specs, resume=resume, rerun_case_ids=rerun_case_ids,
        rerun_statuses=rerun_statuses, max_case_attempts=max_case_attempts,
        task_executor=task_executor, batch_independent=batch_independent,
        resource_profile=resource_profile,
        study_report=study_report, review_kind=review_kind, retry_guard=retry_guard, **extra,
    )


@_serialized_execution
def _run_grid_study(plan, **kwargs):
    from computational_study_agent.grid.execution import run_grid_study
    return run_grid_study(plan, runner=_run_study, **kwargs)


@_serialized_execution
def reconcile_study_execution(plan: StudyPlan, *, submission_path: str, work_dir=None,
                              receipt_file=None, task_executor=None) -> Dict[str, Any]:
    """Associate an unknown submission with matching, persisted server evidence."""
    root = resolve_work_dir(work_dir).resolve()
    study_root = (root / plan.study_id).resolve()
    study_root.relative_to(root)
    path = Path(receipt_file).expanduser().resolve() if receipt_file else receipt_path(study_root)
    path.relative_to(study_root)
    receipt = load_receipt(path)
    if receipt is None or receipt.get('study_id') != plan.study_id:
        raise ValueError('Execution receipt does not belong to this study')
    # A retry submits a subset plan, while the saved plan holds every case.
    expected = set(receipt.get('task_ids') or receipt.get('task_fingerprints') or ())
    if (not expected or not expected <= {case.case_id for case in plan.cases}
            or not same_executor(receipt.get('executor'), task_executor)):
        raise ValueError('Execution receipt does not match the plan or executor')
    recover = getattr(task_executor, 'recover_submission', None)
    if not callable(recover):
        raise ValueError('Executor cannot read persisted submission evidence')
    evidence = recover(submission_path)
    state = _load_study_state(study_root / 'study-state.json', plan)
    known = evidence.get('tasks') or evidence.get('task_fingerprints') or {}
    if not isinstance(known, dict) or any(
        not matches_submission(current_run(state['cases'].get(key)), receipt, key, known.get(key))
        for key in expected
    ):
        raise ValueError('Server submission requests do not match the local execution intent')
    # One server submission can span several receipts after a partial failure.
    evidence['batches'] = [
        batch.to_dict() for batch in batches_from_receipt(evidence)
        if len(known) == len(expected)
        or any(job.job_id.split(':', 1)[-1] in expected for job in batch.jobs)
    ]
    batches = batches_from_receipt(evidence)
    jobs = [job for batch in batches for job in batch.jobs]
    task_ids = [job.job_id.split(':', 1)[-1] for job in jobs]
    incomplete = evidence.get('incomplete') or {}
    unknown, unsubmitted = (
        [key for key in incomplete.get(name) or [] if key in expected]
        for name in ('unknown', 'unsubmitted')
    )
    if sorted([*task_ids, *unknown, *unsubmitted]) != sorted(expected):
        raise ValueError('Server submission contains missing, duplicate, or unexpected cases')
    if receipt.get('batches'):
        if receipt['batches'] == evidence['batches']:
            return receipt  # Repeated confirmation is harmless, including after Collect.
        raise ValueError('Execution receipt already refers to a different submission')
    if receipt.get('status') != 'submission_unknown':
        raise ValueError('Only an unknown submission can be reconciled')
    handles = dict(zip(task_ids, jobs))
    for task_id in expected:
        checkpoint = state['cases'].get(task_id)
        execution = current_run(checkpoint)
        if (not is_pending(checkpoint)
                or (task_id in handles and execution.get('run_id') != handles[task_id].run_id)
                or execution.get('receipt_path') != str(path)):
            raise ValueError('Server job does not match the pending case attempt')
    receipt.update(batches=evidence['batches'], status='submitted', last_error=None,
                   reconciled_submission_path=submission_path)
    if incomplete:
        settled = _settle_submission(receipt, path, state, study_root / 'study-state.json',
                                     submitted=task_ids, unknown=unknown)
        return settled or {**receipt, 'status': 'not_submitted'}
    saved = write_receipt(path, receipt)
    for key, handle in zip(task_ids, jobs):
        state['cases'][key] = update_submission(state['cases'][key], job=handle)
    _save_state(study_root / 'study-state.json', state)
    return saved


def collect_study(plan_or_spec: Any, *, work_dir=None, locale='en', task_executor=None,
                  batch_independent=True, resource_profile=None) -> StudyReport:
    """Collect existing handles and rebuild a report without scheduling any task."""
    return _run_study(plan_or_spec, work_dir=work_dir, locale=locale,
                      task_executor=task_executor, collect_only=True)


@dataclass
class _StudyExecution:
    """State shared across the recovery, dispatch and reporting phases of one invocation."""

    plan: StudyPlan
    full_plan: StudyPlan
    executor: TaskExecutor
    directory: Path
    state: Dict[str, Any]
    previous_report: Dict[str, Any]
    attempts: Dict[str, Any]
    grid_overrides: Dict[str, Any]
    selected_ids: Set[str]
    selected_statuses: Set[str]
    collect_only: bool
    resume: bool
    had_pending: bool
    preserve_plan: bool
    max_case_attempts: int
    resource_profile: Optional[str]
    unused_resource_profile: Optional[str]
    batch_independent: bool

    @property
    def state_path(self):
        return self.directory / 'study-state.json'

    @property
    def explicit_rerun(self):
        return bool(self.selected_ids or self.selected_statuses)

    @property
    def effective_resume(self):
        # An interrupted run keeps its completed tasks even if the user had
        # disabled resume for the original submission.
        return self.resume or self.had_pending

    def resolve(self, case):
        from .grid.execution import execution_case

        if case.case_id in self.attempts:
            return case, self.attempts[case.case_id]
        base = execution_case(case, self.full_plan.grid_refinement, self.grid_overrides)
        checkpoint = self.state['cases'].get(case.case_id) or {}
        status = (checkpoint.get('task_report') or {}).get('execution_status')
        # Bind collection to the submitted donors, even if a parent has since changed.
        retain = self.collect_only or is_pending(checkpoint) or (
            self.effective_resume and case.case_id not in self.selected_ids
            and status not in self.selected_statuses
        )
        if retain:
            binding = run_binding(checkpoint)
            pinned = bound_case_request(base, checkpoint, binding)
            if pinned is not None:
                return pinned, binding
        if live_dependencies(base):
            return base, {'definition': copy.deepcopy(base.request), 'overrides': {}}
        return base, None

    def collect_pending(self):
        plan = replace(self.full_plan, cases=[self.resolve(case)[0] for case in self.full_plan.cases])
        return _resume_pending_cases(plan, self.executor, self.state, self.directory,
                                     collect_only=self.collect_only)

    def case_context(self, case, batch):
        resolved, attempt = self.resolve(case)
        context = _case_execution_context(
            resolved, self.state, resume=self.effective_resume,
            selected_case_ids=self.selected_ids, selected_statuses=self.selected_statuses,
            max_case_attempts=self.max_case_attempts,
        )
        if attempt:
            context['attempt'] = attempt
        if context['dependency_error']:
            context['unbound_case'] = resolved
        if not self.collect_only and case.case_id not in batch.reports:
            return context
        checkpoint = self.state['cases'].get(case.case_id) or {}
        report = checkpoint.get('task_report')
        if not isinstance(report, dict) or report.get('execution_status') == 'not_executed':
            context.update(should_execute=False, execution_source='not_executed')
            return context
        # Collect reports the prior decision. Only a new run may unblock a dependency.
        if (self.collect_only and current_run(checkpoint).get('status') == 'blocked' and attempt
                and same_json((run_binding(checkpoint) or {}).get('definition'), attempt['definition'])):
            context.update(should_execute=False, execution_source='blocked')
            return context
        if not context['same_inputs']:
            raise ValueError('Collect inputs differ from the executed plan')
        if self.collect_only and (checkpoint.get('execution') or {}).get('receipt_path'):
            _verify_collected_association(self.directory, self.plan.study_id, case.case_id, checkpoint, self.executor)
        context.update(should_execute=False, execution_source='resumed')
        return context

    def planned_submissions(self, batch, budget_plan, retry_preview) -> set[str]:
        """Return the dispatch scope after pricing it and its potential consumers."""
        from .retry import dependent_scope

        if self.collect_only:
            return set()
        selected = {case.case_id for case in self.plan.cases if self.case_context(case, batch)['should_execute']}
        if not selected:
            return set()
        cost = budget_plan.cost_estimate
        if retry_preview is not None:
            check_retry_budget(retry_preview, cost)
        else:
            ids = selected if self.explicit_rerun else dependent_scope(self.plan.cases, selected)
            edits = {}
            for case in self.plan.cases:
                if case.case_id in ids:
                    resolved, binding = self.resolve(case)
                    if binding and binding.get('overrides'):
                        edits[case.case_id] = resolved
            if edits:
                projected = [edits.get(case.case_id, case) for case in budget_plan.cases]
                cost = ensure_plan_cost_estimate(replace(budget_plan, cases=projected))
        if not cost['can_execute']:
            raise CostApprovalRequired(cost)
        return selected


def _restore_execution(plan, executor, work_dir, *, retry_guard, rerun_case_ids, rerun_statuses,
                       study_report, review_kind, collect_only, resume, max_case_attempts,
                       resource_profile, unused_resource_profile, batch_independent):
    from .grid.execution import grid_overrides

    root = resolve_work_dir(work_dir).resolve()
    study_work_dir = (root / plan.study_id).resolve()
    study_work_dir.relative_to(root)
    from pyscf_agent.artifacts.arrays import compact_request

    attempts = {}
    if retry_guard is not None:
        from .retry import validate_execution_guard
        attempts = validate_execution_guard(study_work_dir, plan, retry_guard, rerun_case_ids)
    state_path = study_work_dir / 'study-state.json'
    # Existing inline Studies retain their submitted contract.
    # New Studies use references from the first submission onward.
    file_backed = not state_path.exists() or read_json(state_path).get('orbital_storage') == 'artifacts'
    # Binding or compacting a request must never mutate the caller's plan.
    plan = replace(plan, cases=[copy.copy(case) for case in plan.cases])
    if file_backed:
        for case in plan.cases:
            case.request = compact_request(case.request, study_work_dir / 'arrays')
            local_array_inputs({'request': case.request}, study_work_dir)
    if collect_only and not state_path.is_file():
        raise ValueError('No existing study checkpoint to collect')
    previous_report, full_plan, initial_cases, stored_cases = _study_context(
        study_work_dir, plan, study_report, review_kind=review_kind, collect_only=collect_only,
        retry=retry_guard is not None,
    )
    if collect_only:
        plan = full_plan
    overrides = grid_overrides(full_plan, study_work_dir)
    study_state = _load_study_state(state_path, full_plan, initial_cases=initial_cases)
    if initial_cases is not None:
        study_state['cases'].update(initial_cases)
    _adopt_legacy_receipts(plan, executor, study_state, study_work_dir, stored_cases)
    selected_case_ids = _normalize_case_ids(rerun_case_ids)
    selected_statuses = _normalize_statuses(rerun_statuses)
    unknown = selected_case_ids - {case.case_id for case in plan.cases}
    if unknown:
        raise ValueError('Unknown rerun case ids: {0}'.format(', '.join(sorted(unknown))))
    if selected_case_ids or selected_statuses:
        full_plan.cases = [
            StudyCase.from_dict(stored_cases[case.case_id])
            if case.case_id in stored_cases and case.case_id not in selected_case_ids
            and (study_state['cases'].get(case.case_id, {}).get('task_report') or {}).get('execution_status') not in selected_statuses
            else case
            for case in full_plan.cases
        ]
    had_pending = any(is_pending(c) for c in study_state['cases'].values())
    if not collect_only and (selected_case_ids or selected_statuses or len(full_plan.cases) != len(plan.cases)):
        ensure_plan_cost_estimate(full_plan)
    return _StudyExecution(
        plan=plan, full_plan=full_plan, executor=executor, directory=study_work_dir, state=study_state,
        previous_report=previous_report, attempts=attempts, grid_overrides=overrides,
        selected_ids=selected_case_ids, selected_statuses=selected_statuses, collect_only=collect_only,
        resume=resume, had_pending=had_pending, max_case_attempts=max_case_attempts,
        # Importing historical child results also imports their active requests.
        preserve_plan=not initial_cases and (collect_only or retry_guard is not None),
        resource_profile=resource_profile, unused_resource_profile=unused_resource_profile,
        batch_independent=batch_independent,
    )


def _begin_execution(run, dispatch_ids, review_kind):
    from .retry import dependent_scope

    pending_execution = run.had_pending or bool(dispatch_ids)
    run.plan.lifecycle = copy.deepcopy(run.state.get('lifecycle') or run.plan.lifecycle)
    if pending_execution and not run.collect_only and run.plan.lifecycle.get('stage') == 'review_required':
        run.plan.lifecycle = transition_lifecycle(
            run.plan.lifecycle,
            'approval_granted',
            details={
                'source': 'explicit_rerun' if run.explicit_rerun else 'automatic_retry',
            },
        )
    if pending_execution and not run.collect_only:
        run.plan.lifecycle = begin_study_execution(
            run.plan.lifecycle,
            entity_id=run.plan.study_id,
            details={'source': 'study_executor'},
        )
    if dispatch_ids and (not run.had_pending or not run.state.get('submission')):
        # Keep the submitted settings available after an interrupted first run,
        # before there is a report whose execution metadata can be reused.
        run.state['submission'] = {
            'requested_resource_profile': run.resource_profile or 'auto',
            'batch_independent': bool(run.batch_independent),
        }
    if dispatch_ids:
        # An unsubmitted retry leaves the previous terminal result in place.
        # Its old attempt must not satisfy a partially dispatched batch.
        expected = {
            key: run.state['cases'][key]['attempt_count'] + 1
            for key in dispatch_ids if key in run.state['cases']
        }
        if expected:
            run.state['submission']['expected_attempts'] = expected
    if run.state.get('submission'):
        # Without an explicit selection, a rerun donor also reruns its consumers.
        scope = dispatch_ids if run.explicit_rerun else dependent_scope(run.plan.cases, dispatch_ids)
        mark_still_to_run(run.state, scope)
    run.state['lifecycle'] = copy.deepcopy(run.plan.lifecycle)
    if not run.collect_only and review_kind and not run.had_pending:
        run.state['review'] = {'kind': review_kind, 'case_ids': [case.case_id for case in run.plan.cases]}
    elif not run.collect_only and not run.had_pending:
        run.state.pop('review', None)
    if pending_execution and run.previous_report:
        _save_state(run.state_path, run.state)
        run.previous_report['status'] = 'completed_with_issues'
        run.previous_report['summary'] = AWAITING_RESULTS_SUMMARY
        StudyStore(run.directory).save_report(run.previous_report)
    artifacts: List[Dict[str, Any]] = []
    plan_path = StudyStore(run.directory).plan_path
    plan_payload = run.full_plan.to_dict()
    description = 'Expanded executable computational-study plan'
    if plan_path.is_file() and (run.preserve_plan or read_json(plan_path) == plan_payload):
        artifacts.append(default_artifact_repository().register_existing(
            plan_path, kind='study-plan', mime_type='application/json; charset=utf-8', description=description,
        ))
    else:
        artifacts.append(_write_json_atomic(plan_path, plan_payload, kind='study-plan', description=description))
    artifacts.append(_write_json(
        run.directory / 'cost-estimate.json',
        run.full_plan.cost_estimate,
        kind='cost-estimate',
        description='Dimension-based resource estimate and approval state',
    ))
    _write_json_atomic(
        run.state_path,
        run.state,
        kind='study-state',
        description='Atomic per-case checkpoint with study lifecycle state',
    )
    return artifacts


def _dispatch_independent(run, batch_result, locale):
    if run.collect_only or not run.batch_independent or not _supports_independent_batch(run.executor):
        return
    contexts = [run.case_context(case, batch_result) for case in run.plan.cases]
    ready = [c for c in contexts if c['should_execute'] and not c['dependency_error']
             and not case_dependencies(c['execution_case'].inputs)]
    if ready:
        executed = _execute_contexts(run.plan, run.executor, ready, run.directory, run.state,
                                     locale=locale, resource_profile=run.resource_profile,
                                     independent=True)
        batch_result.reports.update(executed.reports)
        batch_result.batches.extend(executed.batches)
        batch_result.artifacts.extend(executed.artifacts)


def _record_dependency_block(run, context):
    unbound = context['unbound_case']
    report = blocked_dependency_report(
        context['execution_case'], message=context['dependency_error'],
        work_dir=run.directory / 'cases', run_id=_case_run_id(unbound.case_id),
    )
    checkpoint = _checkpoint_case_report(
        unbound, report, attempt_count=context['previous_attempts'], execution_source='blocked',
    )
    run.state['cases'][unbound.case_id] = record_blocked(
        context['checkpoint'], checkpoint, context.get('attempt'),
    )
    _save_state(run.state_path, run.state)


def _dispatch_cases(run, batch_result, artifacts, locale):
    """Submit independent tasks together, then resolve each donor at its point of use."""
    resumed_case_ids = set(batch_result.reports)
    _dispatch_independent(run, batch_result, locale)
    execution_counts = {'executed': 0, 'resumed': 0, 'attempt_limit_reached': 0}
    artifacts.extend(copy.deepcopy(batch_result.artifacts))

    case_reports = []
    waiting = (run.state.get('submission') or {}).get('runs_before') or {}
    for case in run.plan.cases:
        context = run.case_context(case, batch_result)
        execution_case = context['execution_case']
        execution_source = context['execution_source']
        if context['should_execute']:
            if context['dependency_error']:
                _record_dependency_block(run, context)
                execution_source = 'blocked'
            else:
                executed = _execute_contexts(run.plan, run.executor, [context], run.directory, run.state,
                                             locale=locale, resource_profile=run.resource_profile,
                                             independent=False)
                artifacts.extend(executed.artifacts)
                execution_source = 'executed'
        elif case.case_id in batch_result.reports:
            execution_source = 'resumed' if case.case_id in resumed_case_ids else 'executed'
        elif waiting.pop(case.case_id, None) is not None:  # Its earlier result or block still applies.
            _save_state(run.state_path, run.state)
        if execution_source == 'not_executed':
            checkpoint = _checkpoint_case_report(
                execution_case, {'execution_status': 'not_executed', 'structured_results': {}},
                attempt_count=0, execution_source=execution_source,
            )
            run.state['cases'][case.case_id] = checkpoint
        else:
            checkpoint = run.state['cases'][case.case_id]
            checkpoint['execution_source'] = execution_source
        existing_receipt = (checkpoint.get('execution') or {}).get('receipt_path')
        if existing_receipt and not any(item.get('path') == existing_receipt for item in artifacts):
            artifacts.append(_execution_receipt_artifact(Path(existing_receipt)))
        task_report = checkpoint['task_report']

        execution_counts[execution_source] = execution_counts.get(execution_source, 0) + 1
        checkpoint.pop('task_reference', None)
        case_reports.append(report_case(checkpoint))
        artifacts.extend(_write_case_observable_artifacts(
            execution_case,
            task_report,
            run.plan.observables,
            run.directory,
        ))
    return case_reports, execution_counts


def _assemble_report(run, batch_result, pending_execution, artifacts, case_reports, execution_counts):
    # A subset execution updates tasks in one Study; the report always covers its full plan.
    case_reports, comparison_rows = _complete_task_view(
        run.full_plan, run.state, case_reports, run.previous_report, run.directory,
    )
    table_text = comparison_table_text(comparison_rows)
    artifacts.append(_write_text(
        run.directory / 'comparison-table.tsv',
        table_text,
        kind='comparison-table',
        description='Tab-separated merged comparison table',
    ))
    dataset_manifest = _finalize_hamiltonian_dataset_study(
        run.full_plan,
        case_reports,
        run.directory,
    )
    artifacts.extend(_dataset_manifest_artifacts(dataset_manifest))
    actual_resource_profiles = sorted({
        str(batch.get('profile_id') or '').strip()
        for batch in batch_result.batches
        if isinstance(batch, dict) and str(batch.get('profile_id') or '').strip()
    })
    tasks_pending = any(is_pending(case) for case in run.state['cases'].values())
    completed_lifecycle = (
        complete_study_execution(
            run.plan.lifecycle,
            entity_id=run.plan.study_id,
            details={'source': 'study_executor'},
        )
        if pending_execution and not tasks_pending
        else copy.deepcopy(run.plan.lifecycle)
    )
    report = StudyReport(
        study_id=run.plan.study_id,
        name=run.full_plan.name,
        objective=run.full_plan.objective,
        system_type=run.plan.system_type,
        status='succeeded' if all(case['task_report'].get('execution_status') == 'succeeded'
                                  for case in case_reports) else 'completed_with_issues',
        work_dir=str(run.directory),
        cases=case_reports,
        comparison_table=comparison_rows,
        artifacts=artifacts,
        summary=study_summary(run.full_plan, comparison_rows),
        execution={
            'executor': run.executor.describe(),
            'strategy': (
                'independent_batch'
                if batch_result.reports
                else 'sequential'
            ),
            'batching': {
                'requested': bool(run.batch_independent),
                'supported': _supports_independent_batch(run.executor),
                'case_count': len(batch_result.reports),
                'batches': copy.deepcopy(batch_result.batches),
            },
            'resume_enabled': bool(run.resume),
            'requested_resource_profile': run.resource_profile or 'auto',
            'resource_profiles': actual_resource_profiles,
            'max_case_attempts': run.max_case_attempts,
            'counts': execution_counts,
            'checkpoint': str(run.state_path),
        },
        gate_configuration=copy.deepcopy(run.plan.gate_configuration),
        gate_provenance=copy.deepcopy(run.plan.gate_provenance),
        lifecycle=completed_lifecycle,
        dataset_manifest=dataset_manifest,
    )
    if not pending_execution and run.previous_report.get('execution'):
        # No new batch was submitted or fetched. Keep its provenance when
        # refreshing comparison rows, artifacts and per-call run.resume counts.
        for key in ('executor', 'strategy', 'batching', 'requested_resource_profile', 'resource_profiles'):
            if key in run.previous_report['execution']:
                report.execution[key] = copy.deepcopy(run.previous_report['execution'][key])
    elif run.had_pending and run.state.get('submission'):
        submission = run.state['submission']
        report.execution['requested_resource_profile'] = submission['requested_resource_profile']
        report.execution['batching']['requested'] = submission['batch_independent']
        if not submission['batch_independent']:
            report.execution['strategy'] = 'sequential'
    if run.unused_resource_profile:
        report.execution['unused_resource_profile'] = run.unused_resource_profile
    return report, tasks_pending


def _apply_study_reviews(run, report, tasks_pending):
    gate_context = evaluate_study_gates(
        {
            'study_plan': run.plan.to_dict(),
            'study_report': report.to_dict(),
        },
        hooks=(
            'study.after_compile',
            'study.before_execute',
            'study.after_execute',
            'study.before_finalize',
        ),
    )
    report.gate_decisions = copy.deepcopy(gate_context.get('gate_decisions') or [])
    report.gate_execution_trace = copy.deepcopy(gate_context.get('gate_execution_trace') or [])
    if not tasks_pending:
        report.lifecycle = synchronize_study_report_lifecycle(
            report.lifecycle,
            entity_id=report.study_id,
            decisions=report.gate_decisions,
            details={'source': 'study_gates'},
        )
    report.workflow = build_report_workflow_from_gate_decisions(
        report.to_dict(),
        report.gate_decisions,
    )
    review = run.state.get('review') or {}
    review_plan = run.full_plan.to_dict()
    review_plan['cases'] = [case for case in review_plan['cases'] if case['case_id'] in review.get('case_ids', [])]
    report = StudyReport.from_dict(update_study_report(
        run.previous_report, report.to_dict(), review_plan=review_plan, review_kind=review.get('kind'),
    ))
    return report


def _annotate_results(run, report):
    if run.full_plan.lattice_size_convergence:
        from .lattice_size_convergence import summarize

        findings = summarize(run.full_plan.lattice_size_convergence, report.cases, work_dir=run.directory)
        report.lattice_size_convergence = findings
        artifact = _write_json_atomic(
            run.directory / 'lattice-size-convergence.json',
            findings,
            kind='lattice-size-convergence',
            description='Periodic mean-field size comparisons, selection and numerical provenance',
        )
        report.artifacts = [item for item in report.artifacts if item.get('path') != artifact.get('path')] + [artifact]
        selected = findings['selected_size']
        if selected:
            report.summary += ' Selected KUHF size: {0} × {1} primitive cells.'.format(*selected)
    from .dmet_branches import analyze_branches, is_dmet
    if any(is_dmet(case) for case in report.cases):
        analysis = analyze_branches(report.cases, run.full_plan.comparison.get('dmet_branch_policy')
                                    or (run.previous_report.get('dmet_phase_analysis') or {}).get('policy'))
        report = StudyReport.from_dict({**report.to_dict(), 'dmet_phase_analysis': analysis})
        report.artifacts.append(_write_json(
            run.directory / 'dmet-phase-analysis.json', analysis,
            kind='dmet-phase-analysis', description='DMET candidates, lowest energies, coexistence and crossing brackets',
        ))
        from .dmet_phase_plots import write_phase_plots
        phase_artifacts = write_phase_plots(analysis, run.directory / 'dmet-phases')
        phase_paths = {a['path'] for a in phase_artifacts}
        report.artifacts = [a for a in report.artifacts if a.get('path') not in phase_paths] + phase_artifacts
    return report


def _postprocess_report(report, postprocess_specs, study_work_dir):
    analysis_lifecycle = report.lifecycle
    if analysis_lifecycle.get('stage') == 'completed':
        analysis_lifecycle = transition_lifecycle(
            analysis_lifecycle,
            'analysis_started',
            details={'source': 'study_postprocessing'},
        )
    postprocess_result = run_postprocessing(
        report,
        specs=postprocess_specs,
        output_dir=str(study_work_dir / 'postprocessing'),
    )
    report.artifacts.extend(postprocess_result.get('artifacts') or [])
    report.summary = '{0}; postprocessing={1}'.format(
        report.summary,
        postprocess_result.get('status'),
    )
    if analysis_lifecycle.get('stage') == 'analyzing':
        analysis_lifecycle = transition_lifecycle(
            analysis_lifecycle,
            'analysis_completed',
            details={'source': 'study_postprocessing'},
        )
    report.lifecycle = analysis_lifecycle


def _publish_report(run, report):
    artifacts = report.artifacts
    run.state['lifecycle'] = copy.deepcopy(report.lifecycle)
    artifacts.append(_write_json_atomic(
        run.state_path,
        run.state,
        kind='study-state',
        description='Atomic per-case checkpoint with study lifecycle state',
    ))
    from computational_study_agent.grid.execution import attach_grid_report
    attach_grid_report(report, run.full_plan)
    for document in gate_artifact_documents(report.to_dict()):
        artifacts.append(_write_json(
            run.directory / document['filename'],
            document['payload'],
            kind=document['kind'],
            description=document['description'],
        ))
    artifacts.append(StudyStore(run.directory).save_report(
        report.to_dict(),
        description='Merged computational-study report',
    ))
    return report


@_serialized_execution
def _run_study(
    plan_or_spec: Any,
    *,
    work_dir: str = None,
    locale: str = 'en',
    postprocess: bool = False,
    postprocess_specs: List[Dict[str, Any]] = None,
    resume: bool = True,
    rerun_case_ids: Optional[List[str]] = None,
    rerun_statuses: Optional[List[str]] = None,
    max_case_attempts: int = 2,
    task_executor: Optional[TaskExecutor] = None,
    batch_independent: bool = True,
    resource_profile: Optional[str] = None,
    collect_only: bool = False,
    study_report: Optional[Dict[str, Any]] = None,
    review_kind: Optional[str] = None,
    retry_guard: Optional[Dict[str, Any]] = None,
) -> StudyReport:
    if max_case_attempts < 1:
        raise ValueError('max_case_attempts must be at least 1')
    plan = plan_or_spec if isinstance(plan_or_spec, StudyPlan) else build_study_plan(plan_or_spec)
    if not collect_only:
        from .validation import assert_valid_study_plan

        assert_valid_study_plan(plan)

    executor = task_executor or get_local_executor()
    preview = plan.cost_estimate
    unused_profile = None
    if not collect_only:
        policy, resource_profile = bind_execution_resources(plan.resource_policy, executor, resource_profile)
        if policy != plan.resource_policy:
            plan = replace(plan, resource_policy=policy)
        ensure_plan_cost_estimate(plan)
        selected = policy.get('resource_profile')
        if resource_profile is None and selected and selected.lower() != 'auto':
            unused_profile = selected
    run = _restore_execution(
        plan, executor, work_dir, retry_guard=retry_guard, rerun_case_ids=rerun_case_ids,
        rerun_statuses=rerun_statuses, study_report=study_report, review_kind=review_kind,
        collect_only=collect_only, resume=resume, max_case_attempts=max_case_attempts,
        resource_profile=resource_profile, unused_resource_profile=unused_profile,
        batch_independent=batch_independent,
    )
    batch = run.collect_pending()
    dispatch_ids = run.planned_submissions(batch, plan, preview if retry_guard is not None else None)
    artifacts = _begin_execution(run, dispatch_ids, review_kind)
    cases, counts = _dispatch_cases(run, batch, artifacts, locale)
    report, tasks_pending = _assemble_report(run, batch, run.had_pending or bool(dispatch_ids), artifacts, cases, counts)
    report = _apply_study_reviews(run, report, tasks_pending)
    report = _annotate_results(run, report)
    if postprocess:
        _postprocess_report(report, postprocess_specs, run.directory)
    return _publish_report(run, report)
