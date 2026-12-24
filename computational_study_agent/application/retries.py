"""Preview and launch explicit retry actions against one saved Study."""

from __future__ import annotations

import copy
import uuid

from pyscf_agent.artifacts import default_artifact_repository
from pyscf_agent.serialization import json_fingerprint
from ..case_runs import is_pending
from ..costing import approve_plan_cost, check_retry_budget, ensure_plan_cost_estimate, require_plan_cost_approval
from ..retry import (
    RetryAction,
    compile_saved_retry,
    preview_contexts,
    retry_revision,
    validate_execution_guard,
)
from ..schema import StudyPlan
from ..study_state import read_json, load_checkpoint
from ..study_store import StudyStore
from .background import invocation_lock, launch_study


def _write(directory, record):
    default_artifact_repository().write_json(
        directory / 'retry-actions' / (record['action_id'] + '.json'),
        record,
        kind='retry-action',
        atomic=True,
    )


def _action_path(directory, action_id):
    if (
        not isinstance(action_id, str)
        or len(action_id) != 32
        or any(c not in '0123456789abcdef' for c in action_id)
    ):
        raise ValueError('Invalid retry action_id')
    return directory / 'retry-actions' / (action_id + '.json')


def _read(directory, action_id):
    return read_json(_action_path(directory, action_id))


def refresh_pending_retry(directory, pending):
    """Show a saved retry with the current state of its action record."""
    if (pending or {}).get('kind') == 'retry_cases':
        record = _read(directory, pending['action_id'])
        pending.update(retry_action=record, status=record['status'], can_run=record['status'] == 'prepared')


def _legacy_revision(directory):
    """Preserve the older client precondition only when that client requests it."""
    path = directory / 'study-state.json'
    return json_fingerprint({
        'plan': read_json(directory / 'study-plan.json'),
        'state': load_checkpoint(path, directory.name) if path.exists() else None,
    })


def retry_context(self, study_id, *, work_dir=None):
    directory = self._study_directory(study_id, work_dir)
    with invocation_lock(directory):
        return {'study_id': study_id, 'base_study_fingerprint': _legacy_revision(directory)}


def prepare_retry(self, payload, *, work_dir=None):
    action = RetryAction.from_dict(payload)
    directory = self._study_directory(action.study_id, work_dir)
    with invocation_lock(directory):
        if action.base_study_fingerprint is not None and action.base_study_fingerprint != _legacy_revision(directory):
            raise ValueError('Study changed since retry context. Refresh the Study.')
        return _prepare_retry(self, action, directory)


def _prepare_retry(self, action, directory, *, persist=True):
    plan = StudyPlan.from_dict(read_json(directory / 'study-plan.json'))
    if plan.study_id != action.study_id:
        raise ValueError('Retry belongs to a different Study')
    state = load_checkpoint(directory / 'study-state.json', action.study_id)
    if any(is_pending(c) for c in state['cases'].values()):
        raise ValueError('Collect pending runs before preparing a retry')
    if any(
        not isinstance(state['cases'].get(i, {}).get('task_report'), dict)
        for i in action.case_ids
    ):
        raise ValueError('Retry requires saved results for each selected case')
    subset, changes, dependents, _ = compile_saved_retry(plan, action, state, directory)
    subset = self._bind_plan_resources(
        subset, subset.resource_policy.get('resource_profile')
    )
    subset, issues = self.validate_plan(subset)
    self._raise_for_issues('retry_action', issues)
    cost = ensure_plan_cost_estimate(subset)
    contexts = preview_contexts(subset, state)
    # A deferred child can become runnable only after its selected parent succeeds.
    from ..retry import live_dependencies

    scope = {c.case_id for c in subset.cases}
    for case, context in zip(subset.cases, contexts):
        context['awaits_selected_parent'] = bool(live_dependencies(case) & scope)
    record = {
        'action_id': uuid.uuid4().hex,
        'kind': 'retry_cases',
        'status': 'prepared',
        'action': action.to_dict(),
        'execution_case_ids': [c.case_id for c in subset.cases],
        'result_revision': retry_revision(state, sorted(scope)),
        'total_case_count': len(plan.cases),
        'dependent_case_ids': dependents,
        'changes': changes,
        'contexts': contexts,
        'cost_estimate': cost,
        'plan': subset.to_dict(),
    }
    if not persist:
        return record
    _write(directory, record)
    report = self.load_report(action.study_id, work_dir=str(directory.parent))
    report['pending_review'] = {
        'kind': 'retry_cases',
        'action_id': record['action_id'],
        'case_ids': record['execution_case_ids'],
        'can_run': True,
        'retry_action': record,
    }
    self._save_report(report, work_dir=str(directory.parent))
    return record


def start_retry(
    self, study_id, action_id, *, work_dir=None, approve_cost=False, locale='en'
):
    directory = self._study_directory(study_id, work_dir)
    with invocation_lock(directory) as lock:
        return _start_retry(
            self, directory, action_id, lock, approve_cost=approve_cost, locale=locale
        )


def _start_retry(self, directory, action_id, lock, *, approve_cost=False, locale='en'):
    record = _read(directory, action_id)
    if record['status'] != 'prepared':
        return {
            'study_id': directory.name,
            'action_id': action_id,
            'started': False,
            'status': record['status'],
            'message': 'This retry action has already been submitted.',
        }
    plan = StudyPlan.from_dict(record['plan'])
    validate_execution_guard(directory, plan, record, record['execution_case_ids'])
    self._bind_plan_resources(plan, plan.resource_policy.get('resource_profile'))
    check_retry_budget(record['cost_estimate'], plan.cost_estimate)
    if approve_cost is True:
        approve_plan_cost(plan, require_preview_match=True, stage='retry')
    else:
        require_plan_cost_approval(plan)
    request = retry_invocation_request(record, plan, locale)
    record.update(status='submitted', plan=request['plan'], cost_estimate=plan.cost_estimate)
    _write(directory, record)
    launcher = self._study_launcher or launch_study
    config = self._execution_config
    if config is None:
        description = self._task_executor.describe() if self._task_executor else {}
        if description.get('executor_id') not in (None, 'local', 'local-process'):
            record['status'] = 'prepared'
            _write(directory, record)
            raise ValueError(
                'Background retry requires configured executor connection options'
            )
        config = {
            'execution_target': 'local',
            'local_wall_time_seconds': description.get('wall_time_seconds'),
        }
    try:
        return dict(
            launcher(directory, request, config, lock=lock), action_id=action_id
        )
    except Exception as exc:
        # An uncertain launch must not silently become a second submission.
        record.update(status='launch_failed', error=str(exc))
        _write(directory, record)
        raise


def retry_invocation_request(record, plan, locale):
    """Use the same approved scope and resource profile for every retry worker."""
    payload = plan.to_dict() if isinstance(plan, StudyPlan) else copy.deepcopy(plan)
    return {
        'mode': 'retry',
        'action_id': record['action_id'],
        'plan': payload,
        'retry_guard': {
            k: copy.deepcopy(record[k])
            for k in ('action', 'execution_case_ids', 'result_revision')
        },
        'kwargs': {
            'locale': locale,
            'rerun_case_ids': list(record['execution_case_ids']),
            'resource_profile': payload['resource_policy'].get('resource_profile'),
        },
    }


def finish_retry(directory, action_id, error=None):
    record = _read(directory, action_id)
    record.update(status='failed' if error else 'completed', error=error)
    _write(directory, record)
    _clear_pending_retry(directory, action_id)


def cancel_retry(directory, action_id, *, continuation_case_id=None):
    """Close the interrupted invocation's retry under the Study lock."""
    path = _action_path(directory, action_id)
    if continuation_case_id is not None and not path.exists():
        # The continuation persisted its step just before writing the child.
        return 'cancelled'
    record = read_json(path)
    action = record['action']
    if record['action_id'] != action_id or action['study_id'] != directory.name:
        raise ValueError('Retry action belongs to a different Study or invocation')
    if continuation_case_id is not None and action['case_ids'] != [continuation_case_id]:
        raise ValueError('Retry action belongs to a different continuation step')
    if record['status'] in ('running', 'submitted'):
        record.update(status='cancelled', error=None)
        _write(directory, record)
    # Termination can occur between writing a terminal action and clearing its review.
    if record['status'] in ('cancelled', 'completed', 'failed'):
        _clear_pending_retry(directory, action_id)
    return record['status']


def _clear_pending_retry(directory, action_id):
    store = StudyStore(directory)
    report = store.load_report(directory.name, allow_legacy_review=True)
    if (report.get('pending_review') or {}).get('action_id') == action_id:
        report.pop('pending_review')
        store.save_report(report)


def run_retry_invocation(service, directory, request):
    # The ledger claim survives coordinator crashes. Even a duplicate worker
    # cannot replay an action that already entered execution.
    with invocation_lock(directory / 'retry-actions'):
        record = _read(directory, request['action_id'])
        if record['status'] != 'submitted':
            return
        if record['action'] != request['retry_guard']['action']:
            raise ValueError('Retry invocation differs from its saved action')
        record['status'] = 'running'
        _write(directory, record)
        error = None
        try:
            service.run_study(
                request['plan'],
                work_dir=str(directory.parent),
                retry_guard=request['retry_guard'],
                **request['kwargs'],
            )
        except Exception as exc:
            error = {'code': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            finish_retry(directory, request['action_id'], error)
