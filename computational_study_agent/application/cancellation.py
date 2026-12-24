"""Stop a local Study coordinator before cancelling its persisted workers."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys

from pyscf_agent.executors import JobHandle
from ..execution_receipts import discover_receipts, jobs_from_receipt, load_receipt
from ..locking import study_is_locked, study_lock
from ..study_state import read_json
from ..study_store import StudyStore
from .background import INVOCATION_FILENAME, _now, _write


def _coordinator_pid(directory):
    # Match the exact module and Study directory. Never signal a saved PID alone.
    # ps joins the arguments with single spaces and does not quote them, so
    # compare text: a directory may contain spaces or quotes.
    # Outside a UTF-8 locale it also rewrites non-ASCII characters.
    locale = 'en_US.UTF-8' if sys.platform == 'darwin' else 'C.UTF-8'
    output = subprocess.check_output(
        ['ps', '-axo', 'pid=,command='], encoding='utf-8', errors='replace',
        env={**os.environ, 'LC_ALL': locale},
    )
    launch = ' -m computational_study_agent.application.background --study-directory ' + str(directory)
    matches = []
    for line in output.splitlines():
        pid, _, command = line.strip().partition(' ')
        _, found, rest = (command + ' ').partition(launch + ' ')
        if found and (not rest or rest.startswith('--lock-fd ')):
            matches.append(int(pid))
    if len(matches) != 1:
        raise ValueError('Could not identify this Study coordinator safely; refresh and try again.')
    return matches[0]


def _target(directory, study_id, expected_started_at):
    invocation = read_json(directory / INVOCATION_FILENAME)
    if invocation.get('study_id') != study_id or directory.name != study_id:
        raise ValueError('Saved invocation belongs to a different Study')
    if not isinstance(invocation.get('execution_config'), dict) or not isinstance(invocation.get('request'), dict):
        raise ValueError('Invalid saved Study invocation')
    if invocation['execution_config'].get('execution_target', 'local') != 'local':
        raise ValueError('Stop Calculation currently supports local Studies only.')
    if not invocation.get('started_at') or (
            expected_started_at is not None and invocation['started_at'] != expected_started_at):
        raise ValueError('Study invocation changed; refresh and try again.')
    return invocation


def _inactive_result(study_id, invocation):
    cancelled = bool(invocation.get('cancelled'))
    code = (invocation.get('error') or {}).get('code')
    unfinished = not invocation.get('finished_at') or code in (
        'StudyExecutionInterrupted', 'StudyCancellationIncomplete'
    )
    if invocation and not cancelled and unfinished:
        return None
    return {'study_id': study_id, 'status': 'cancelled' if cancelled else 'not_running',
            'cancelled': cancelled, 'jobs': [], 'errors': [],
            'message': 'Study already cancelled.' if cancelled else 'No Study calculation is running.'}


def _cancel_action(directory, request):
    """The coordinator cannot finish its action ledger after SIGTERM."""
    from .retries import cancel_retry

    if request.get('mode') == 'retry':
        cancel_retry(directory, request['action_id'])
    elif request.get('mode') == 'dmet_continuation':
        from . import dmet_continuation
        record = dmet_continuation._read(directory, request['action_id'])
        if record['study_id'] != directory.name or record['action_id'] != request['action_id']:
            raise ValueError('DMET continuation belongs to a different Study or invocation')
        if record['status'] in ('submitted', 'running'):
            for step in record['steps']:
                if step['status'] == 'running':
                    step['status'] = cancel_retry(directory, step['retry_action_id'],
                                                  continuation_case_id=step['case_id'])
            record['status'] = 'cancelled'
            dmet_continuation._write(directory, record)


def _worker_handles(directory, errors):
    """Keep stopping identifiable workers even if another receipt is incomplete."""
    handles = {}
    # A worker can start before the coordinator has persisted its receipt.
    for path in [*discover_receipts(directory), *directory.rglob('job-state.json')]:
        try:
            if path.is_symlink():
                raise ValueError('Refusing a linked execution record')
            if path.name == 'job-state.json':
                jobs = [JobHandle.from_dict(read_json(path)['handle'])]
            else:
                receipt = load_receipt(path)
                if not receipt or not isinstance(receipt.get('jobs', {}), dict):
                    raise ValueError('Missing or invalid execution receipt')
                # A collected receipt has no worker left, whichever executor ran it.
                jobs = [] if receipt.get('status') == 'collected' else jobs_from_receipt(receipt).values()
            for handle in jobs:
                handles[(handle.work_dir, handle.run_id)] = handle
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append({'record': str(path.relative_to(directory)), 'message': str(exc)})
    return handles.values()


def stop_study(self, study_id, *, work_dir=None, expected_started_at=None):
    directory = self._study_directory(study_id, work_dir)
    if self._task_executor is None or self._task_executor.describe().get('executor_id') != 'local-process':
        raise ValueError('Stop Calculation currently supports local Studies only.')
    if not (directory / INVOCATION_FILENAME).is_file() and expected_started_at is None:
        return _inactive_result(study_id, {})
    invocation = _target(directory, study_id, expected_started_at)
    if idle := _inactive_result(study_id, invocation):
        return idle
    started_at = invocation['started_at']
    if not invocation.get('finished_at') and study_is_locked(directory):
        pid = _coordinator_pid(directory)
        if pid == os.getpid():
            raise ValueError('Cannot stop the serving process.')
        # A replacement coordinator may have acquired the lock during PID lookup.
        if idle := _inactive_result(study_id, _target(directory, study_id, started_at)):
            return idle
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    # Holding the Study lock prevents another start while workers are cancelled.
    # The coordinator must release it before we enumerate workers, so no next
    # refinement batch or sequential case can be created after cancellation.
    with study_lock(directory, reentrant=False, create=False, wait_seconds=5):
        invocation = _target(directory, study_id, started_at)
        if idle := _inactive_result(study_id, invocation):
            return idle
        results, errors = [], []
        active_workers = False
        for handle in _worker_handles(directory, errors):
            try:
                if handle.executor_id != 'local-process':
                    raise ValueError('Refusing a nonlocal worker in a local Study')
                (Path(handle.work_dir).resolve() / handle.run_id).resolve().relative_to(directory)
                status = self._task_executor.status(handle)
                if not status.terminal:
                    active_workers = True
                    status = self._task_executor.cancel(handle)
                results.append(status.to_dict())
                if not status.terminal:
                    errors.append({'run_id': handle.run_id, 'message': 'Cancellation has not completed.'})
            except Exception as exc:
                errors.append({'run_id': handle.run_id, 'message': str(exc)})
        if not errors and not active_workers and (invocation.get('error') or {}).get('code') == 'StudyExecutionInterrupted':
            return _inactive_result(study_id, {})
        if not errors:
            try:
                _cancel_action(directory, invocation['request'])
            except (ValueError, OSError, KeyError, TypeError) as exc:
                errors.append({'action_id': invocation['request'].get('action_id'), 'message': str(exc)})
        invocation.update(finished_at=_now(), stop_requested_at=_now(),
                          cancelled=not errors, cancellation_errors=errors)
        invocation['error'] = ({'code': 'StudyCancellationIncomplete',
                                'message': 'Some workers or actions could not be confirmed stopped.'} if errors else None)
        _write(directory, invocation)
        # Reconcile terminal workers into the ordinary saved results without
        # advancing refinement or retrying any case.
        if not errors:
            try:
                store = StudyStore(directory)
                if (directory / 'study-state.json').is_file():
                    self.collect_study(study_id, work_dir=str(directory.parent))
                elif store.request_path.is_file() and store.has_initial_checkpoint():
                    # The initial scan has a child checkpoint before the parent
                    # has a report. Collect only stages that already started.
                    prepared = self.load_study_preparation(study_id, work_dir=str(directory.parent))
                    self.collect_adaptive_study(
                        prepared['study_spec'], study_id=study_id,
                        options=prepared['options'], work_dir=str(directory.parent),
                    )
            except Exception as exc:
                invocation['collection_warning'] = str(exc)
                _write(directory, invocation)
        return {'study_id': study_id, 'status': 'stop_incomplete' if errors else 'cancelled',
                'cancelled': not errors, 'jobs': results, 'errors': errors,
                'message': ('Some workers or actions could not be confirmed stopped. Retry Stop Calculation.'
                            if errors else 'Calculation stopped. Existing results and logs are preserved.')}
