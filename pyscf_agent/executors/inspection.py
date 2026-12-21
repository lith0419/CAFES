"""Bounded, read-only projections of executor-owned task evidence."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from ..identifiers import validate_run_id
from ..providers.block2.progress import parse_sweep_progress
from .contracts import BatchHandle, JobStatus


LOG_TAIL_BYTES = 64 * 1024
MAX_LOGS = 8
MAX_REPORT_BYTES = 16 * 1024 * 1024
MAX_HISTORY_RECORD_BYTES = 1024 * 1024


def validate_history_query(run_id, limit, offset):
    if run_id is not None:
        validate_run_id(run_id)
    if type(limit) is not int or type(offset) is not int or not 1 <= limit <= 100 or offset < 0:
        raise ValueError('limit must be 1-100 and offset must be nonnegative')


def _history_records(root, filename, name=None):
    """Only look one level down. Study workers and artifact trees are out of scope."""
    if root.is_symlink() or not root.is_dir():
        return
    for directory in ((root / name,) if name else root.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            continue
        path = directory / filename
        if path.is_file() and not path.is_symlink():
            yield directory.name, path


def _history_record(path):
    with path.open('rb') as stream:
        raw = stream.read(MAX_HISTORY_RECORD_BYTES + 1)
    if len(raw) > MAX_HISTORY_RECORD_BYTES:
        raise ValueError('Saved job record exceeds the history read limit')
    return json.loads(raw)


def _check_history_handle(handle, root):
    validate_run_id(handle.run_id)
    work_dir = Path(handle.work_dir)
    if not work_dir.is_absolute() or work_dir.resolve() != root or (root / handle.run_id).is_symlink():
        raise ValueError('Saved handle does not belong to the configured directory')


def list_saved_tasks(roots, *, executor_id, run_id=None, limit=20, offset=0):
    """List persisted standalone identities without polling or reconciling workers."""
    from .local import JOB_STATE_FILENAME
    from .slurm import SLURM_BATCH_HANDLE_FILENAME

    validate_history_query(run_id, limit, offset)
    records = {}
    skipped = 0
    for work_dir in roots:
        root = Path(work_dir).expanduser().resolve()
        states = {}
        for name, path in _history_records(root, JOB_STATE_FILENAME, run_id):
            try:
                status = JobStatus.from_dict(_history_record(path))
                handle = status.handle
                if handle.executor_id != executor_id:
                    continue
                _check_history_handle(handle, root)
                if handle.run_id != name:
                    raise ValueError('Run directory does not match saved handle')
                states[name] = handle
                records[handle] = status
            except (OSError, ValueError, TypeError, RuntimeError):
                skipped += 1
        if executor_id != 'slurm':
            continue
        # Slurm persists the submission before the worker writes a JobStatus.
        # A receipt alone cannot establish the current scheduler state.
        for name, path in _history_records(root / 'slurm-batches', SLURM_BATCH_HANDLE_FILENAME):
            try:
                batch = BatchHandle.from_dict(_history_record(path))
                if batch.executor_id != executor_id or len(batch.jobs) != 1:
                    continue
                handle = batch.jobs[0]
                if run_id is not None and handle.run_id != run_id:
                    continue
                _check_history_handle(handle, root)
                if (batch.batch_id != name or handle.executor_id != executor_id
                        or handle.backend_job_id != batch.backend_job_id + '_0'
                        or handle.job_id != batch.batch_id + ':' + handle.run_id
                        or handle.submitted_at != batch.submitted_at):
                    raise ValueError('Inconsistent Slurm submission receipt')
                if handle.run_id in states and states[handle.run_id] != handle:
                    raise ValueError('A different submission owns this saved Run')
                records.setdefault(handle, None)
            except (OSError, ValueError, TypeError, RuntimeError):
                skipped += 1

    # Persisted submission timestamps are UTC. Use stable tie-breakers across reconnects.
    handles = sorted(records, key=lambda h: (h.submitted_at, h.run_id, h.job_id, h.work_dir), reverse=True)
    end = offset + limit
    tasks = []
    for handle in handles[offset:end]:
        status = records[handle]
        tasks.append({
            'run_id': handle.run_id, 'handle': handle.to_dict(), 'submitted_at': handle.submitted_at,
            'source': 'job_state' if status else 'submission',
            'state': status.state.value if status else None, 'terminal': status.terminal if status else None,
            'updated_at': status.updated_at if status else None,
            'task_status': status.task_status if status else None,
            'report_available': status.report_available if status else None,
        })
    return {'tasks': tasks, 'total': len(handles), 'next_offset': end if end < len(handles) else None,
            'skipped': skipped}


def status_view(status):
    now = datetime.now(timezone.utc)
    elapsed = None
    if status.started_at:
        try:
            end = datetime.fromisoformat(status.completed_at) if status.completed_at else now
            elapsed = max(0.0, (end - datetime.fromisoformat(status.started_at)).total_seconds())
        except (TypeError, ValueError):
            pass  # Older executor timestamps may not contain a timezone.
    return {'handle': status.handle.to_dict(), 'status': status.to_dict(),
            'checked_at': now.isoformat(), 'elapsed_seconds': elapsed,
            'summary': None, 'solver_progress': None, 'logs': [], 'notices': []}


def _inside(path, directory):
    return path.resolve().is_relative_to(directory)


def _record(value):
    return value if isinstance(value, dict) else {}


def inspect_saved_task(executor, handle):
    """Use the executor's authoritative status, without fetch/collect or recovery."""
    status = executor.status(handle)  # Also verifies persisted handle identity.
    view = status_view(status)
    directory = executor._job_dir(status.handle).resolve()
    report_path = executor._report_path(status.handle)
    if status.report_available:
        try:
            if not _inside(report_path, directory):
                raise ValueError('Report path is outside this Run')
            if report_path.stat().st_size > MAX_REPORT_BYTES:
                raise ValueError('Report exceeds the monitor read limit; use collect_task for the full report')
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report.get('run_id') != status.handle.run_id:
                raise ValueError('Report run_id does not match this Run')
            compact = _record(report.get('compact_results'))
            corrections = _record(compact.get('post_cas_results'))
            view['summary'] = {
                'execution_status': report.get('execution_status'),
                # A post-CAS correction can change both the method and the energy.
                'method': compact.get('method'), 'final_method': compact.get('final_method'),
                'energy': compact.get('energy'), 'energy_unit': compact.get('energy_unit'),
                'final_energy': compact.get('final_energy'),
                'converged': compact.get('converged'),
                'solver_converged': compact.get('solver_converged'),
                'spin_state_status': _record(compact.get('spin_state')).get('status'),
                'runtime_integrity_status': _record(compact.get('runtime_integrity')).get('status'),
                'post_cas_status': {name: record['status'] for name, record in corrections.items()
                                    if _record(record).get('status')},
                'analysis_summary': str(report.get('analysis_summary') or '')[:4000],
                'errors': [{'message': str(error.get('message') or '')[:2000],
                            'code': error.get('code')} for error in (report.get('errors') or [])[:8]],
            }
        except (OSError, ValueError) as exc:
            view['notices'].append('Saved report unavailable: ' + str(exc))

    # Provider/worker text logs only. Never traverse MPS/checkpoint trees or read
    # arbitrary artifact paths from a request. Existing runs need no migration.
    candidates = set()
    for pattern in ('*.log', '*.out', '*.err', '*/*.log', '*/*/*.log'):
        for path in directory.glob(pattern):
            if _inside(path, directory) and path.is_file():
                candidates.add(path)
    readable = []
    for path in candidates:
        try:
            stat = path.stat()
            if stat.st_size:
                readable.append((stat.st_mtime, path, stat.st_size))
        except FileNotFoundError:
            continue  # A worker may rotate/remove its own output during a read.
    for modified, path, size in sorted(readable, key=lambda item: (item[0], str(item[1])), reverse=True)[:MAX_LOGS]:
        try:
            with path.open('rb') as stream:
                stream.seek(max(0, size - LOG_TAIL_BYTES))
                raw = stream.read(LOG_TAIL_BYTES)
            if size > LOG_TAIL_BYTES:
                raw = raw.partition(b'\n')[2]  # Drop a partial first line.
            text = raw.decode('utf-8', errors='replace')
            # A line being written is not evidence of a completed metric.
            complete = text[:text.rfind('\n') + 1]
            source = str(path.relative_to(directory))
            updated = datetime.fromtimestamp(modified, timezone.utc).isoformat()
            progress = parse_sweep_progress(complete)
            if progress and view['solver_progress'] is None:
                view['solver_progress'] = {**progress, 'source': source, 'logged_at': updated}
            view['logs'].append({'path': source, 'updated_at': updated,
                                 'tail': '\n'.join(complete.splitlines()[-30:])[-6000:],
                                 'truncated': size > LOG_TAIL_BYTES or len(complete) > 6000})
        except OSError as exc:
            view['notices'].append('Log unavailable: ' + str(exc))
    return view
