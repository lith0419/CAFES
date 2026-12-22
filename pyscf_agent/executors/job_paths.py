from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from ..identifiers import validate_run_id
from .base import JobConflictError, JobNotFoundError
from .contracts import RUN_CLAIM_FILENAME, JobHandle, JobState, JobStatus

# Any of these files shows that a run directory already holds a job.
# Older versions left only the execution trace after a direct calculation.
JOB_FILENAMES = (RUN_CLAIM_FILENAME, 'job-state.json', 'job-task-report.json', 'task-report.json',
                 'workflow-execution-trace.json')


def collectable_status(status: JobStatus) -> bool:
    return bool(
        status.terminal
        and (
            status.state != JobState.COMPLETED
            or status.report_available
        )
    )



def job_directory(handle: JobHandle) -> Path:
    root = Path(handle.work_dir).expanduser().resolve()
    directory = (root / handle.run_id).resolve()
    try:
        directory.relative_to(root)
    except ValueError as exc:
        raise JobNotFoundError('JobHandle run_id escapes its work directory') from exc
    return directory


def holds_job(directory: Path) -> bool:
    return any((directory / name).exists() for name in JOB_FILENAMES)


def claim_runs(directories: Iterable[Path], owner: str) -> None:
    """Reserve run directories for one submission, all of them or none.

    Every executor claims a run here before it writes there, so two submissions
    never share a report, whichever executors they use.
    """
    claimed: List[Path] = []
    try:
        for directory in directories:
            validate_run_id(directory.name)
            if holds_job(directory):
                raise JobConflictError('Job already exists: {0}'.format(directory.name))
            directory.mkdir(parents=True, exist_ok=True)
            try:
                with (directory / RUN_CLAIM_FILENAME).open('x', encoding='utf-8') as stream:
                    claimed.append(directory)
                    json.dump({'owner': owner}, stream)
            except FileExistsError as exc:
                raise JobConflictError('Job already exists: {0}'.format(directory.name)) from exc
    except BaseException:
        release_runs(claimed)
        raise


def release_runs(directories: Iterable[Path]) -> None:
    """Give up runs that certainly never started."""
    for directory in directories:
        (directory / RUN_CLAIM_FILENAME).unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass  # Other files belong to the user; only the claim is released.


def run_owner(directory: Path) -> Optional[str]:
    """The submission that claimed a run, or None for an unclaimed one."""
    try:
        return str(json.loads((directory / RUN_CLAIM_FILENAME).read_text(encoding='utf-8'))['owner'])
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise JobConflictError('The claim on run {0} is unreadable'.format(directory.name)) from exc
