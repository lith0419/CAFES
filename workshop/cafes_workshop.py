"""Small helpers shared by the CAFES workshop notebooks.

Everything scientific happens through the public CAFES services; this module
only waits for background Studies, strips units from report values and prints
compact tables, so that the notebooks stay short.
"""

from __future__ import annotations

import html
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


def runs_dir() -> Path:
    """Directory where this workshop writes Studies and single calculations."""
    path = Path(os.environ.get('PYSCF_AGENT_RUNS_DIR') or Path.cwd() / 'runs').expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def calculation_service():
    """Single-calculation service; each task runs in its own supervised process."""
    from pyscf_agent import CalculationApplicationService
    from pyscf_agent.executors import LocalProcessExecutor

    return CalculationApplicationService(task_executor=LocalProcessExecutor(wall_time_seconds=600))


def study_service():
    """Study service that runs every case as a local supervised process."""
    from computational_study_agent.application import StudyApplicationService
    from pyscf_agent.executors import LocalProcessExecutor

    return StudyApplicationService(task_executor=LocalProcessExecutor(wall_time_seconds=600))


def run_until_idle(service, study_id: str, *, poll_seconds: float = 2.0) -> dict:
    """Start the next stage of a saved Study and wait until it stops.

    A Study stops when it has finished or when it needs a decision from you
    (for example an active-space review). Returns the saved report.
    """
    from computational_study_agent.application.background import inspect_invocation

    work_dir = str(runs_dir())
    started = service.start_study(study_id, work_dir=work_dir)
    if not started.get('started') and not started.get('running'):
        raise RuntimeError('Study did not start: {0}'.format(started))
    directory = runs_dir() / study_id
    t0 = time.time()
    while True:
        invocation = inspect_invocation(directory)
        if invocation and not invocation['running']:
            break
        status = service.inspect_execution(study_id, work_dir=work_dir)
        counts = status.get('task_status_counts') or {}
        done = sum(n for key, n in counts.items() if key not in ('pending', 'not_executed'))
        print('\r  {0:5.0f} s  tasks finished: {1}/{2}   '.format(
            time.time() - t0, done, status.get('task_count', '?')), end='', flush=True)
        time.sleep(poll_seconds)
    print('\r  {0:5.0f} s  stage finished.{1}'.format(time.time() - t0, ' ' * 30))
    if invocation.get('error'):
        raise RuntimeError('Study stage failed: {0}'.format(invocation['error']))
    return service.open_study(study_id, work_dir=work_dir)['report']


def num(value: Any) -> float | None:
    """Turn report values such as '-109.27 Ha' or '4 a.u.' into floats."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError):
        return None


def show_table(rows: Iterable[dict], columns: Sequence[str], *, digits: int = 4) -> None:
    """Display a list of dictionaries as a small HTML table."""
    from IPython.display import HTML, display

    def fmt(value):
        if isinstance(value, float):
            return '{0:.{1}f}'.format(value, digits)
        return html.escape('' if value is None else str(value))

    head = ''.join('<th>{0}</th>'.format(html.escape(c)) for c in columns)
    body = ''.join(
        '<tr>' + ''.join('<td>{0}</td>'.format(fmt(row.get(c))) for c in columns) + '</tr>'
        for row in rows
    )
    display(HTML('<table><thead><tr>{0}</tr></thead><tbody>{1}</tbody></table>'.format(head, body)))


METHOD_COLORS = {
    'hf': '#7f7f7f',
    'mp2': '#9467bd',
    'ccsd': '#ff7f0e',
    'ccsd_t': '#1f77b4',
    'casscf': '#d62728',
    'fci': '#2ca02c',
}
