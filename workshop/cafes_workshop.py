"""Small helpers shared by the CAFES workshop notebooks.

Everything scientific happens through the public CAFES services; this module
only waits for background Studies, strips units from report values, prints
compact tables and starts the Web interface, so that the notebooks stay short.
"""

from __future__ import annotations

import atexit
import html
import json
import os
import subprocess
import sys
import tempfile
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


def run_until_idle(service, study_id: str, *, poll_seconds: float = 2.0,
                   timeout_seconds: float = 1800.0) -> dict:
    """Start the next stage of a saved Study and wait until it stops.

    A Study stops when it has finished or when it needs a decision from you
    (for example an active-space review). Returns the saved report. Waiting
    ends after timeout_seconds or when you interrupt the cell; the Study itself
    keeps running, and calling this again with the same study_id continues to
    wait for it. Preparing the Study again would start a second calculation.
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
        total = status.get('task_count')
        progress = 'tasks finished: {0}/{1}'.format(done, total) if total else 'running'
        print('\r  {0:5.0f} s  {1}   '.format(time.time() - t0, progress), end='', flush=True)
        if time.time() - t0 > timeout_seconds:
            raise TimeoutError(
                'Study {0} is still running after {1:.0f} s. Call run_until_idle(studies, {0!r}) again to keep '
                'waiting (do not prepare the Study again), or stop it with studies.stop_study({0!r}, work_dir={2!r}).'.format(study_id, timeout_seconds, work_dir))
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


_web_server: dict = {}


def _jupyter_base_url() -> str:
    """Address prefix of the Jupyter server that runs this kernel ('/' on a laptop)."""
    prefix = os.environ.get('JUPYTERHUB_SERVICE_PREFIX')
    if prefix:
        return prefix
    try:
        from jupyter_server.serverapp import list_running_servers
        return next((s['base_url'] for s in list_running_servers() if s['pid'] == os.getppid()), '/')
    except ImportError:
        return '/'


def start_web_ui(*, proxy: bool | None = None) -> None:
    """Start your own CAFES Web server and show a link that opens it.

    The server picks a free port and admits only browsers that use this link,
    so many students can share one node. It stops with the notebook kernel or
    with stop_web_ui(). On JupyterHub the link goes through
    jupyter-server-proxy; pass proxy=True or proxy=False to override the choice.
    """
    from IPython.display import HTML, display

    process = _web_server.get('process')
    if process is None or process.poll() is not None:
        with tempfile.TemporaryDirectory() as directory:
            state_path, log_path = Path(directory) / 'state.json', Path(directory) / 'log.txt'
            with log_path.open('wb') as log:
                process = subprocess.Popen(
                    [sys.executable, '-m', 'pyscf_agent.web.server', '--port', '0', '--require-token',
                     '--no-open-browser', '--work-dir', str(runs_dir()), '--workbench-state', str(state_path)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    env={**os.environ, 'PYSCF_AGENT_RUNS_DIR': str(runs_dir())},
                    start_new_session=True,  # interrupting a cell must not stop the server
                )
            deadline = time.monotonic() + 60
            while not state_path.is_file():
                if process.poll() is not None or time.monotonic() > deadline:
                    process.kill()
                    raise RuntimeError('The Web server did not start:\n' + log_path.read_text(errors='replace')[-2000:])
                time.sleep(0.1)
            _web_server.update(process=process, **json.loads(state_path.read_text()))
        atexit.register(stop_web_ui)

    base_url = _jupyter_base_url()
    if base_url != '/' if proxy is None else proxy:
        url = '{0}/proxy/{1}/'.format(base_url.rstrip('/'), _web_server['port'])
        note = ('If the page is not found, jupyter-server-proxy is missing from the Jupyter server; '
                'ask an instructor.')
    else:
        url, note = 'http://127.0.0.1:{0}/'.format(_web_server['port']), ''
    display(HTML('<p><a href="{0}?token={1}" target="_blank" rel="noopener"><b>Open my CAFES Web interface</b></a></p>'
                 '<p>This link is personal: whoever has it can run calculations as you. {2}</p>'.format(
                     html.escape(url), _web_server['token'], note)))


def stop_web_ui() -> None:
    """Stop the server started by start_web_ui()."""
    process = _web_server.get('process')
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    _web_server.clear()


METHOD_COLORS = {
    'hf': '#7f7f7f',
    'mp2': '#9467bd',
    'ccsd': '#ff7f0e',
    'ccsd_t': '#1f77b4',
    'casscf': '#d62728',
    'fci': '#2ca02c',
}
