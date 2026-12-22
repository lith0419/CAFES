"""Check that this Python environment is ready for the CAFES workshop.

Run it with the same Python (or Jupyter kernel) that you will use in the
workshop:

    python check_env.py

Send the final summary line to the instructors if anything fails.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import tempfile
import time

RESULTS = []


def check(name, function):
    t0 = time.time()
    try:
        detail = function()
        RESULTS.append((name, True, detail))
        print('[ OK ] {0}: {1} ({2:.1f} s)'.format(name, detail, time.time() - t0))
    except Exception as exc:  # report every failure instead of stopping at the first
        RESULTS.append((name, False, repr(exc)))
        print('[FAIL] {0}: {1}'.format(name, exc))


def python_version():
    if sys.version_info < (3, 10):
        raise RuntimeError('CAFES needs Python 3.10 or newer, found ' + platform.python_version())
    return platform.python_version()


def package(name):
    def inner():
        module = importlib.import_module(name)
        return getattr(module, '__version__', 'installed')
    return inner


def cafes_version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version('pyscf-agent')
    except PackageNotFoundError:
        return 'source checkout (no installed distribution)'
    from packaging.version import Version
    if Version(installed) < Version('0.3.1rc5'):
        raise RuntimeError('CAFES {0} is installed; the workshop needs 0.3.1 or newer'.format(installed))
    return installed


def threads():
    value = os.environ.get('OMP_NUM_THREADS')
    if value is None:
        raise RuntimeError('OMP_NUM_THREADS is not set; start with OMP_NUM_THREADS=1 as shown in README.md')
    return 'OMP_NUM_THREADS=' + value


def pyscf_h2():
    from pyscf import gto, scf
    energy = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).kernel()
    if abs(energy - (-1.1167)) > 1e-3:
        raise RuntimeError('unexpected H2 RHF energy {0:.6f}'.format(energy))
    return 'H2 RHF/STO-3G = {0:.6f} Ha'.format(energy)


def cafes_task():
    from pyscf_agent import CalculationApplicationService
    from pyscf_agent.executors import LocalProcessExecutor

    service = CalculationApplicationService(task_executor=LocalProcessExecutor(wall_time_seconds=120))
    request = {'atom': 'H 0 0 0; H 0 0 0.74', 'basis': 'sto-3g', 'method': 'ccsd'}
    with tempfile.TemporaryDirectory() as work_dir:
        report = service.execute_request(json.dumps(request), work_dir=work_dir,
                                         include_llm_feedback=False)
    if report['execution_status'] != 'succeeded':
        raise RuntimeError('CAFES task status: {0}; errors: {1}'.format(
            report['execution_status'], report.get('errors')))
    return 'H2 CCSD through CAFES = {0:.6f} Ha'.format(report['structured_results']['energy'])


def runs_dir():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cafes_workshop import runs_dir as resolve
    path = resolve()
    with tempfile.TemporaryFile(dir=path) as probe:
        probe.write(b'ok')
    return os.path.relpath(path)


if __name__ == '__main__':
    check('Python', python_version)
    for module in ('numpy', 'scipy', 'pyscf', 'matplotlib', 'pyscf_agent', 'computational_study_agent'):
        check('import ' + module, package(module))
    check('CAFES version', cafes_version)
    check('threads', threads)
    check('run directory', runs_dir)
    check('PySCF', pyscf_h2)
    check('CAFES', cafes_task)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print()
    print('SUMMARY: {0}'.format('ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)))
    sys.exit(1 if failed else 0)
