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
    if Version(installed) < Version('0.3.1rc9'):
        raise RuntimeError('CAFES {0} is installed; the workshop needs 0.3.1 or newer'.format(installed))
    return installed


def threads():
    value = os.environ.get('OMP_NUM_THREADS')
    if not value or not value.strip().isascii() or not value.strip().isdecimal() or not 1 <= int(value) <= 2**31 - 1:
        raise RuntimeError('OMP_NUM_THREADS must be a positive integer. Start with OMP_NUM_THREADS=1 as shown in README.md.')
    return 'OMP_NUM_THREADS=' + value


def pyscf_h2():
    from pyscf import gto, scf
    energy = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).kernel()
    if abs(energy - (-1.1167)) > 1e-3:
        raise RuntimeError('unexpected H2 RHF energy {0:.6f}'.format(energy))
    return 'H2 RHF/STO-3G = {0:.6f} Ha'.format(energy)


def reference_data():
    from itertools import combinations_with_replacement

    import numpy as np
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'h2o_fci_631g.csv')
    table = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8', ndmin=1)
    # Notebook 03 fills the other half of the square grid by exchanging the two O–H bonds.
    axis = [i / 100 for i in (*range(80, 120, 5), *range(120, 241, 10))]
    expected = {('grid', x, y) for x, y in combinations_with_replacement(axis, 2)}
    expected.update({('beyond', 1.0, 3.0), ('beyond', 1.0, 3.5)})
    expected.update(('test', x, y) for x, y in (
        (0.83, 2.35), (0.87, 0.87), (0.92, 1.55), (0.97, 0.97), (0.98, 1.25), (1.03, 2.05),
        (1.25, 1.25), (1.35, 1.75), (1.45, 2.25), (1.65, 1.65), (1.85, 2.15), (2.25, 2.35),
    ))
    actual = set(zip(table['kind'], table['r1'], table['r2']))
    if len(table) != len(expected) or actual != expected or not np.isfinite(table['energy']).all():
        raise RuntimeError('data/h2o_fci_631g.csv is incomplete; get the workshop folder again')
    return '{0} FCI energies for notebook 03'.format(len(table))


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
    check('threads', threads)
    if not RESULTS[-1][1]:
        # Prevent invalid thread settings reaching the numerical libraries during the remaining checks.
        os.environ['OMP_NUM_THREADS'] = '1'
    for module in ('numpy', 'scipy', 'pyscf', 'matplotlib', 'pyscf_agent', 'computational_study_agent'):
        check('import ' + module, package(module))
    check('CAFES version', cafes_version)
    check('run directory', runs_dir)
    check('reference data', reference_data)
    check('PySCF', pyscf_h2)
    check('CAFES', cafes_task)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print()
    print('SUMMARY: {0}'.format('ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)))
    sys.exit(1 if failed else 0)
