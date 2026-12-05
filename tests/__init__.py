"""Repository test suite.

Tests must not write into the user's CAFES data directory. Calculations run
without an explicit work directory, and the local Wiki store, default to
locations under ``XDG_DATA_HOME``; point it at a temporary directory for the
whole test run. Subprocesses started by the tests inherit the same directory.
Tests that check the defaults set these variables themselves.
"""

import atexit
import os
import shutil
import tempfile

_MARKER = 'CAFES_TEST_DATA_HOME'

if not os.environ.get(_MARKER):
    _data_home = tempfile.mkdtemp(prefix='cafes-tests-')
    atexit.register(shutil.rmtree, _data_home, True)
    os.environ[_MARKER] = _data_home
os.environ['XDG_DATA_HOME'] = os.environ[_MARKER]
for _name in ('PYSCF_AGENT_RUNS_DIR', 'PYSCF_AGENT_WIKI_DIR'):
    os.environ.pop(_name, None)
