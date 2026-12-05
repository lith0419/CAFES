"""Process isolation and diagnostic files shared by all libDMET2 drivers.

Native execution changes process-wide cwd and streams. Every route must hold
NATIVE_EXECUTION_LOCK through its full attempt, including bridge construction.
"""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import os
from pathlib import Path
import threading


NATIVE_EXECUTION_LOCK = threading.RLock()


class LibDMET2ExecutionError(RuntimeError):
    def __init__(self, message, *, provider_log, provider_files, stage):
        super().__init__(message)
        self.provider_log = provider_log
        self.provider_files = provider_files
        self.stage = stage


@contextmanager
def native_context(path, mean_field, stream):
    """Upstream writes relative checkpoint names; isolate and restore process state."""
    previous = Path.cwd()
    objects = [mean_field, mean_field.cell, getattr(mean_field, 'with_df', None)]
    streams = [(obj, getattr(obj, 'stdout', None)) for obj in objects if obj is not None]
    df = getattr(mean_field, 'with_df', None)
    cderi = getattr(df, '_cderi', None)
    if isinstance(cderi, (str, os.PathLike)):
        df._cderi = str(Path(cderi).expanduser().resolve())
    try:
        for obj, _old in streams:
            obj.stdout = stream
        os.chdir(path)
        with redirect_stdout(stream), redirect_stderr(stream):
            yield
    finally:
        os.chdir(previous)
        for obj, old in streams:
            obj.stdout = old
        if df is not None:
            df._cderi = cderi


def checkpoint_files(directory, *, kind):
    """Collect native diagnostics without advertising checkpoint restart support."""
    return [{'kind': kind, 'provider': 'libdmet2',
             'path': str(path), 'restart_supported': False}
            for path in sorted(directory.rglob('*'))
            if path.is_file() and path.suffix in ('.h5', '.hdf5', '.json')]
