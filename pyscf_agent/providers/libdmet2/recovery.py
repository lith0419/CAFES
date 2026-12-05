"""Scoped, reviewable recovery for the libDMET2 impurity SCF stage."""

from __future__ import annotations

import re

from ..libdmet.recovery import impurity_diis_recovery_proposal
from .model_contracts import normalize_model_dmet_options


def dmet_scf_recovery(options, *, exception_type, traceback_text):
    frames = str(traceback_text).replace('\\', '/')
    linear_algebra_error = exception_type == 'LinAlgError' or (
        exception_type == 'LibDMET2ExecutionError'
        and re.search(r'(?:^|\n)(?:[\w.]+\.)?LinAlgError:', frames) is not None
    )
    if not linear_algebra_error or not all(marker in frames for marker in (
        'pyscf/lib/diis.py', 'in extrapolate',
    )):
        return None
    if not any(marker in frames for marker in (
        'libdmet2/solver/scf_solver.py', 'libdmet2/solver/scf.py',
    )):
        return None
    configuration = normalize_model_dmet_options(options)
    file = {'fci': 'fci_solver.py', 'ccsd': 'cc_solver.py'}.get(configuration['impurity_solver'])
    if not file or 'libdmet2/solver/' + file not in frames or not configuration['impurity_scf_diis']:
        return None
    return {**impurity_diis_recovery_proposal(), 'provider': 'libdmet2'}
