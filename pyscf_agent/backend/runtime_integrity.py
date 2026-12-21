"""Detect PySCF entry points replaced at run time, outside the recorded TaskSpec.

A task's numerical settings must be reproducible from its saved TaskSpec. A
``sitecustomize.py`` or other start-up hook on ``PYTHONPATH`` can replace a
PySCF constructor (for example wrap ``pyscf.mcscf.CASSCF`` to add a spin
penalty) without any trace in the TaskSpec or the generated input script.
This module finds such replacements so the runner can refuse the task.
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
from typing import Any, Dict, List, Optional

# Constructors the molecular workflows call. A replacement of any of them
# changes the computed state without changing the TaskSpec.
PYSCF_ENTRY_POINTS = {
    'pyscf.gto': ('M', 'Mole'),
    'pyscf.scf': ('HF', 'RHF', 'ROHF', 'UHF'),
    'pyscf.dft': ('RKS', 'ROKS', 'UKS'),
    'pyscf.mcscf': ('CASCI', 'CASSCF', 'UCASCI', 'UCASSCF', 'state_average_', 'state_average_mix_'),
    'pyscf.fci': ('FCI', 'solver'),
    'pyscf.fci.addons': ('fix_spin', 'fix_spin_'),
    'pyscf.mrpt': ('NEVPT',),
}


def _defining_file(obj: Any) -> Optional[str]:
    code = getattr(obj, '__code__', None)
    if code is not None:
        return os.path.realpath(code.co_filename)
    try:
        return os.path.realpath(inspect.getfile(obj))
    except (TypeError, OSError):
        return None


def _within(path: Optional[str], roots: List[str]) -> bool:
    return bool(path) and any(path == root or path.startswith(root + os.sep) for root in roots)


def pyscf_entry_point_replacements() -> List[Dict[str, Any]]:
    """Return PySCF entry points that are wrapped or defined outside PySCF."""
    try:
        import pyscf  # pylint: disable=import-outside-toplevel
    except ImportError:
        return []
    roots = [os.path.realpath(path) for path in getattr(pyscf, '__path__', [])]
    replacements = []
    for module_name, names in PYSCF_ENTRY_POINTS.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in names:
            obj = getattr(module, name, None)
            if obj is None:
                continue
            defined_in = _defining_file(obj)
            wrapped = getattr(obj, '__wrapped__', None) is not None
            if wrapped or not _within(defined_in, roots):
                replacements.append({
                    'entry_point': '{0}.{1}'.format(module_name, name),
                    'defined_in': defined_in,
                    'wrapped': wrapped,
                })
    return replacements


def startup_hooks() -> List[Dict[str, Any]]:
    """Return sitecustomize/usercustomize modules loaded from outside the interpreter."""
    prefixes = sorted({os.path.realpath(path) for path in (sys.prefix, sys.base_prefix, sys.exec_prefix)})
    hooks = []
    for name in ('sitecustomize', 'usercustomize'):
        module = sys.modules.get(name)
        location = getattr(module, '__file__', None) if module is not None else None
        if location and not _within(os.path.realpath(location), prefixes):
            hooks.append({'module': name, 'path': os.path.realpath(location)})
    return hooks


def runtime_integrity_report() -> Dict[str, Any]:
    replacements = pyscf_entry_point_replacements()
    return {
        'status': 'modified' if replacements else 'unmodified',
        'pyscf_entry_point_replacements': replacements,
        'startup_hooks': startup_hooks(),
        'pythonpath': [entry for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep) if entry],
    }


__all__ = [
    'PYSCF_ENTRY_POINTS',
    'pyscf_entry_point_replacements',
    'runtime_integrity_report',
    'startup_hooks',
]
