"""Shared molecular system input for task execution, study planning and estimates."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..contracts import SystemSpec
from ..input_validation import boolean, finite_float_list, integer, length_unit, validate_dataclass_input
from ..pyscf_i18n import t
from .state import _make_error


def resolve_geometry(request: Dict[str, Any]) -> tuple[Any, str]:
    """Resolve just the geometry before full validation of each expanded case."""
    nested = request.get('system', {})
    if not isinstance(nested, dict):
        raise ValueError('task_spec.system must be an object')
    atom = normalize_atom_text(request.get('atom', nested.get('atom')))
    # Empty shorthand is common in forms. It must not replace an explicit unit.
    unit = length_unit(nested.get('unit'), 'system.unit')
    if request.get('unit') not in (None, ''):
        shorthand = length_unit(request['unit'])
        if nested.get('unit') not in (None, '') and shorthand != unit:
            raise ValueError('unit and system.unit must specify the same length unit')
        unit = shorthand
    return atom, unit


def resolve_system_input(request: Dict[str, Any]) -> SystemSpec:
    """Merge task shorthand into a fresh system using the public input contract."""
    fields = validate_dataclass_input(request['system'], SystemSpec, 'task_spec.system') if 'system' in request else {}
    fields.pop('schema', None)
    fields['atom'], fields['unit'] = resolve_geometry(request)
    if 'basis' in request:
        fields['basis'] = request['basis']
    for name in ('charge', 'spin'):
        if request.get(name) is not None:
            fields[name] = integer(request[name], name)
    if request.get('symmetry') is not None:
        fields['symmetry'] = boolean(request['symmetry'], 'symmetry')
    return SystemSpec(**fields)


def atom_entries(text: str) -> List[str]:
    return [entry.strip() for entry in text.replace(';', '\n').split('\n') if entry.strip()]


def normalize_atom_text(atom: Any) -> Any:
    if not isinstance(atom, str):
        return atom

    # PySCF treats commas as field separators and reads only the first three coordinates.
    text = atom.strip().replace('\r\n', '\n').replace('\r', '\n').replace(',', ' ')
    # The second XYZ line is a comment, even when empty. Never discard extra atoms.
    lines = text.split('\n', 2)
    if len(lines) == 3 and re.fullmatch(r'\d+', lines[0].strip()):
        entries = atom_entries(lines[2])
        if len(entries) == int(lines[0]) and all(len(entry.split()) == 4 for entry in entries):
            return '\n'.join(entries)
    return text


def validate_atom_format(atom: Any) -> Optional[Dict[str, Any]]:
    if atom is None:
        return None
    if isinstance(atom, (list, tuple)):
        return _make_error(
            'validation',
            'invalid_atom_format',
            t('validation_invalid_atom_type'),
            details={'received_type': type(atom).__name__},
        )
    if not isinstance(atom, str) or not atom.strip():
        return _make_error(
            'validation',
            'invalid_atom_format',
            t('validation_invalid_atom_string'),
        )

    entries = atom_entries(normalize_atom_text(atom))
    if not entries:
        return _make_error(
            'validation',
            'invalid_atom_format',
            t('validation_invalid_atom_empty'),
        )

    for entry in entries:
        parts = entry.split()
        if len(parts) != 4 or entry.startswith('#'):
            return _make_error(
                'validation',
                'invalid_atom_format',
                t('validation_invalid_atom_entry'),
                details={'entry': entry},
            )
        try:
            finite_float_list(parts[1:])
        except ValueError:
            return _make_error(
                'validation',
                'invalid_atom_format',
                t('validation_invalid_atom_numeric'),
                details={'entry': entry},
            )
    return None
