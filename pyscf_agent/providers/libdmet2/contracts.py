"""Bounded periodic restricted DMET contract, independent of approval artifacts."""

from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
import math
from collections.abc import Mapping

from .fragments import normalize_periodic_fragments, strict_orbital_indices


def _mapping(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise ValueError('Periodic DMET requires a structured TaskSpec')


def normalize_periodic_dmet_options(options=None):
    from ...registry import default_registry

    capability = default_registry().capability('dmet', namespace='periodic.solver')
    rules = capability.metadata.get('solver_options', {}) if capability else {}
    if not rules:
        raise RuntimeError('Registry does not define periodic.solver.dmet options')
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError('Periodic DMET solver.options must be an object')
    unknown = set(options) - set(rules)
    if unknown:
        raise ValueError('Unsupported periodic DMET options: ' + ', '.join(sorted(map(str, unknown))))
    result = {key: copy.deepcopy(rule['default']) for key, rule in rules.items()}
    result.update(options)
    for key, value in result.items():
        rule = rules[key]
        kind = rule['type']
        if kind == 'string':
            if not isinstance(value, str) or value not in rule['enum']:
                raise ValueError('{0} must be one of {1}'.format(key, rule['enum']))
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('{0} must be a positive finite number'.format(key))
            if kind == 'integer' and not isinstance(value, int):
                raise ValueError('{0} must be an integer'.format(key))
            if not math.isfinite(value) or value <= 0:
                raise ValueError('{0} must be positive and finite'.format(key))
            if kind == 'number':
                result[key] = float(value)
    return result


def validate_periodic_dmet_request(task_spec):
    task = _mapping(task_spec)
    periodic = task.get('periodic') or {}
    method = task.get('method') or {}
    system = task.get('system') or {}
    embedding = task.get('embedding') or {}
    errors = []
    if task.get('task_type') != 'periodic':
        errors.append('libDMET2 requires task_type=periodic')
    if (task.get('solver') or {}).get('name') != 'dmet':
        errors.append('Periodic libDMET2 requires solver.name=dmet')
    if embedding.get('enabled') is not True:
        errors.append('Periodic DMET requires embedding.enabled=true')
    if method.get('name', 'hf') != 'hf' or method.get('restricted') is False:
        errors.append('libDMET2 currently requires restricted HF')
    if system.get('spin', 0) != 0:
        errors.append('Restricted periodic DMET requires spin=0')
    if periodic.get('dimension', 3) != 3:
        errors.append('Periodic DMET currently requires a three-dimensional periodic cell')
    mesh = periodic.get('kmesh', [1, 1, 1])
    if not isinstance(mesh, (list, tuple)) or len(mesh) != 3 or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in mesh
    ):
        errors.append('Periodic DMET requires three positive integer kmesh dimensions')
    if periodic.get('kpoint_scheme', 'gamma_centered') != 'gamma_centered':
        errors.append('Periodic DMET requires a gamma_centered k-point grid')
    shift = periodic.get('kpoint_shift', [0, 0, 0])
    if not isinstance(shift, (list, tuple)) or len(shift) != 3 or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or item != 0 for item in shift
    ):
        errors.append('Periodic DMET requires zero kpoint_shift')
    if periodic.get('density_fitting_method') != 'gdf':
        errors.append('Periodic DMET currently requires density_fitting_method=gdf')
    if periodic.get('exxdiv', 'ewald') not in ('none', None):
        errors.append('Periodic DMET currently requires exxdiv=none')
    if periodic.get('smearing_method', 'none') != 'none' or periodic.get('smearing_sigma') is not None:
        errors.append('Periodic DMET currently requires an unsmeared reference HF')
    if embedding.get('provider') != 'libdmet2' or embedding.get('localization_method') != 'iao_pao':
        errors.append('Periodic DMET requires embedding.provider=libdmet2 and localization_method=iao_pao')
    if embedding.get('interaction'):
        errors.append('Periodic DMET does not accept custom embedding interactions')
    if embedding.get('include_pao', True) is not True:
        errors.append('Periodic DMET requires the complete IAO+PAO orbital space')
    try:
        normalize_periodic_fragments(embedding.get('fragments', []))
        strict_orbital_indices(embedding.get('correlated_orbital_indices', []))
        atoms = strict_orbital_indices(embedding.get('correlated_atom_indices', []), 'embedding.correlated_atom_indices')
        if atoms:
            errors.append('Periodic libDMET2 fragments require explicit localized orbital indices, not atom selection')
    except ValueError as exc:
        errors.append(str(exc))
    if (task.get('active_space') or {}).get('enabled'):
        errors.append('Periodic DMET does not accept active-space truncation')
    orbital = task.get('orbital_processing') or {}
    if orbital.get('enabled') or orbital.get('frozen_orbital_indices'):
        errors.append('Periodic DMET does not accept orbital processing or frozen cores')
    if (task.get('initial_state') or {}).get('mode', 'none') != 'none':
        errors.append('Periodic DMET restart is not supported')
    if (task.get('job') or {}).get('name', 'single_point') != 'single_point':
        errors.append('Periodic DMET supports only single_point jobs')
    if errors:
        raise ValueError('; '.join(errors))
    options = normalize_periodic_dmet_options((task.get('solver') or {}).get('options'))
    return {'options': options, 'kmesh': list(mesh), 'reference': 'restricted',
            'energy_unit': 'hartree', 'energy_normalization': 'per_unit_cell'}
