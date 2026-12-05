"""Lossless fragment partitions for the complete periodic IAO/PAO space."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json


def strict_orbital_indices(values, path='embedding.correlated_orbital_indices'):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f'{path} must be a list of non-negative integers')
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ValueError(f'{path} must contain non-negative integers without coercion')
    if len(set(values)) != len(values):
        raise ValueError(f'{path} must contain each orbital exactly once; duplicate indices are invalid')
    return list(values)


def normalize_periodic_fragments(fragments, *, norb=None, orbital_partition=None):
    """Validate structure before SCF, then complete coverage once LO size is known.

    Orbitals keep global unit-cell indices. Canonical ordering within a fragment
    does not change membership; the fragment list order is preserved because it
    identifies the solver and array artifacts. Empty input requests one full cell.
    """
    if not isinstance(fragments, (list, tuple)):
        raise ValueError('embedding.fragments must be a list of fragment objects')
    if norb is not None and (isinstance(norb, bool) or not isinstance(norb, int) or norb < 1):
        raise ValueError('The localized orbital count must be a positive integer')
    if not fragments:
        if norb is None:
            return []
        fragments = [{'fragment_id': 'unit-cell', 'label': 'Complete unit cell',
                      'orbital_indices': list(range(norb))}]
    normalized, seen_ids, seen_indices = [], set(), set()
    for position, fragment in enumerate(fragments):
        path = f'embedding.fragments[{position}]'
        if not isinstance(fragment, Mapping):
            raise ValueError(f'{path} must be a fragment object')
        unknown = set(fragment) - {'fragment_id', 'label', 'orbital_indices'}
        if unknown:
            raise ValueError(f'Unsupported {path} fields: ' + ', '.join(sorted(map(str, unknown))))
        default_id = 'unit-cell' if len(fragments) == 1 else f'fragment-{position + 1}'
        fragment_id = fragment.get('fragment_id', default_id)
        if not isinstance(fragment_id, str) or not fragment_id.strip() or fragment_id.strip() in seen_ids:
            raise ValueError('embedding fragment_id values must be non-empty unique strings')
        fragment_id = fragment_id.strip()
        label = fragment.get('label', fragment_id)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f'{path}.label must be a non-empty string')
        indices = strict_orbital_indices(fragment.get('orbital_indices', []), path + '.orbital_indices')
        if not indices:
            raise ValueError(f'{path} must contain at least one localized orbital')
        if seen_indices.intersection(indices):
            raise ValueError('Periodic DMET fragments must cover each orbital exactly once; overlapping fragments are invalid')
        seen_ids.add(fragment_id)
        seen_indices.update(indices)
        normalized.append({'fragment_id': fragment_id, 'label': label.strip(),
                           'orbital_indices': sorted(indices)})
    if norb is not None and seen_indices != set(range(norb)):
        raise ValueError('Periodic DMET fragments must cover every localized orbital exactly once, without omissions or out-of-range indices')
    if orbital_partition is not None:
        if not isinstance(orbital_partition, Mapping) or set(orbital_partition) != {'core', 'valence', 'virtual'}:
            raise ValueError('Periodic DMET requires the explicit core/valence/virtual orbital partition')
        core = strict_orbital_indices(orbital_partition['core'], 'orbital_partition.core')
        valence = strict_orbital_indices(orbital_partition['valence'], 'orbital_partition.valence')
        virtual = strict_orbital_indices(orbital_partition['virtual'], 'orbital_partition.virtual')
        if core or set(valence).intersection(virtual) or set(valence + virtual) != seen_indices:
            raise ValueError('The valence and virtual orbital partition must cover the complete fragment space without frozen core')
        for fragment in normalized:
            if not set(fragment['orbital_indices']).intersection(valence):
                raise ValueError(f"Fragment {fragment['fragment_id']} must contain at least one valence orbital for the native bath construction")
    return normalized


def fragment_partition_sha256(fragments):
    """Bind the reviewed, ordered fragment identities and membership to artifacts."""
    canonical = normalize_periodic_fragments(fragments)
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
