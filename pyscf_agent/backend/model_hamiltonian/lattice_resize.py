"""Rebuild finite periodic Builder lattices from their audited bond stencil."""

from __future__ import annotations

import copy
import itertools
import math
from collections import Counter

from ...input_validation import integer
from ...providers.libdmet.translation import audit_builder_translation
from .spec import check_site_count, model_spec_graph_view


SIZE_AXES = ('Lx', 'Ly')


def periodic_bond_stencil(spec, repetitions):
    """Resolve the undirected primitive bonds using signed Builder seam offsets."""
    a, b = spec['primitive_cell']['vectors']
    determinant = a[0] * b[1] - a[1] * b[0]
    if not math.isfinite(determinant) or abs(determinant) < 1e-12:
        raise ValueError('Periodic Builder lattices require independent primitive lattice vectors')
    by_id = {site['id']: site for site in spec['sites']}
    stencil = {}
    observed = Counter()
    bond_fields = {'id', 'source', 'target', 'periodic', 'offset', 'cell_offset'}
    for bond in spec['bonds']:
        source, target = by_id[bond['source']], by_id[bond['target']]
        offset = bond.get('offset')
        if not isinstance(offset, dict):
            if bond.get('periodic'):
                raise ValueError(
                    'Lx/Ly scans require explicit Cartesian offsets on periodic Builder bonds'
                )
            offset = {'x': 0, 'y': 0}
        ox, oy = float(offset.get('x', 0)), float(offset.get('y', 0))
        coefficients = ((ox * b[1] - oy * b[0]) / determinant, (a[0] * oy - a[1] * ox) / determinant)
        if any(
            not math.isfinite(c)
            or not math.isclose(c, round(c), abs_tol=1e-8)
            or round(c) % repetitions[i]
            for i, c in enumerate(coefficients)
        ):
            raise ValueError(
                'Periodic bond offsets must be integer supercell translations'
            )
        delta = tuple(
            target['cell_index'][i] - source['cell_index'][i] + round(coefficients[i])
            for i in range(2)
        )
        forward = (source['basis_index'], target['basis_index'], *delta)
        reverse = (target['basis_index'], source['basis_index'], *(-d for d in delta))
        key = min(forward, reverse)
        properties = {
            k: copy.deepcopy(v) for k, v in bond.items() if k not in bond_fields
        }
        if key in stencil and stencil[key] != properties:
            raise ValueError('Lx/Ly scans cannot resize cell-dependent bond properties')
        stencil[key] = properties
        anchor = tuple(source['cell_index'] if forward == key else target['cell_index'])
        observed[(anchor, key)] += 1
    expected = Counter(
        (cell, key)
        for cell in itertools.product(range(repetitions[0]), range(repetitions[1]))
        for key in stencil
    )
    if observed != expected:
        raise ValueError('Bonds do not form a complete translation-equivalent stencil')
    return stencil


def resize_periodic_lattice(spec, sizes):
    """Preserve primitive-cell terms and spin-resolved filling, not particle count.

    Explicit Builder seam offsets resolve the direction even for two-cell axes.
    A missing offset on a periodic bond is ambiguous and is never guessed.
    """
    if (
        spec.get('representation', 'finite_cluster') != 'finite_cluster'
        or spec.get('boundary') != 'periodic'
    ):
        raise ValueError('Lx/Ly scans require a finite periodic Builder lattice')
    if (
        spec.get('geometry_coupled_hopping')
        or spec.get('geometry_coupled_interaction')
        or (spec.get('phonons') or {}).get('enabled')
    ):
        raise ValueError(
            'Lx/Ly scans do not support geometry-coupled coefficients or phonons'
        )
    audit = audit_builder_translation(spec)
    if not audit['eligible'] or audit['dimension'] != 2:
        raise ValueError(
            'Lx/Ly scans require a translation-equivalent 2D primitive-cell lattice: '
            + '; '.join(audit['issues'])
        )
    old = audit['repetitions']
    shape = [integer(sizes.get(axis, old[i]), axis) for i, axis in enumerate(SIZE_AXES)]
    if any(n < 2 or n > 64 for n in shape):
        raise ValueError('Lx and Ly must be integers from 2 to 64 primitive cells')
    vectors = spec['primitive_cell']['vectors']
    a, b = vectors
    det = a[0] * b[1] - a[1] * b[0]
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError('Lx/Ly scans require independent primitive lattice vectors')
    sites = spec['sites']
    check_site_count(spec, len(sites))
    by_cell = {(tuple(s['cell_index']), s['basis_index']): s for s in sites}
    basis_size = audit['basis_size']
    if set(c for c, _ in by_cell) != set(
        itertools.product(range(old[0]), range(old[1]))
    ):
        raise ValueError('Lx/Ly scans require contiguous cell indices starting at zero')
    basis = [by_cell[((0, 0), i)] for i in range(basis_size)]
    structural = {'id', 'x', 'y', 'cell_index'}
    for site in sites:
        ref = basis[site['basis_index']]
        if {k: v for k, v in site.items() if k not in structural} != {
            k: v for k, v in ref.items() if k not in structural
        }:
            raise ValueError('Lx/Ly scans cannot resize cell-dependent site properties')
        for j, axis in enumerate(('x', 'y')):
            expected = ref.get(axis, 0) + sum(
                site['cell_index'][i] * vectors[i][j] for i in range(2)
            )
            if not math.isclose(site.get(axis, 0), expected, abs_tol=1e-8):
                raise ValueError(
                    'Site coordinates do not match the primitive-cell vectors: '
                    f'site {site["id"]}, cell_index={site["cell_index"]}, '
                    f'basis_index={site["basis_index"]}, {axis}={site.get(axis, 0)!r}, '
                    f'expected {expected!r}. Re-export the original periodic Builder '
                    'lattice with consistent coordinates and primitive-cell metadata.'
                )
    counts = spec.get('nelec')
    if not isinstance(counts, (list, tuple)) or len(counts) != 2:
        raise ValueError('Lx/Ly scans require explicit spin-resolved electron counts')
    new_count = math.prod(shape) * basis_size
    electrons = []
    for n in counts:
        numerator = integer(n, 'nelec') * new_count
        if numerator % len(sites):
            raise ValueError(
                'This lattice size cannot preserve the spin-resolved filling with integer electron counts'
            )
        electrons.append(numerator // len(sites))
    stencil = periodic_bond_stencil(spec, old)
    result = copy.deepcopy(spec)
    result['sites'], result['bonds'] = [], []
    ids = {}
    for y in range(shape[1]):
        for x in range(shape[0]):
            for i, ref in enumerate(basis):
                site = copy.deepcopy(ref)
                site.update(id=len(ids), cell_index=[x, y])
                site.update(
                    {
                        axis: ref.get(axis, 0) + x * a[j] + y * b[j]
                        for j, axis in enumerate(('x', 'y'))
                    }
                )
                ids[(x, y, i)] = site['id']
                result['sites'].append(site)
    pairs = set()
    for x, y in itertools.product(range(shape[0]), range(shape[1])):
        for (source_basis, target_basis, dx, dy), properties in sorted(stencil.items()):
            tx, ty = (x + dx) % shape[0], (y + dy) % shape[1]
            source, target = ids[(x, y, source_basis)], ids[(tx, ty, target_basis)]
            pair = tuple(sorted((source, target)))
            if source == target or pair in pairs:
                raise ValueError(
                    'This size aliases distinct bonds; choose a larger lattice'
                )
            pairs.add(pair)
            wx, wy = x + dx - tx, y + dy - ty
            bond = copy.deepcopy(properties)
            bond.update(
                id=len(result['bonds']),
                source=source,
                target=target,
                periodic=bool(wx or wy),
                offset={'x': wx * a[0] + wy * b[0], 'y': wx * a[1] + wy * b[1]},
            )
            result['bonds'].append(bond)
    result['primitive_cell']['repetitions'] = shape
    result['cell'] = {
        'a': dict(zip(('x', 'y'), [v * shape[0] for v in a[:2]])),
        'b': dict(zip(('x', 'y'), [v * shape[1] for v in b[:2]])),
        'origin': copy.deepcopy(
            (spec.get('cell') or {}).get('origin', {'x': 0, 'y': 0})
        ),
    }
    result['nelec'] = electrons
    if 'nsites' in result:
        result['nsites'] = len(result['sites'])
    result['spin_multiplicity'] = abs(electrons[0] - electrons[1]) + 1
    result['graph'] = model_spec_graph_view(result)
    return result
