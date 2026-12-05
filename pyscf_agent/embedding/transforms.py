"""Provider-independent one-particle transforms in an orthonormal LO basis."""

from __future__ import annotations

from typing import Any


def identity_localized_orbitals(norb: int, *, layout: str = 'auto', leading_shape: Any = None) -> Any:
    import numpy as np

    layout = str(layout or 'auto').strip().lower()
    if int(norb) < 1:
        raise ValueError('norb must be positive')
    identity = np.eye(int(norb))
    if leading_shape:
        return np.broadcast_to(identity, tuple(leading_shape) + identity.shape).copy()
    return identity[None] if layout in ('kpoint', 'spin_kpoint') else identity


def _matrices(matrix: Any, coefficients: Any, layout: str) -> tuple:
    import numpy as np

    layout = str(layout or 'auto').strip().lower()
    matrix, coefficients = np.asarray(matrix), np.asarray(coefficients)
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError('operator matrices must be square')
    if coefficients.ndim < 2 or coefficients.shape[-2] != matrix.shape[-1]:
        raise ValueError('localized-orbital coefficients are incompatible with the AO dimension')
    if matrix.ndim == coefficients.ndim and matrix.shape[:-2] == coefficients.shape[:-2]:
        if matrix.ndim in (2, 3, 4):
            return matrix, coefficients
    if layout == 'spin' and matrix.ndim == 3 and coefficients.ndim == 2:
        return matrix, coefficients
    raise ValueError('operator and coefficient spin/k-point dimensions do not match')


def transform_one_body_to_local(operator: Any, coefficients: Any, *, layout: str = 'auto') -> Any:
    matrix, coefficients = _matrices(operator, coefficients, layout)
    return coefficients.conj().swapaxes(-1, -2) @ matrix @ coefficients


def transform_density_to_local(density: Any, coefficients: Any, overlap: Any, *, layout: str = 'auto') -> Any:
    import numpy as np

    layout = str(layout or 'auto').strip().lower()
    density, coefficients = _matrices(density, coefficients, layout)
    overlap = np.asarray(overlap)
    if overlap.ndim not in (2, 3) or overlap.shape[-2:] != density.shape[-2:]:
        raise ValueError('overlap must be a compatible molecular or k-point matrix')
    if overlap.ndim == 3:
        expected = density.shape[-3] if density.ndim >= 3 and layout != 'spin' else 1
        if overlap.shape[0] != expected:
            raise ValueError('density and overlap k-point dimensions do not match')
        if density.ndim == 2 or layout == 'spin':
            overlap = overlap[0]
    projected = coefficients.conj().swapaxes(-1, -2) @ overlap
    return projected @ density @ projected.conj().swapaxes(-1, -2)
