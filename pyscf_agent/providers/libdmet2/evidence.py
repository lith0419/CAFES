"""Shared scalar and restricted-density checks at native libDMET2 boundaries."""

from __future__ import annotations

import math


def real_scalar(value, name):
    import numpy as np
    scalar = complex(np.asarray(value).item())
    if not math.isfinite(scalar.real) or not math.isfinite(scalar.imag) or abs(scalar.imag) > 1e-8:
        raise ValueError('{0} must be finite and real'.format(name))
    return scalar.real


def audit_restricted_density(density, *, nelec, name):
    """libDMET2 restricted densities are spin traced, without a spin axis."""
    import numpy as np
    rho = np.asarray(density)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or not np.all(np.isfinite(rho)):
        raise ValueError('{0} must be a finite 2D spin-traced density'.format(name))
    residual = float(np.max(np.abs(rho - rho.conj().T)))
    count = real_scalar(np.trace(rho), name + ' electron count')
    if residual > 1e-7 or abs(count - float(nelec)) > 1e-5:
        raise ValueError('{0} violates Hermiticity or spin-traced electron count'.format(name))
    return {'electron_count': count, 'expected_electron_count': float(nelec),
            'hermiticity_residual': residual, 'density_convention': 'restricted_spin_traced'}
