"""Pinned, density-paired transfer of a translated auxiliary correction."""
from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any, SupportsInt

from ..libdmet.density_restart import normalize_density_source, load_density_seed

SCHEMA = 'pyscf-agent.libdmet2-correlation-seed.v1'


def normalize_correlation_source(value: object) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'path', 'sha256', 'source_case_id', 'source_run_id'}:
        raise ValueError('correlation_potential_source requires a pinned artifact and source Run')
    source: dict[str, str] = normalize_density_source(value)
    if not source.get('path') or not source.get('source_run_id'):
        raise ValueError('correlation_potential_source requires path, sha256 and source_run_id')
    return source


def load_correlation_seed(
    spec: dict[str, Any],
    configuration: dict[str, Any],
    *,
    site_order: Iterable[SupportsInt],
    shape: tuple[int, ...],
    np: ModuleType,
) -> tuple[Any, dict[str, Any]]:
    source = normalize_correlation_source(configuration.get('correlation_potential_source'))
    if source is None:
        return np.zeros(shape), {'strategy': 'zero'}
    density_source = configuration.get('reference_density_source') or {}
    if not density_source.get('path') or source['source_run_id'] != density_source.get('source_run_id'):
        raise ValueError('Correlation and density seeds must use the same pinned source Run')
    # Reuse all graph, spin, solver, convergence and density-basis checks.
    _, density_provenance = load_density_seed(spec, configuration, np=np)
    if density_provenance['source_provider'] != 'libdmet2':
        raise ValueError('Correlation transfer requires a libDMET2 source')
    content = Path(source['path']).read_bytes()
    if hashlib.sha256(content).hexdigest() != source['sha256']:
        raise ValueError('Correlation source checksum mismatch')
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].item())
        correction = np.array(archive['correlation_potential'], copy=True)
        baseline = archive['mean_field_baseline_potential']
        effective = archive['effective_local_potential']
    if (metadata.get('schema') != SCHEMA or metadata.get('provider') != 'libdmet2'
            or metadata.get('converged') is not True or metadata.get('quality_passed') is not True
            or metadata.get('source_run_id') != source['source_run_id']
            or metadata.get('density_sha256') != density_source['sha256']
            or metadata.get('site_order') != list(map(int, site_order))):
        raise ValueError('Incompatible correlation source provenance or site ordering')
    for array in (correction, baseline, effective):
        if (array.shape != tuple(shape) or not np.all(np.isfinite(array))
                or not np.allclose(array, array.swapaxes(-1, -2).conj(), rtol=0, atol=1e-10)
                or np.max(np.abs(np.asarray(array).imag)) > 1e-10):
            raise ValueError('Correlation source must be finite, real Hermitian and match the impurity spin basis')
    if not np.allclose(effective - baseline, correction, rtol=0, atol=1e-10):
        raise ValueError('Correlation seed must exclude the source HF baseline')
    return correction.real.copy(), {
        'strategy': 'neighbor_correlation_correction', 'source': source,
        'density_sha256': density_source['sha256'],
        'source_arrays_sha256': metadata.get('source_arrays_sha256'),
        'correction_max_abs': float(np.max(np.abs(correction))),
        'baseline_policy': 'rebuild_target_hf_from_transferred_density',
    }
