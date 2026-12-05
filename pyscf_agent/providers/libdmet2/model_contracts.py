"""Shared registered model-DMET contract for the independent libDMET2 runtime.

The shared Builder/DMET option parsers perform no native libdmet imports.
Both model providers accept the same scientific request contract. Numerical
execution remains in the selected provider; this module does not load either
native library or silently substitute one implementation for another.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..libdmet.dmet import normalize_dmet_options, validate_dmet_model_request
from .correlation_restart import normalize_correlation_source


def normalize_model_dmet_options(options=None):
    if options is not None and not isinstance(options, Mapping):
        raise ValueError('libDMET2 model solver.options must be an object')
    if options and 'interacting_bath' in options and not isinstance(options['interacting_bath'], bool):
        raise ValueError('libDMET2 interacting_bath must be boolean')
    options = dict(options or {})
    source = normalize_correlation_source(options.pop('correlation_potential_source', None))
    result = normalize_dmet_options(options)
    if source:
        density = result.get('reference_density_source') or {}
        if not density.get('path') or density.get('source_run_id') != source['source_run_id']:
            raise ValueError('Correlation transfer requires a pinned density from the same source Run')
        result['correlation_potential_source'] = source
    return result


def validate_model_dmet_request(spec, options=None):
    try:
        options = normalize_model_dmet_options(options)
        source = options.pop('correlation_potential_source', None)
        errors, configuration = validate_dmet_model_request(spec, options, provider='libdmet2')
        if (not errors and configuration['bath_construction'] == 'fixed_svd'
                and configuration['execution_mode'] != 'translational'):
            return ['bath_construction=fixed_svd currently requires translational libDMET2 execution'], None
        if source and not errors:
            if configuration['execution_mode'] != 'translational':
                return ['Correlation transfer currently requires translational libDMET2'], None
            configuration['correlation_potential_source'] = source
        return errors, configuration
    except (TypeError, ValueError) as exc:
        return [str(exc)], None
