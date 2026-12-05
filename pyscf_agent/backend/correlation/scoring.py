"""Validated access to the registered correlation-risk scoring policy."""
from __future__ import annotations

import copy
from functools import lru_cache
import math
from types import MappingProxyType
from typing import Any, Dict, Mapping, Set


def _numeric_group(
    policy: Mapping[str, Any], name: str, required: Set[str], *, allow_zero: bool = False,
) -> Dict[str, float]:
    values = policy.get(name)
    if not isinstance(values, dict) or set(values) != required:
        raise RuntimeError(f'Registry correlation_risk_scoring has incomplete {name}')
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
        for value in values.values()
    ):
        raise RuntimeError(f'Registry correlation_risk_scoring has invalid values in {name}')
    return {key: float(value) for key, value in values.items()}


@lru_cache(maxsize=1)
def _registered_policy() -> Dict[str, Any]:
    from ...registry import default_registry
    from ...registry.defaults.study import MOLECULAR_ROUTING_THRESHOLDS

    registry = default_registry()
    capability = registry.capability('correlation_risk_scoring', namespace='study.policy')
    if capability is None or not isinstance(capability.metadata, dict):
        raise RuntimeError("Registry study policy 'correlation_risk_scoring' is unavailable")
    diagnostic = registry.capability('correlation_diagnostics', namespace='molecular.workflow_option')
    if diagnostic is None:
        raise RuntimeError("Registry molecular option 'correlation_diagnostics' is unavailable")
    contract = diagnostic.metadata['diagnostic_contract']
    policy = capability.metadata
    weights = _numeric_group(policy, 'overall_score_weights', {'physics', 'solver_stress'}, allow_zero=True)
    levels = _numeric_group(policy, 'level_thresholds', {'moderate', 'strong'}, allow_zero=True)
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError('Registry correlation_risk_scoring overall weights must sum to 1')
    if not levels['moderate'] < levels['strong'] <= 1.0:
        raise RuntimeError('Registry correlation_risk_scoring requires moderate < strong <= 1')
    thresholds = _numeric_group(policy, 'molecular_thresholds', set(MOLECULAR_ROUTING_THRESHOLDS))
    ordered_thresholds = (
        ('ccsd_t1_warning_restricted', 'ccsd_t1_warning_open_shell', 'ccsd_t1_promotion'),
        ('ccsd_d1_warning', 'ccsd_d1_promotion'),
        ('correlated_natural_occupation_moderate', 'correlated_natural_occupation_strong'),
        ('correlated_frontier_occupation_min', 'correlated_frontier_occupation_max'),
        ('fractional_occupation_lower_bound', 'fractional_occupation_upper_bound'),
        ('many_body_numerical_degeneracy_hartree', 'many_body_near_degeneracy_hartree'),
    )
    if any(
        thresholds[lower] >= thresholds[upper]
        for names in ordered_thresholds for lower, upper in zip(names, names[1:])
    ):
        raise RuntimeError('Registry correlation_risk_scoring has unordered molecular thresholds')
    if max(thresholds[name] for name in (
        'correlated_natural_occupation_strong', 'uno_promotion', 'frontier_degeneracy_warning_score',
    )) > 1.0:
        raise RuntimeError('Registry correlation_risk_scoring molecular score thresholds must be at most 1')
    return {
        **policy,
        'overall_score_weights': weights,
        'level_thresholds': levels,
        'physics_component_weights': _numeric_group(
            policy, 'physics_component_weights', set(contract['physics_components']) - {'open_shell'},
        ),
        'solver_stress_component_weights': _numeric_group(
            policy, 'solver_stress_component_weights', set(contract['solver_stress_components']),
        ),
        'molecular_thresholds': thresholds,
    }


def correlation_scoring_policy() -> Dict[str, Any]:
    return copy.deepcopy(_registered_policy())


def molecular_diagnostic_thresholds() -> Mapping[str, float]:
    return MappingProxyType(_registered_policy()['molecular_thresholds'])


def overall_correlation_score(physics_score: float, solver_stress_score: float) -> float:
    weights = _registered_policy()['overall_score_weights']
    return float(weights['physics']) * physics_score + float(weights['solver_stress']) * solver_stress_score


def correlation_strength_level(score: float) -> str:
    levels = _registered_policy()['level_thresholds']
    if score >= float(levels['strong']):
        return 'strong'
    if score >= float(levels['moderate']):
        return 'moderate'
    return 'weak'
