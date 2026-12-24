from __future__ import annotations

import copy
from typing import Any, Dict

from ...contracts import TaskSpec, task_spec_from_dict
from ...workflow_modules.runtime import ModuleInvocation
from .availability import block2_availability
from .config import (
    block2_options_for_orbital_processing,
    block2_options_for_outputs,
    model_block2_options,
    normalized_block2_provider_options,
    validate_block2_cas_options,
)


def _override_options(options: Dict[str, Any], requested: Dict[str, Any]) -> Dict[str, Any]:
    """Regenerate implicit weights whenever a module changes the root count."""
    options = dict(options)
    if 'nroots' in requested and 'state_average_weights' not in requested:
        if int(requested['nroots'] or 1) != int(options.get('nroots') or 1):
            options.pop('state_average_weights', None)
    options.update(requested)
    return options


def _provider_options(task_spec: TaskSpec, configuration: Dict[str, Any]) -> Dict[str, Any]:
    requested_options = block2_options_for_outputs(
        task_spec.solver.options,
        task_spec.analysis.outputs,
    )
    if task_spec.task_type == 'molecular' and task_spec.method.name in ('casci', 'casscf'):
        requested_options = block2_options_for_orbital_processing(
            requested_options, task_spec.orbital_processing,
        )
    return _override_options(requested_options, configuration)


def _task_options(task_spec: TaskSpec, options: Dict[str, Any]) -> Dict[str, Any]:
    if task_spec.task_type == 'model_hamiltonian':
        return model_block2_options(options, task_spec.analysis.outputs)
    validate_block2_cas_options(task_spec.method.name, options)
    return options


_EXCITED_DEFAULTS = {'excited_state_mode': 'state_averaged'}


def block2_task_options(task_spec: TaskSpec) -> Dict[str, Any]:
    """Preview the schedule, roots and restart source used during task.prepare."""
    config = task_spec.workflow.module_config
    options = _provider_options(task_spec, config.get('solver.block2.dmrg', {}))
    excited = config.get('solver.block2.excited_states')
    if excited:
        # The provider must accept the initial schedule before feature modules run.
        normalized_block2_provider_options(options)
        options = _override_options(options, {**_EXCITED_DEFAULTS, **excited})
    options = _override_options(options, config.get('solver.block2.mps_continuation', {}))
    return _task_options(task_spec, options)


def update_block2_options(options: dict, modules: dict, updates: dict) -> None:
    """Bind resolved values wherever a workflow would override the solver."""
    options.update(updates)
    for module in ('solver.block2.dmrg', 'solver.block2.mps_continuation'):
        override = modules.get(module, {})
        for key in override.keys() & updates.keys():
            override[key] = copy.deepcopy(updates[key])


def apply_block2_retry(task: TaskSpec, dmrg: Dict[str, Any], retry_count: int) -> bool:
    """Advance the resolved schedule, including overrides in the original workflow."""
    from .recovery import retry_schedule_updates

    updates = retry_schedule_updates(
        block2_task_options(task), dmrg.get('recovery_recommendation') or {}, dmrg.get('bond_dimension_plan'),
    )
    if not updates:
        return False
    checkpoint = dmrg.get('checkpoint_manifest')
    if isinstance(checkpoint, dict) and checkpoint.get('files'):
        updates.update(
            restart_manifest=copy.deepcopy(checkpoint), restart_required=True,
            restart_provenance={'selection': 'same_task_automatic_dmrg_recovery', 'source_retry_count': retry_count},
        )
    update_block2_options(task.solver.options, task.workflow.module_config, updates)
    return True


def prepare_block2_provider(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    state = copy.deepcopy(state)
    availability = block2_availability()
    task_spec = task_spec_from_dict(state.get('task_spec') or {})
    provider = dict(availability)
    requested_options = _provider_options(task_spec, invocation.configuration or {})
    # Configuration describes the request even on a client without block2.
    # The existing availability gate decides whether it can execute here.
    provider['configuration'] = normalized_block2_provider_options(_task_options(task_spec, requested_options))
    provider['configuration_source'] = {
        'solver_options': copy.deepcopy(task_spec.solver.options or {}),
        'module_configuration': copy.deepcopy(invocation.configuration or {}),
    }
    state['solver_provider'] = provider
    return state


def _configure_block2_feature(
    state: Dict[str, Any],
    invocation: ModuleInvocation,
    defaults: Dict[str, Any],
) -> Dict[str, Any]:
    state = copy.deepcopy(state)
    provider = dict(state.get('solver_provider') or {})
    if provider.get('provider') != 'block2_dmrg':
        raise ValueError('block2 feature modules require the solver.block2.dmrg provider module.')
    options = _override_options(provider.get('configuration') or {}, {**defaults, **(invocation.configuration or {})})
    provider['configuration'] = normalized_block2_provider_options(options)
    state['solver_provider'] = provider
    state.setdefault('block2_feature_configuration', {})[invocation.module_id] = {
        'runtime_id': invocation.runtime_id,
        'configuration': copy.deepcopy(invocation.configuration),
        'effective_provider_options': copy.deepcopy(provider['configuration']),
    }
    return state


def configure_entanglement_diagnostics(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    return _configure_block2_feature(state, invocation, {
        'compute_entanglement': True,
        'compute_mutual_information': False,
        'compute_bipartite_entanglement': True,
    })


def configure_bond_dimension_planning(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    return _configure_block2_feature(state, invocation, {})


def configure_excited_states(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    return _configure_block2_feature(state, invocation, _EXCITED_DEFAULTS)


def configure_mps_continuation(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    return _configure_block2_feature(state, invocation, {'restart_required': True})


def configure_symmetry_analysis(state: Dict[str, Any], invocation: ModuleInvocation) -> Dict[str, Any]:
    return _configure_block2_feature(state, invocation, {'compute_symmetry_analysis': True})


__all__ = [
    'block2_task_options', 'update_block2_options',
    'configure_bond_dimension_planning',
    'configure_entanglement_diagnostics',
    'configure_excited_states',
    'configure_mps_continuation',
    'configure_symmetry_analysis',
    'prepare_block2_provider',
]
