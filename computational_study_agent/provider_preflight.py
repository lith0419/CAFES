"""Check that a local Study's optional providers are installed before it runs.

Each case is compiled with the same task workflow compiler used at execution,
so the required providers come from the module bindings in the registry rather
than from a separate list of solver names. Only optional providers with an
availability check are tested; PySCF and the CAFES runtime are dependencies of
the package itself. Remote and Slurm targets are not checked here, because the
providers must be installed on the execution host, not on this one.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from pyscf_agent import default_registry
from pyscf_agent.application.calculation_service import CalculationApplicationService

from .task_input import molecular_execution_request
from .validation import ValidationIssue

AVAILABILITY_CHECKS = {
    'provider.block2': ('pyscf_agent.providers.block2.availability', 'block2_availability'),
    'provider.libdmet': ('pyscf_agent.providers.libdmet.availability', 'libdmet_availability'),
    'provider.libdmet2': ('pyscf_agent.providers.libdmet2.availability', 'libdmet2_availability'),
    'provider.fcdmft': ('pyscf_agent.providers.fcdmft.availability', 'fcdmft_availability'),
}

INSTALL_HINTS = {
    'provider.block2': "Install Block2 with `python -m pip install -e '.[block2]'`.",
    'provider.libdmet': (
        "Install libDMET with `python -m pip install 'libdmet @ "
        "git+https://github.com/gkclab/libdmet_preview.git@main'`, or select the libdmet2 provider."
    ),
    'provider.libdmet2': 'Build and install the libDMET2 wheel (docs/guides/libdmet2.md, Installation).',
    'provider.fcdmft': 'Add fcDMFT to PYTHONPATH (docs/guides/installation.md, Optional providers).',
}

LOCAL_EXECUTOR_IDS = frozenset({'local', 'local-process'})


def runs_locally(task_executor: Any) -> bool:
    """Return whether Study tasks execute in this Python environment."""
    if task_executor is None:
        return True
    try:
        return task_executor.describe().get('executor_id') in LOCAL_EXECUTOR_IDS
    except Exception:  # noqa: BLE001 - an unknown executor is not assumed to be local
        return False


def _case_items(cases: Iterable[Any]) -> Iterable[Tuple[str, Mapping[str, Any]]]:
    for case in cases:
        if isinstance(case, Mapping):
            case_id, request = case.get('case_id'), case.get('request')
        else:
            case_id, request = getattr(case, 'case_id', ''), getattr(case, 'request', None)
        if isinstance(request, Mapping):
            yield str(case_id or ''), request


def required_providers(cases: Iterable[Any]) -> Dict[str, Dict[str, Any]]:
    """Map each optional provider to the cases and task types that need it."""
    registry = default_registry()
    service = CalculationApplicationService()
    required: Dict[str, Dict[str, Any]] = {}
    for case_id, request in _case_items(cases):
        try:
            result = service.validate_task_spec(molecular_execution_request(dict(request)))
        except (TypeError, ValueError):
            continue  # Invalid input is reported by the ordinary plan validation.
        configuration = result.get('workflow_configuration')
        if not result.get('valid') or not isinstance(configuration, Mapping):
            continue
        task_type = str((result.get('task_spec') or {}).get('task_type') or request.get('task_type') or '')
        for node in configuration.get('nodes') or ():
            binding = registry.provider_binding(node.get('module_id'))
            provider_id = binding.provider_id if binding is not None else ''
            if provider_id not in AVAILABILITY_CHECKS:
                continue
            entry = required.setdefault(provider_id, {'case_ids': [], 'task_types': set()})
            if case_id not in entry['case_ids']:
                entry['case_ids'].append(case_id)
            entry['task_types'].add(task_type)
    return required


def _availability(provider_id: str) -> Dict[str, Any]:
    module_name, function_name = AVAILABILITY_CHECKS[provider_id]
    check: Callable[[], Dict[str, Any]] = getattr(importlib.import_module(module_name), function_name)
    return check()


def _provider_ready(provider_id: str, availability: Mapping[str, Any], task_types: Iterable[str]) -> bool:
    if not availability.get('available'):
        return False
    if provider_id == 'provider.libdmet2' and 'model_hamiltonian' in set(task_types):
        return bool(availability.get('model_dmet_available', True))
    return True


def unavailable_provider_issues(
    cases: Iterable[Any],
    *,
    availability: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> List[ValidationIssue]:
    """Return one error per optional provider that the cases need but cannot import."""
    check = availability or _availability
    registry = default_registry()
    labels = {provider.provider_id: provider.label for provider in registry.providers_for()}
    issues: List[ValidationIssue] = []
    for provider_id, entry in sorted(required_providers(cases).items()):
        status = check(provider_id)
        if _provider_ready(provider_id, status, entry['task_types']):
            continue
        case_ids = entry['case_ids']
        scope = '{0} cases'.format(len(case_ids)) if len(case_ids) > 1 else 'case ' + case_ids[0]
        reason = str(status.get('reason') or '').strip()
        message = '{0} is required by {1} but is not installed in this environment.{2} {3}'.format(
            labels.get(provider_id, provider_id), scope,
            ' ' + reason if reason else '', INSTALL_HINTS[provider_id],
        )
        issues.append(ValidationIssue(
            severity='error', code='provider_unavailable', message=message.strip(), path='cases',
        ))
    return issues
