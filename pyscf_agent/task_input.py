"""Resolve registered TaskSpec spellings before applying defaults or validation."""
from __future__ import annotations

import copy
from functools import lru_cache

from .cas_solver import CAS_METHODS, adopt_solver, changes_solver, normalize_cas_solver, request_method_name
from .input_validation import boolean
from .registry.platform import default_registry, periodic_solver_capability, task_input_alias_map


@lru_cache(maxsize=1)
def _task_shorthand():
    """Index the registry by section, separating scalar forms from flat fields."""
    aliases = {}
    scalars = {}
    for alias, path in task_input_alias_map().items():
        section, _, field = path.rpartition('.')
        if alias == section.rsplit('.', 1)[-1]:
            scalars[section] = field
        if alias != section:
            aliases.setdefault(section, {}).setdefault(field, []).append(alias)
    return aliases, scalars


def _owner(payload, section, *, create=False):
    *parents, key = section.split('.')
    for parent in parents:
        if not isinstance(payload, dict):
            return None, key
        payload = payload.setdefault(parent, {}) if create else payload.get(parent, {})
    return payload, key


def inferred_task_type(request, expanded, *, task_type=None):
    """Choose the same domain for registry lookups and single-task defaults.

    An explicit Study domain also applies to layers containing only overrides.
    Empty model sections in serialized tasks do not select a model solver.
    """
    if 'task_type' in expanded:
        value = str(expanded['task_type']).strip() or 'molecular'
        return default_registry().canonical_capability_id(value, namespace='task_type') or value
    if task_type:
        return str(task_type).strip()
    model = expanded.get('model_hamiltonian')
    if isinstance(model, dict) and (model.get('spec') or model.get('input_file') is not None):
        return 'model_hamiltonian'
    periodic = expanded.get('periodic')
    if 'periodic' in request or (
        isinstance(periodic, dict) and {'structure_format', 'structure_text', 'basis', 'pseudo'}.intersection(periodic)
    ):
        return 'periodic'
    return 'molecular'


def _canonical_names(payload, task_type):
    """Use only registered equivalents. Leave unknown names for diagnostics."""
    registry = default_registry()

    def resolve(section, field, namespace):
        if not isinstance(section, dict):
            return
        name = section.get(field)
        if isinstance(name, str) and name and '$' not in name:
            if namespace == 'periodic.solver':
                solver = periodic_solver_capability(name)
                canonical = solver.id if solver else None
            else:
                canonical = registry.canonical_capability_id(name, namespace=namespace)
            if canonical is not None:
                section[field] = canonical

    method_ns = 'molecular.method'
    solver_ns = 'molecular.active_space_solver'
    if task_type == 'model_hamiltonian':
        method_ns = solver_ns = 'model_hamiltonian.solver'
    elif task_type == 'periodic':
        method_ns, solver_ns = 'periodic.method', 'periodic.solver'
    resolve(payload.get('method'), 'name', method_ns)
    resolve(payload.get('solver'), 'name', solver_ns)
    resolve(payload, 'active_space_solver', 'molecular.active_space_solver')
    resolve(payload.get('active_space'), 'target_method', 'molecular.method')
    resolve(payload.get('active_space'), 'target_solver', 'molecular.active_space_solver')


def _implied_switch(section, fields):
    """Only shorthand enables these features implicitly in the task parser."""
    if section == 'active_space' and fields.keys() - {'approved'}:
        return True
    if section == 'density_fitting' and 'auxbasis' in fields:
        return True
    if section == 'orbital_processing' and 'localization_method' in fields:
        return str(fields['localization_method'] or 'none').strip().lower() != 'none'
    return None


def canonical_task_input(request, *, check_conflicts=False, task_type=None, legacy=False):
    """Expand one authored layer, keeping unknown fields and omitting defaults.

    New tasks honor explicit switches. Reading a historical Study can opt
    into the old implicit switches without changing the persisted request.
    """
    aliases_by_section, scalars = _task_shorthand()
    result = copy.deepcopy(request)
    for section, field in scalars.items():
        owner, key = _owner(result, section)
        if isinstance(owner, dict) and key in owner and not isinstance(owner[key], dict):
            if owner[key] is None and field == 'enabled':
                del owner[key]
            else:
                owner[key] = {field: owner[key]}
    for section, aliases in aliases_by_section.items():
        owner, key = _owner(result, section)
        if not isinstance(owner, dict) or not isinstance(owner.get(key, {}), dict):
            continue  # Preserve malformed sections for TaskSpec validation.
        nested = owner.get(key, {})
        supplied = {}
        for name, spellings in aliases.items():
            flat = [alias for alias in spellings if alias in request]
            if not flat:
                continue
            value = result[flat[-1]]
            if name == 'unit' and 'unit' in nested:
                from pyscf_agent.backend.system_input import resolve_geometry
                _, value = resolve_geometry(request)
            elif check_conflicts:
                expected = nested.get(name, value)
                if any(request[alias] != expected for alias in flat):
                    raise ValueError(f'Conflicting task inputs for {section}.{name}: {", ".join(flat)}')
            for alias in flat:
                result.pop(alias)
            # Null flat settings historically leave the default (or an existing
            # nested value) intact. Explicit null for optional fields such as
            # xc must still clear an inherited setting.
            if value is None and name in (
                'spin', 'charge', 'symmetry', 'enabled', 'approved', 'use_natural_orbitals',
                'max_cycle', 'verbose', 'avas_threshold',
            ):
                continue
            supplied[name] = value
        if supplied:
            implied = _implied_switch(section, supplied)
            # A switch in this layer is explicit. Legacy requests keep the
            # parser's historical shorthand precedence for reproducibility.
            explicit = 'enabled' in nested or 'enabled' in supplied
            if implied is not None and (legacy or not explicit):
                supplied['enabled'] = implied
            owner, key = _owner(result, section, create=True)
            owner[key] = {**nested, **supplied}
        # Review gates run before TaskSpec validation. A string such as
        # "false" must never count as approval. Preserve template expressions.
        entry = owner.get(key, {})
        for name in ('enabled', 'approved', 'restricted', 'density_fit'):
            value = entry.get(name)
            if isinstance(value, str) and '$' not in value:
                entry[name] = boolean(value, f'{section}.{name}')
    domain = inferred_task_type(request, result, task_type=task_type)
    if 'task_type' in result:
        result['task_type'] = domain
    _canonical_names(result, domain)
    if domain == 'molecular' and request_method_name(result) in CAS_METHODS:
        normalize_cas_solver(result)
    return result


def merge_task_inputs(*layers, check_conflicts=False, task_type=None, dropped=None):
    """Apply only canonical patches. A new active space needs its own approval.

    Inherited solver options that no longer apply are added to dropped.
    """
    result = {}
    for layer in layers:
        patch = canonical_task_input(
            layer, check_conflicts=check_conflicts, task_type=result.get('task_type') or task_type,
        )
        domain = patch.get('task_type', result.get('task_type', task_type or 'molecular'))
        molecular = domain == 'molecular'
        method = request_method_name(patch) or request_method_name(result)
        if molecular and method in CAS_METHODS:
            # An override can omit the method. Resolve its aliases in the
            # inherited role, or bind a prior diagnostic target at CAS entry.
            if request_method_name(patch) not in CAS_METHODS:
                normalize_cas_solver(patch)
            elif request_method_name(result) not in CAS_METHODS:
                normalize_cas_solver(result)
        switched = changes_solver(result, patch, domain)
        adopt_solver(result, patch, domain, dropped)
        for key, value in patch.items():
            prior = result.get(key)
            if isinstance(prior, dict) and isinstance(value, dict):
                if key == 'post_cas' and 'sc_nevpt2' in prior and 'sc_nevpt2' in value:
                    value['sc_nevpt2'] = {**prior['sc_nevpt2'], **value['sc_nevpt2']}
                # Approval is a decision about one complete orbital selection.
                # Never carry it, indices, AVAS targets or MO guesses into a new one.
                if key == 'active_space':
                    if value.keys() == {'approved'}:
                        value = {**prior, **value}
                elif key == 'solver' and (
                        molecular and method in (*CAS_METHODS, 'fci') or switched and domain == 'model_hamiltonian'):
                    if 'options' in value:
                        value['options'] = {**prior.get('options', {}), **value['options']}
                    value = {**prior, **value}
                elif key in ('method', 'system', 'runtime', 'analysis', 'orbital_processing',
                             'density_fitting', 'embedding', 'molecular_dynamics', 'post_cas', 'periodic'):
                    value = {**prior, **value}
            result[key] = value
    return result


def project_task_input(inputs, *requests):
    """Present canonical inputs using the last authored spelling of each field.

    This is a display and persistence boundary. All values come from inputs.
    A shorthand that would turn a disabled feature back on stays nested.
    """
    aliases_by_section, scalars = _task_shorthand()
    result = copy.deepcopy(inputs)
    for section, aliases in aliases_by_section.items():
        owner, key = _owner(result, section)
        if not isinstance(owner, dict) or not isinstance(owner.get(key), dict):
            continue
        nested = owner[key]
        layout = {}
        explicit_switch = False
        for layer in requests:
            source, name = _owner(layer, section)
            if isinstance(source, dict) and name in source:
                entry = source[name]
                if not isinstance(entry, dict):
                    entry = {scalars.get(section): entry}
                explicit_switch |= 'enabled' in entry
                for field in entry:
                    layout.pop(field, None)
            for field, spellings in aliases.items():
                for alias in spellings:
                    if alias in layer:
                        layout[field] = alias
        flat = {field: nested[field] for field in layout if field in nested}
        implied = _implied_switch(section, flat)
        if implied is not None:
            if implied != nested.get('enabled'):
                continue
            if not explicit_switch and 'enabled' not in flat:
                nested.pop('enabled')
        for field in flat:
            result[layout[field]] = nested.pop(field)
        if flat and not nested:
            owner.pop(key)
            if owner is not result and not owner:
                parent, name = _owner(result, section.rpartition('.')[0])
                parent.pop(name)
    for section, field in scalars.items():
        owner, key = _owner(result, section)
        if not isinstance(owner, dict) or not isinstance(owner.get(key), dict) or owner[key].keys() != {field}:
            continue
        for layer in reversed(requests):
            source, name = _owner(layer, section)
            if isinstance(source, dict) and name in source:
                if not isinstance(source[name], dict):
                    owner[key] = owner[key][field]
                break
        else:
            if section in ('method', 'solver'):
                owner[key] = owner[key][field]
    return result
