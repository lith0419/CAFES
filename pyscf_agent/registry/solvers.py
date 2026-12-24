"""Typed solver capabilities for planning, recovery and resource estimates."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from .platform import default_registry


SolverDomain = Literal['molecular', 'model_hamiltonian', 'impurity']
_NAMESPACES: dict[SolverDomain, str] = {
    'molecular': 'molecular.active_space_solver',
    'model_hamiltonian': 'model_hamiltonian.solver',
    'impurity': 'embedding.impurity_solver',
}


# These options request states or a starting point. All others tune one solver.
_ORBITAL_RESTART = frozenset({
    'orbital_restart_manifest', 'orbital_restart_provenance',
    'restart_geometry_policy', 'restart_min_active_overlap',
})
_PORTABLE_OPTIONS = _ORBITAL_RESTART | {'nroots', 'state_average_weights'}


@dataclass(frozen=True)
class SolverPolicy:
    name: str
    label: str
    providers: tuple[str, ...]
    supports_sc_nevpt2: bool
    orbital_ordering: tuple[str, ...]
    adaptive_method: str
    adaptive_options_field: str
    adaptive_defaults: Mapping[str, Any]
    adaptive_outputs: tuple[str, ...]

    @property
    def uses_block2(self) -> bool:
        return 'provider.block2' in self.providers

    def routed_options(
        self, explicit: Mapping[str, Any], adaptive: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Keep explicitly supplied options ahead of stage settings and solver defaults."""
        options = explicit or adaptive.get(self.adaptive_options_field) or {}
        return deepcopy({**self.adaptive_defaults, **options})


def solver_policy(name: object, domain: SolverDomain = 'molecular') -> SolverPolicy | None:
    """Resolve aliases only in the requested domain. Unknown names stay unresolved."""
    entry = default_registry().capability(name, namespace=_NAMESPACES[domain])
    if entry is None or not entry.backend_allowed:
        return None
    metadata = entry.metadata
    route = metadata.get('adaptive_routing', {})
    return SolverPolicy(
        name=entry.id,
        label=metadata.get('short_label', entry.label),
        providers=tuple(entry.required_provider_ids),
        supports_sc_nevpt2='sc_nevpt2' in metadata.get('post_cas', ()),
        orbital_ordering=tuple(metadata.get('orbital_ordering', ())),
        adaptive_method=route.get('method', ''),
        adaptive_options_field=route.get('options_field', ''),
        adaptive_defaults=deepcopy(route.get('defaults', {})),
        adaptive_outputs=tuple(route.get('outputs', ())),
    )


def accepted_solver_options(
    name: object, domain: SolverDomain = 'molecular', method: str = 'casscf',
) -> frozenset[str] | None:
    """Name the options a solver reads for one method. None means an unknown solver."""
    policy = solver_policy(name, domain)
    if policy is None:
        return None
    if policy.uses_block2:
        from ..providers.block2.config import block2_option_names

        names: frozenset[str] = block2_option_names()
        return names
    registry = default_registry()
    if domain != 'molecular':
        entry = registry.capability(policy.name, namespace=_NAMESPACES[domain])
        return frozenset(entry.metadata.get('solver_options', ()))
    capability = registry.capability(method, namespace='molecular.method')
    states = frozenset(capability.metadata['state_targets']['options'])
    if method == 'fci':
        return states
    entry = registry.capability(policy.name, namespace=_NAMESPACES[domain])
    return states | frozenset(entry.metadata.get('solver_options', ()))


def switch_solver(
    prior: Mapping[str, Any], name: str, *, domain: SolverDomain = 'molecular',
    method: str = 'casscf', prior_method: str = 'casscf',
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Give inherited settings to another solver or method, returning what it cannot use.

    Every stage that replaces a solver uses this rule. Only options of the
    prior solver are dropped. A misspelled one stays for validation to report.
    Settings supplied with the new solver are merged by the caller.
    """
    options = deepcopy(dict(prior.get('options') or {}))
    source, target = solver_policy(prior.get('name'), domain), solver_policy(name, domain)
    dropped = {}
    if source and target:
        known = accepted_solver_options(source.name, domain, prior_method) or frozenset()
        accepted = accepted_solver_options(target.name, domain, method) or frozenset()
        # CASCI can reuse an MPS. Only CASSCF reads the orbital checkpoint.
        # A joint checkpoint cannot supply its projection settings on its own.
        if domain == 'molecular' and (
            (prior_method == 'casscf' and method != 'casscf')
            or (source.name != target.name and not options.get('orbital_restart_manifest'))
        ):
            accepted -= _ORBITAL_RESTART
        for key in known.intersection(options):
            if key not in accepted or (source.name != target.name and key not in _PORTABLE_OPTIONS):
                dropped[key] = options.pop(key)
    solver: dict[str, Any] = {'name': name}
    if options:
        solver['options'] = options
    return solver, dropped


def automatic_cas_solver(*, large: bool) -> str:
    """Automatic routing requires one registered default for the requested size."""
    role = 'large' if large else 'standard'
    candidates = [
        entry.id
        for entry in default_registry().capabilities(
            namespace=_NAMESPACES['molecular'], backend_allowed=True, planner_allowed=True,
        )
        if entry.metadata.get('adaptive_routing', {}).get('default_for') == role
    ]
    if len(candidates) != 1:
        raise ValueError(f'Expected one automatic solver for {role} active spaces, found {candidates}.')
    return str(candidates[0])
