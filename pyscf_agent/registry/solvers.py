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
