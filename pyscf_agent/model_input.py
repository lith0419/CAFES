"""Model conventions shared by public task contracts and backend validation."""
from typing import Any


def normalize_model_representation(value: Any) -> str:
    name = str(value or 'finite_cluster').strip().lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'finite': 'finite_cluster',
        'cluster': 'finite_cluster',
        'real_space': 'finite_cluster',
        'periodic_bloch': 'bloch',
        'bloch_lattice': 'bloch',
        'k_space': 'bloch',
        'reciprocal_space': 'bloch',
    }
    return aliases.get(name, name)


def default_model_solver(representation: Any) -> str:
    return 'tight_binding' if normalize_model_representation(representation) == 'bloch' else 'fci'


def auxiliary_model_reference(solver: str) -> bool:
    """These solvers compute the HF baseline separately from the many-body energy."""
    return solver in ('fci', 'block2_dmrg')
