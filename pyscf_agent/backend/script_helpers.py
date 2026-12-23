from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, TypedDict

from .correlation.scoring import molecular_diagnostic_thresholds


def _compose_raw_stdout(raw_scf_output: str, analysis_text: str = '') -> str:
    sections = []
    if raw_scf_output:
        sections.append(raw_scf_output)
    if analysis_text:
        if sections and not sections[-1].endswith('\n'):
            sections[-1] += '\n'
        sections.append('[analysis_text]\n{0}'.format(analysis_text))
    return ''.join(sections)


class _FrontierPair(TypedDict):
    homo: float | None
    lumo: float | None
    gap: float | None


class SpinChannel(_FrontierPair, total=False):
    homo_indices: list[int]
    lumo_indices: list[int]
    homo_degeneracy: int
    lumo_degeneracy: int


class FrontierOrbitals(TypedDict):
    spin_channels: dict[str, SpinChannel]
    selected_channel: str | None
    gap_policy: str


def _frontier_orbitals(mo_energy: Any, mo_occ: Any, *, tolerance: Optional[float] = None) -> FrontierOrbitals:
    """Choose an intact SCF frontier pair for display and correlation screening.

    Use the smallest available same-spin gap, with alpha first on ties.
    Keep partial channels visible without borrowing an edge from another spin.
    """
    energies = _safe_to_list(mo_energy) or []
    occupations = _safe_to_list(mo_occ) or []
    channels: Iterable[tuple[str, Sequence[float], Sequence[float]]]
    if energies and isinstance(energies[0], list):
        channels = zip(('alpha', 'beta'), energies, occupations)
    else:
        channels = [('restricted', energies, occupations)]
    epsilon = molecular_diagnostic_thresholds()['frontier_occupation_epsilon']
    summaries: dict[str, SpinChannel] = {}
    for spin, values, occs in channels:
        occupied: list[tuple[float, int]] = []
        virtual: list[tuple[float, int]] = []
        for index, (value, occ) in enumerate(zip(values, occs)):
            if value is not None and occ is not None:
                group = occupied if float(occ) > epsilon else virtual
                group.append((float(value), index))
        if not (occupied or virtual):
            continue
        homo = max(occupied)[0] if occupied else None
        lumo = min(virtual)[0] if virtual else None
        summary: SpinChannel = {
            'homo': homo, 'lumo': lumo,
            'gap': None if homo is None or lumo is None else lumo - homo,
        }
        if tolerance is not None:
            summary['homo_indices'] = [i for e, i in sorted(occupied) if homo is not None and abs(e - homo) <= tolerance]
            summary['lumo_indices'] = [i for e, i in sorted(virtual) if lumo is not None and abs(e - lumo) <= tolerance]
            summary['homo_degeneracy'] = len(summary['homo_indices'])
            summary['lumo_degeneracy'] = len(summary['lumo_indices'])
        summaries[spin] = summary

    def gap_order(spin: str) -> float:
        gap = summaries[spin]['gap']
        return gap if gap is not None else float('inf')

    selected = min(summaries, key=gap_order, default=None)
    return {
        'spin_channels': summaries,
        'selected_channel': selected,
        'gap_policy': 'minimum_available_same_spin',
    }


def _extract_homo_lumo(mo_energy: Any, mo_occ: Any) -> Tuple[Optional[float], Optional[float]]:
    frontier = _frontier_orbitals(mo_energy, mo_occ)
    selected = frontier['selected_channel']
    if selected is None:
        return None, None
    edges = frontier['spin_channels'][selected]
    return edges['homo'], edges['lumo']


def _safe_to_list(value: Any) -> Any:
    if hasattr(value, 'tolist'):
        return _safe_to_list(value.tolist())
    if isinstance(value, dict):
        return {key: _safe_to_list(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_to_list(item) for item in value]
    return value


def _collect_result_payload(
    mf: Any,
    mol: Any,
    energy: float,
    outputs: Sequence[str],
    raw_scf_output: str,
    analysis_text: str = '',
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        'converged': bool(mf.converged),
        'energy': float(energy),
        'raw_scf_output': raw_scf_output,
    }

    if 'homo_lumo' in outputs:
        mo_occ = mf.mo_occ
        mo_energy = mf.mo_energy
        frontier = _frontier_orbitals(mo_energy, mo_occ)
        result['frontier_orbitals'] = frontier
        selected = frontier['selected_channel']
        if selected is not None:
            result.update(frontier['spin_channels'][selected])
        result['mo_energy'] = _safe_to_list(mo_energy)
        result['mo_occ'] = _safe_to_list(mo_occ)

    if 'dipole' in outputs:
        dm = mf.make_rdm1()
        result['dipole'] = _safe_to_list(mf.dip_moment(mol, dm))
        result['dipole_source'] = 'scf_reference_1rdm'

    if analysis_text:
        result['analysis_text'] = analysis_text

    result['raw_stdout'] = _compose_raw_stdout(raw_scf_output, analysis_text)
    return result


def _format_script_output(result: Dict[str, Any]) -> str:
    raw_output = result.get('raw_scf_output', '') or ''
    structured_result = dict(result)
    structured_result.pop('raw_stdout', None)
    structured_result.pop('raw_scf_output', None)
    structured_result.pop('analysis_text', None)

    sections = []
    if raw_output:
        sections.append(raw_output if raw_output.endswith('\n') else raw_output + '\n')
        sections.append('\n=== Structured Result ===\n')
    sections.append(json.dumps(structured_result, indent=2, allow_nan=False))
    return ''.join(sections)


__all__ = ['_collect_result_payload', '_compose_raw_stdout', '_extract_homo_lumo', '_format_script_output', '_safe_to_list']


def solver_converged(solver: Any) -> bool:
    """Require every requested root; PySCF reports one flag or one per root."""
    import numpy as np  # pylint: disable=import-outside-toplevel

    return bool(np.all(getattr(solver, 'converged', True)))
