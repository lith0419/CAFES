from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from ..registry.platform import molecular_method_request_variant, normalize_molecular_method
from ..task_input import inferred_task_type
from ..contracts import (
    BASIS_SET_PATTERN,
    COMMON_XC_FUNCTIONALS,
    REQUEST_HINT_KEYS,
    SUPPORTED_METHODS,
    SUPPORTED_MODEL_SOLVERS,
)


def _extract_first_match(pattern: re.Pattern[str], text: str) -> Optional[str]:
    match = pattern.search(text)
    if not match:
        return None
    return match.group(1).strip().lower()


def _extract_xc_from_text(text: str) -> Optional[str]:
    # Preserve custom PySCF expressions such as "xc pbe,pbe". Words linking
    # the field to its value cannot themselves name the functional.
    explicit_xc = _extract_first_match(
        re.compile(
            r'\bxc\b(?:[ \t]+functional\b)?(?:[ \t]*(?:[=:]|(?:to|is|of|should[ \t]+be)\b))?[ \t]*'
            r'(?!(?:functional|and|or|for|to|is|of|should|with|as)\b)([a-z0-9+*(),/_-]+)\b'
        ),
        text,
    )
    if explicit_xc:
        return explicit_xc
    for xc_name in COMMON_XC_FUNCTIONALS:
        if re.search(r'(?<![a-z0-9]){0}(?![a-z0-9])'.format(re.escape(xc_name)), text):
            return xc_name
    return None


def _normalize_method_name(value: Any) -> str:
    return str(normalize_molecular_method(value, default='hf'))


_COUPLED_CLUSTER = re.compile(
    r'\bccsd(?:\s*\(\s*t\s*\)(?!\w)|[-_ ]?t\b|[ \t]+triples\b|\b)', re.IGNORECASE,
)


def _detect_post_hf_method(source: str) -> Optional[str]:
    # A comparison may name CCSD(T) first and CCSDT later. Preserve any
    # unsupported choice for validation instead of silently dropping it.
    coupled_cluster = None
    for match in _COUPLED_CLUSTER.finditer(source):
        name = match.group()
        method = _normalize_method_name(re.sub(r'\s+', '', name) if '(' in name else name)
        if method not in SUPPORTED_METHODS:
            return method
        coupled_cluster = coupled_cluster or method
    text = source.lower()
    if re.search(r'\bcasscf\b|\bcomplete[- ]active[- ]space[- ]scf\b', text):
        return 'casscf'
    if re.search(r'\bcasci\b|\bcomplete[- ]active[- ]space[- ]ci\b', text):
        return 'casci'
    if re.search(r'\b(?:full[- ]?ci|fullci|fci)\b', text):
        return 'fci'
    if coupled_cluster:
        return coupled_cluster
    if re.search(r'\bmp2\b', text):
        return 'mp2'
    return None


_TARGET_FIRST = re.compile(
    r'\b(?:change|switch)\s+to\s+([^.!?;,\n]+?)\s+from\s+[^.!?;,\n]+',
    re.IGNORECASE,
)
_OLD_CHOICE = re.compile(
    r'\b(?:change|switch|from)\s+(?!to\b)[^.!?;,\n]*?\s+to\b'
    r'|\b(?:replace|swap)\s+[^.!?;,\n]*?\s+(?:with|for)\b'
    r'|\b[a-z0-9_()+/*-]+[ \t]*(?:->|→)',
    re.IGNORECASE,
)
_REJECTED_CHOICE = re.compile(
    r"\b(?:instead\s+of|in\s+place\s+of|rather\s+than|avoid|(?:do\s+not|don['’]t|never)\s+(?:use|choose|run|calculate|compute|include)"
    r"|(?:omit|skip|exclude|without|(?-i:no))(?=\s+ccsd)"
    # Uppercase NO may be the molecule in "use NO with MP2".
    r"|(?:use|choose|run)\s+(?-i:no)"
    r"|not(?!\s+(?:only|change|modify|alter)\b))\s+"
    r"([^.!?;,\n]*?)(?=\b(?:but|use|run|choose|switch|try|calculate)\b|[.!?;,\n]|$)",
    re.IGNORECASE,
)


def method_choices(text: str) -> tuple[str, str]:
    """Keep the intended side of a revision without dropping basis, job or output hints."""
    revised = _TARGET_FIRST.sub(r'\1', text)
    revised = _OLD_CHOICE.sub(' ', revised)
    rejected = _REJECTED_CHOICE.findall(revised)
    return _REJECTED_CHOICE.sub(' ', revised), ' '.join(rejected)


def request_revisions(text: str) -> list[str]:
    """Read explicit corrections like separate turns, newest first."""
    return re.split(
        r'\bactually\b|(?:[.,;]\s*|\bthen\s+)(?=(?:switch|change)\s+to\b)',
        text, flags=re.IGNORECASE,
    )[::-1]


def _method_hint(source: str) -> tuple[Optional[str], Optional[str], str]:
    """Select the latest method revision, keeping unrelated hints from the whole request."""
    for revision in request_revisions(source):
        preferred, _ = method_choices(revision)
        text = preferred.lower()
        method = _detect_post_hf_method(preferred)
        xc = _extract_xc_from_text(text)
        if not method:
            if re.search(r'\b(?:hf|rhf|uhf|hartree-fock|hartree fock)\b', text):
                method = 'hf'
            elif xc or re.search(r'\bdft\b', text):
                method = 'dft'
        if method:
            return method, xc, text
    return None, None, method_choices(source)[0].lower()


def unsupported_coupled_cluster_request(text: str) -> Optional[str]:
    """Check the user's intended method before a planner can substitute another."""
    if not _COUPLED_CLUSTER.search(text):
        return None
    for revision in request_revisions(text):
        preferred, rejected = method_choices(revision)
        method = _detect_post_hf_method(preferred)
        if method:
            return method if method not in SUPPORTED_METHODS else None
        if _COUPLED_CLUSTER.search(rejected) or parse_user_request(revision).get('method'):
            break
    return None


def _extract_basis_from_text(text: str) -> Optional[str]:
    explicit_basis = _extract_first_match(
        re.compile(r'\bbasis\s*(?:=|:)?\s*([a-z0-9+*(),_-]+)(?![a-z0-9])'),
        text,
    )
    if explicit_basis:
        return explicit_basis
    match = BASIS_SET_PATTERN.search(text)
    if not match:
        return None
    return match.group(1).lower()


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    start = text.find('{')
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:idx + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _extract_key_value_block(text: str) -> Dict[str, Any]:
    parsed = {}
    for line in text.splitlines():
        if ':' not in line:
            continue
        key, value = line.split(':', 1)
        key = key.strip().lower()
        value = value.strip()
        value = value.split('#', 1)[0].strip()
        if not value:
            continue
        if key == 'periodic_band_path_special_points':
            try:
                decoded_points = json.loads(value)
            except json.JSONDecodeError:
                continue
            if isinstance(decoded_points, dict):
                parsed[key] = decoded_points
        elif key in (
            'atom',
            'basis',
            'method',
            'job',
            'xc',
            'unit',
            'task_type',
            'solver',
            'model_hamiltonian_input_file',
            'periodic_structure_format',
            'periodic_structure_text',
            'periodic_basis',
            'periodic_pseudo',
            'kmesh',
            'kpoint_scheme',
            'kpoint_shift',
            'periodic_precision',
            'periodic_ke_cutoff',
            'periodic_fft_mesh',
            'periodic_density_fitting_method',
            'periodic_density_fitting_auxbasis',
            'periodic_exxdiv',
            'periodic_smearing_method',
            'periodic_smearing_sigma',
            'periodic_smearing_fix_spin',
            'periodic_band_path_mode',
            'periodic_band_path',
            'localization_method',
            'auxbasis',
            'df_auxbasis',
            'density_fitting_auxbasis',
            'active_space_method',
            'selection_method',
            'nelecas',
            'active_orbitals',
            'orbital_indices',
            'occupation_window',
            'avas_targets',
            'avas_minimal_basis',
            'molecular_dynamics',
        ):
            parsed[key] = value
        elif key in (
            'charge', 'spin', 'max_cycle', 'grid_level', 'diis_space',
            'verbose', 'ncas', 'periodic_band_path_npoints',
        ):
            try:
                parsed[key] = int(value)
            except ValueError:
                continue
        elif key in ('symmetry', 'orbital_processing', 'use_natural_orbitals', 'density_fitting', 'density_fit', 'df', 'active_space', 'active_space_approved'):
            parsed[key] = value.lower() in ('1', 'true', 'yes', 'on')
        elif key in (
            'conv_tol',
            'conv_tol_grad',
            'energy_window',
            'avas_threshold',
            'periodic_band_path_reference_distance',
            'periodic_band_path_symprec',
        ):
            try:
                parsed[key] = float(value)
            except ValueError:
                continue
        elif key == 'outputs':
            parsed[key] = [item.strip() for item in value.split(',') if item.strip()]
    return parsed


def parse_user_request(user_request: str) -> Dict[str, Any]:
    parsed = _extract_json_object(user_request)
    request_hints = []
    parsed_from_json = parsed is not None

    if parsed is None:
        parsed = _extract_key_value_block(user_request)

    if parsed_from_json:
        for key in REQUEST_HINT_KEYS:
            value = parsed.get(key)
            if isinstance(value, str):
                normalized_value = value.strip()
                if normalized_value and normalized_value not in request_hints:
                    request_hints.append(normalized_value)
        lower_source = request_hints
    else:
        lower_source = [user_request]
    source = '\n'.join(lower_source)
    lower = source.lower()

    if 'task_type' not in parsed:
        domain = inferred_task_type(parsed, parsed)
        if domain == 'model_hamiltonian' or parsed.get('model_hamiltonian_input_file') is not None:
            parsed['task_type'] = 'model_hamiltonian'
        elif domain == 'periodic' or 'periodic_structure_text' in parsed:
            parsed['task_type'] = 'periodic'
        elif re.search(r'\b(?:model hamiltonian|hubbard model|hubbard-model)\b', lower):
            parsed['task_type'] = 'model_hamiltonian'
        elif re.search(r'\b(?:periodic|crystal|solid-state|solid state|poscar|cif|k-point|k point)\b', lower):
            parsed['task_type'] = 'periodic'

    detected_method, detected_xc, method_text = _method_hint(source)
    method_fields = parsed['method'] if isinstance(parsed.get('method'), dict) else {}
    if detected_xc and 'xc' not in parsed and 'xc' not in method_fields:
        parsed['xc'] = detected_xc

    system = parsed['system'] if isinstance(parsed.get('system'), dict) else {}
    if 'basis' not in parsed and 'basis' not in system:
        detected_basis = _extract_basis_from_text(lower)
        if detected_basis:
            parsed['basis'] = detected_basis

    if 'method' not in parsed:
        if detected_method:
            parsed['method'] = detected_method
        elif parsed.get('xc'):
            parsed['method'] = 'dft'
    elif isinstance(parsed.get('method'), str):
        explicit_method = parsed['method'].strip().lower()
        variant = molecular_method_request_variant(explicit_method)
        if variant:
            parsed.update(variant)
        else:
            parsed['method'] = _normalize_method_name(parsed['method'])

    if parsed.get('method') == 'hf' and 'restricted' not in parsed:
        if re.search(r'\buhf\b', method_text):
            parsed.update(molecular_method_request_variant('uhf'))
        elif re.search(r'\brhf\b', method_text):
            parsed.update(molecular_method_request_variant('rhf'))

    if parsed.get('task_type') == 'model_hamiltonian' and 'solver' not in parsed:
        method_as_solver = _normalize_method_name(parsed.get('method'))
        if method_as_solver in SUPPORTED_MODEL_SOLVERS:
            parsed['solver'] = method_as_solver

    if 'localization_method' not in parsed:
        if re.search(r'\bboys\b', lower):
            parsed['localization_method'] = 'boys'
            parsed['orbital_processing'] = True
        elif re.search(r'\b(?:pipek[- ]?mezey|pm)\b', lower):
            parsed['localization_method'] = 'pipek_mezey'
            parsed['orbital_processing'] = True

    if not any(key in parsed for key in ('density_fitting', 'density_fit', 'df')):
        if re.search(r'\bdensity[- ]?fitting\b|\bdf\b', lower):
            parsed['density_fitting'] = True

    if 'active_space' not in parsed and re.search(r'\b(?:active space|active-space|casci|casscf)\b', method_text):
        parsed['active_space'] = True

    if 'job' not in parsed:
        if re.search(
            r'\b(?:molecular[- ]?dynamics|bomd|md|nve)\b',
            lower,
        ):
            parsed['job'] = 'molecular_dynamics'
        else:
            parsed['job'] = 'single_point'

    if 'outputs' not in parsed:
        outputs = []
        if parsed.get('job') == 'molecular_dynamics':
            outputs.append('trajectory')
        if 'homo' in lower or 'lumo' in lower:
            outputs.append('homo_lumo')
        if 'dipole' in lower:
            outputs.append('dipole')
        if 'energy' in lower or 'single point' in lower or 'single-point' in lower:
            outputs.append('energy')
        if outputs:
            parsed['outputs'] = sorted(set(outputs))

    return parsed
