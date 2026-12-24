from __future__ import annotations

import copy
import re
from dataclasses import asdict
from typing import Any, Dict, Iterator, List, Optional, Sequence

from ..registry.platform import (
    DEFAULT_ANALYSIS,
    SUPPORTED_ANALYSIS,
    SUPPORTED_AUXBASIS_SETS,
    SUPPORTED_JOBS,
    SUPPORTED_METHODS,
    normalize_molecular_method,
    unsupported_active_space_solver_message,
)
from ..registry import default_registry
from ..contracts import BASIS_SET_PATTERN, MolecularDynamicsSpec, materialize_block2_state_average_weights
from ..backend.active_space_probe import build_molecular_active_space_probe_request
from ..backend.request_parser import method_choices, parse_user_request, request_revisions
from .approvals import build_active_space_approval, same_approved_selection
from .constants import HttpPost, PreparedRequest, SUPPORTED_REQUEST_FIELDS, LLM_RESPONSE_JSON_SCHEMA
from ..input_validation import integer, reject_unknown_fields
from .llm import _call_llm, get_llm_cache_scope, llm_request_builder_is_configured
from .modifications import (
    _collect_proposed_changes,
    _has_modification_intent,
    _rewrite_modification_questions,
)
from .structure import (
    _build_structure_approval,
)
from .utils import (
    _append_unique,
    _assistant_message,
    _compact_request_payload,
    _filter_questions_for_auto_fields,
    _json_request_text,
    _normalize_messages,
    _normalize_missing_fields,
    _normalize_string,
    _normalize_string_list,
    _precision_expectation,
    _record_default,
    _request_context_text,
    _seed_from_task_spec,
)
from ..pyscf_i18n import join_items, require_english, t


def _coerce_supported_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    reject_unknown_fields(payload, LLM_RESPONSE_JSON_SCHEMA['schema']['properties'], 'prepared request')
    normalized = {
        key: copy.deepcopy(payload[key]) for key in SUPPORTED_REQUEST_FIELDS
        if key in payload and payload[key] is not None
    }
    if 'method' in normalized:
        normalized['method'] = _normalize_method_name(normalized['method']) or normalized['method']
    if 'solver' in normalized:
        solver = _normalize_solver_payload(normalized['solver'])
        if solver is not None:
            normalized['solver'] = solver
    return normalized


def _normalize_method_name(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        value = value.get('name')
    return normalize_molecular_method(value)


def _user_revisions(messages: List[Dict[str, str]]) -> Iterator[str]:
    """Read explicit corrections like separate turns, newest first."""
    for message in reversed(messages):
        if message['role'] == 'user':
            yield from request_revisions(message['content'])


def _requested_method_settings(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    for text in _user_revisions(messages):
        preferred, rejected = method_choices(text)
        parsed = parse_user_request(text)
        requested = _normalize_method_name(parsed.get('method'))
        if requested and requested not in SUPPORTED_METHODS:
            return {'method': requested}
        comparison = re.search(r'\b(?:compare|comparison|both)\b', preferred, re.IGNORECASE)
        separator = r'\b(?:or|versus|vs|and|with|to)\b|,' if comparison else r'\b(?:or|versus|vs)\b'
        alternatives = re.split(separator, preferred, flags=re.IGNORECASE)
        if len(alternatives) > 1:
            candidates = [parse_user_request(part) for part in alternatives]
            choices = [item for item in candidates if item.get('method')]
            if len({(item['method'], item.get('restricted')) for item in choices}) > 1:
                return {'clarify': 'method'}
            if len({item['xc'] for item in choices if item.get('xc')}) > 1:
                return {'clarify': 'xc'}
        # A rejection without a replacement must not reactivate an earlier
        # choice or the default functional/reference of the same method.
        if rejected:
            omitted = parse_user_request(rejected)
            if omitted.get('xc') and parsed.get('method') in (None, 'dft') and not parsed.get('xc'):
                return {'clarify': 'xc'}
            if omitted.get('method') and not parsed.get('method'):
                return {'clarify': 'method'}
            if 'restricted' in omitted and parsed.get('method') == 'hf' and 'restricted' not in parsed:
                return {'clarify': 'method'}
        if _normalize_string(parsed.get('method')):
            return parsed
    return {}


def _basis_revision_question(messages: List[Dict[str, str]], basis: Optional[str]) -> Optional[str]:
    """Check named basis replacements without interpreting the model's own summary."""
    actual = (basis or '').lower().replace(',', '')
    for text in _user_revisions(messages):
        # Parenthetical commas in 6-31G(d,p) do not separate clauses.
        normalized = BASIS_SET_PATTERN.sub(lambda m: m[1].replace(',', ''), text.lower())
        preferred, rejected = method_choices(normalized)
        targets = {
            match.group(1) for match in BASIS_SET_PATTERN.finditer(preferred)
            if not preferred.startswith('-', match.end())  # Exclude cc-pVDZ-JKFIT and similar auxiliary bases.
        }
        if len(targets) > 1:
            return 'Which basis set should this calculation use? A Study can compare multiple basis sets.'
        if (targets and actual not in targets) or (actual and rejected.strip() == actual):
            return 'Please confirm the requested basis set for this calculation.'
        if targets:
            break
    return None


def _solver_correction(text: str) -> Optional[str]:
    """Only an unambiguous registered name can replace an invalid seed solver."""
    preferred, _ = method_choices(request_revisions(text)[0])
    matches = {
        entry.local_id for entry in default_registry().entries_for(namespace='molecular.active_space_solver')
        if entry.contract.backend_allowed and any(
            re.search(rf'(?<!\w){re.escape(name)}(?!\w)', preferred, re.IGNORECASE)
            for name in (entry.local_id, *entry.aliases)
        )
    }
    return next(iter(matches)) if len(matches) == 1 else None


def _required_field_questions(
    structured_request: Dict[str, Any],
    requested_method_settings: Dict[str, Any],
) -> Dict[str, str]:
    questions = {
        field: t(question)
        for field, question in (('atom', 'question_missing_atom'), ('basis', 'question_missing_basis'))
        if not _normalize_string(structured_request.get(field))
    }
    method = _normalize_method_name(structured_request.get('method'))
    if method and method not in SUPPORTED_METHODS:
        questions['method'] = t(
            'validation_unsupported_method', method=method, supported_methods=', '.join(SUPPORTED_METHODS),
        )
    if method in ('casci', 'casscf'):
        solver = _normalize_solver_payload(structured_request.get('solver'))
        if solver and not default_registry().capability_is_allowed(
            solver['name'], namespace='molecular.active_space_solver',
        ):
            questions['solver'] = unsupported_active_space_solver_message(solver['name'])
        elif requested_method_settings.get('active_space_solver') and (
            not solver or solver['name'] != requested_method_settings['active_space_solver']
        ):
            questions['solver'] = 'Please confirm the requested active-space solver.'
    requested_method = _normalize_method_name(requested_method_settings.get('method'))
    requested_reference = requested_method_settings.get('restricted')
    requested_xc = _normalize_string(requested_method_settings.get('xc'))
    method_mismatch = requested_method and method != requested_method
    reference_mismatch = requested_method == 'hf' and isinstance(requested_reference, bool) and (
        structured_request.get('restricted') is not requested_reference
    )
    if requested_method_settings.get('clarify') == 'xc':
        questions['xc'] = t('question_missing_xc')
    elif requested_method_settings.get('clarify') == 'method' or method_mismatch or reference_mismatch:
        questions['method'] = t('prepare_confirm_method')
    elif requested_method == 'dft' and requested_xc:
        actual_xc = _normalize_string(structured_request.get('xc')) or ''
        if actual_xc.lower() != requested_xc.lower():
            questions['xc'] = t('question_missing_xc')
    return questions


def _normalize_solver_payload(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    payload = value if isinstance(value, dict) else {'name': value}
    reject_unknown_fields(payload, ('name', 'options'), 'solver')
    raw_name = payload.get('name')
    if raw_name is not None and not isinstance(raw_name, str):
        raise ValueError('solver.name must be a string')
    name = _normalize_string(raw_name) or 'fci'
    canonical = default_registry().canonical_capability_id(name, namespace='molecular.active_space_solver')
    normalized = {'name': canonical or name}
    if payload.get('options') is not None:
        if not isinstance(payload['options'], dict):
            raise ValueError('solver.options must be an object')
        normalized['options'] = copy.deepcopy(payload['options'])
    return normalized


def _matching_active_space_contract_in_seed(
    task_spec_seed: Dict[str, Any],
    structured_request: Dict[str, Any],
) -> bool:
    active_space = task_spec_seed.get('active_space')
    if not isinstance(active_space, dict):
        return False
    seed_method = _normalize_method_name(task_spec_seed.get('method'))
    request_method = _normalize_method_name(structured_request.get('method'))
    return bool(
        seed_method == request_method
        and active_space.get('ncas') is not None
        and active_space.get('nelecas') is not None
    )


def _prepare_active_space_requests(
    structured_request: Dict[str, Any],
    context_text: str,
    *,
    contract_from_seed: bool = False,
) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Keep the requested CAS task separate from its active-space probe."""
    request = copy.deepcopy(structured_request)
    method = _normalize_method_name(request.get('method'))
    if method not in ('casci', 'casscf'):
        return request, None

    request['method'] = method
    solver = _normalize_solver_payload(request.get('solver')) or {'name': 'fci'}
    if method == 'casscf':
        solver['options'] = materialize_block2_state_average_weights(
            solver.get('name'),
            solver.get('options'),
        )
    active_space = copy.deepcopy(request.get('active_space')) if isinstance(request.get('active_space'), dict) else {}
    explicit_cas_size = bool(re.search(r'\bcas\s*\(\s*\d+\s*[,/]\s*\d+\s*\)', context_text, re.IGNORECASE))
    explicit_contract = contract_from_seed or explicit_cas_size
    if not contract_from_seed:
        active_space['approved'] = False
    selection_method = str(active_space.get('selection_method') or '').strip().lower()
    avas_ready = selection_method != 'avas' or bool(active_space.get('avas_targets'))
    has_active_space_contract = bool(
        active_space.get('ncas') is not None
        and active_space.get('nelecas') is not None
        and avas_ready
    )
    if has_active_space_contract and explicit_contract:
        request['solver'] = solver
        request['active_space'] = active_space
        return request, None

    final_active_space = copy.deepcopy(active_space)
    final_active_space.setdefault('enabled', True)
    final_active_space.setdefault('selection_method', 'manual')
    final_active_space['approved'] = False
    for field in ('target_method', 'target_solver', 'target_solver_options'):
        final_active_space.pop(field, None)
    request['active_space'] = final_active_space
    request['solver'] = solver
    request.pop('xc', None)

    probe_request = build_molecular_active_space_probe_request(
        request,
        strategy='auto',
        target_method=method,
        target_solver=solver['name'],
        target_solver_options=solver.get('options') or {},
        selection_method=selection_method,
    )['request']
    return request, probe_request


def _prepared_request_payload(
    structured_request: Dict[str, Any],
    probe_request: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    execution_request = probe_request or structured_request
    return {
        'request_text': _json_request_text(structured_request),
        'execution_request_text': _json_request_text(execution_request),
        'probe_request': copy.deepcopy(probe_request),
    }


def _apply_safe_defaults(
    task_spec_seed: Dict[str, Any],
    structured_request: Dict[str, Any],
    messages: List[Dict[str, str]],
    request_text: Optional[str],
    llm_payload: Dict[str, Any],
    requested_method_settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    next_structured_request = copy.deepcopy(structured_request)
    applied_defaults: List[Dict[str, Any]] = []
    generated_fields: List[str] = []
    context_text = _request_context_text(messages, request_text, llm_payload, task_spec_seed)
    if requested_method_settings is None:
        requested_method_settings = _requested_method_settings(messages)
    raw_method = _normalize_method_name(llm_payload.get('method'))
    raw_job = _normalize_string(llm_payload.get('job'))

    if not next_structured_request.get('job') and not raw_job:
        next_structured_request['job'] = 'single_point'
        _record_default(applied_defaults, 'job', 'single_point', 'default_single_point')

    is_molecular_dynamics = (
        next_structured_request.get('job') or raw_job
    ) == 'molecular_dynamics'
    profile_name = (next_structured_request.get('molecular_dynamics') or {}).get('profile')
    profile = default_registry().capability(
        'molecular_dynamics', namespace='molecular.job',
    ).metadata['profiles'].get(profile_name)
    if is_molecular_dynamics and profile is not None:
        qh9_defaults = {**{key: value for key, value in profile.items() if key != 'runtime'}, **profile['runtime']}
        for field_name, default_value in qh9_defaults.items():
            if next_structured_request.get(field_name) is None:
                next_structured_request[field_name] = default_value
                _record_default(
                    applied_defaults,
                    field_name,
                    default_value,
                    'qh9_molecular_dynamics_default',
                )
        molecular_dynamics = copy.deepcopy(
            next_structured_request.get('molecular_dynamics')
            if isinstance(next_structured_request.get('molecular_dynamics'), dict)
            else {}
        )
        molecular_dynamics_defaults = asdict(MolecularDynamicsSpec(profile=profile_name))
        for field_name, default_value in molecular_dynamics_defaults.items():
            if molecular_dynamics.get(field_name) is None:
                molecular_dynamics[field_name] = default_value
                _record_default(
                    applied_defaults,
                    'molecular_dynamics.{0}'.format(field_name),
                    default_value,
                    'qh9_molecular_dynamics_default',
                )
        next_structured_request['molecular_dynamics'] = molecular_dynamics

    outputs = _normalize_string_list(next_structured_request.get('outputs'))
    if not outputs:
        default_outputs = ['trajectory'] if is_molecular_dynamics else list(DEFAULT_ANALYSIS)
        next_structured_request['outputs'] = default_outputs
        _record_default(
            applied_defaults,
            'outputs',
            default_outputs,
            'molecular_dynamics_output_default' if is_molecular_dynamics else 'default_analysis_outputs',
        )

    if not (next_structured_request.get('method') or raw_method or requested_method_settings):
        next_structured_request['method'] = 'dft' if next_structured_request.get('xc') else 'hf'
        _record_default(applied_defaults, 'method', next_structured_request['method'], 'default_method')

    if next_structured_request.get('method') == 'dft' and not (
        next_structured_request.get('xc') or requested_method_settings.get('xc') or requested_method_settings.get('clarify')
    ):
        next_structured_request['xc'] = 'b3lyp'
        _record_default(applied_defaults, 'xc', 'b3lyp', 'default_dft_functional')

    if 'unit' not in next_structured_request:
        next_structured_request['unit'] = 'Angstrom'
        _record_default(applied_defaults, 'unit', 'Angstrom', 'default_unit')

    if 'charge' not in next_structured_request:
        next_structured_request['charge'] = 0
        _record_default(applied_defaults, 'charge', 0, 'default_charge')

    if 'spin' not in next_structured_request:
        next_structured_request['spin'] = 0
        _record_default(applied_defaults, 'spin', 0, 'default_spin')

    for field in ('charge', 'spin'):
        next_structured_request[field] = integer(next_structured_request[field], field)

    if 'restricted' not in next_structured_request:
        if next_structured_request.get('method') in ('casci', 'casscf'):
            restricted = True
        else:
            restricted = next_structured_request.get('spin', 0) == 0
        next_structured_request['restricted'] = restricted
        _record_default(applied_defaults, 'restricted', restricted, 'inferred_from_spin')

    if 'symmetry' not in next_structured_request:
        next_structured_request['symmetry'] = False
        _record_default(applied_defaults, 'symmetry', False, 'default_symmetry')

    if 'max_cycle' not in next_structured_request:
        next_structured_request['max_cycle'] = 50
        _record_default(applied_defaults, 'max_cycle', 50, 'default_max_cycle')

    if 'conv_tol' not in next_structured_request:
        next_structured_request['conv_tol'] = 1e-8
        _record_default(applied_defaults, 'conv_tol', 1e-8, 'default_conv_tol')

    if 'verbose' not in next_structured_request:
        next_structured_request['verbose'] = 4
        _record_default(applied_defaults, 'verbose', 4, 'default_verbose')

    auto_fields = [item['field'] for item in applied_defaults]
    return {
        'structured_request': _compact_request_payload(next_structured_request),
        'applied_defaults': applied_defaults,
        'generated_fields': generated_fields,
        'auto_fields': auto_fields,
        'precision_note': _precision_expectation(next_structured_request, applied_defaults, generated_fields),
        'context_text': context_text,
        'requested_method_settings': requested_method_settings,
    }


def _merge_request_summary(task_spec_seed: Dict[str, Any], llm_payload: Dict[str, Any], request_text: Optional[str]) -> Optional[str]:
    llm_summary = _normalize_string(llm_payload.get('request_summary'))
    if llm_summary:
        return llm_summary
    seed_summary = _normalize_string(task_spec_seed.get('request_summary'))
    if seed_summary:
        return seed_summary
    return request_text


def _build_consistency_feedback(task_spec_seed: Dict[str, Any], llm_payload: Dict[str, Any]) -> Dict[str, List[str]]:
    missing_fields = _normalize_missing_fields(llm_payload.get('missing_fields'))
    clarification_questions = _normalize_string_list(llm_payload.get('clarification_questions'))

    raw_job = _normalize_string(llm_payload.get('job'))
    if raw_job and raw_job not in SUPPORTED_JOBS:
        _append_unique(missing_fields, 'job')
        _append_unique(
            clarification_questions,
            t('prepare_supported_job'),
        )

    raw_outputs = _normalize_string_list(llm_payload.get('outputs'))
    unsupported_outputs = [output for output in raw_outputs if output not in SUPPORTED_ANALYSIS]
    if unsupported_outputs:
        _append_unique(missing_fields, 'outputs')
        _append_unique(
            clarification_questions,
            t(
                'prepare_supported_outputs',
                unsupported_outputs=join_items(unsupported_outputs),
                supported_outputs=join_items(SUPPORTED_ANALYSIS),
            ),
        )

    normalized_method = _normalize_method_name(llm_payload.get('method'))
    raw_xc = _normalize_string(llm_payload.get('xc'))
    if normalized_method == 'dft' and not raw_xc and not _normalize_string(task_spec_seed.get('xc')):
        _append_unique(missing_fields, 'xc')
        _append_unique(
            clarification_questions,
            t('prepare_missing_xc'),
        )

    density_fitting = llm_payload.get('density_fitting')
    if isinstance(density_fitting, dict):
        raw_auxbasis = _normalize_string(density_fitting.get('auxbasis'))
        if raw_auxbasis and raw_auxbasis not in SUPPORTED_AUXBASIS_SETS:
            _append_unique(missing_fields, 'density_fitting.auxbasis')
            _append_unique(
                clarification_questions,
                'Choose a supported density-fitting auxiliary basis, or leave it blank for PySCF auto-selection.',
            )

    return {
        'missing_fields': missing_fields,
        'clarification_questions': clarification_questions,
    }


def _merge_structured_request(
    task_spec_seed: Dict[str, Any],
    llm_payload: Dict[str, Any],
    request_text: Optional[str],
    messages: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    structured_request = copy.deepcopy(task_spec_seed)
    structured_request.update(_coerce_supported_payload(llm_payload))
    if structured_request.get('method') != 'dft':
        structured_request.pop('xc', None)
    request_summary = _merge_request_summary(task_spec_seed, llm_payload, request_text)
    if request_summary:
        structured_request['request_summary'] = request_summary
    normalized_request = _normalize_string(structured_request.get('request')) or request_text
    if normalized_request:
        structured_request['request'] = normalized_request
    return _compact_request_payload(structured_request)


def build_prepared_request(
    messages: Optional[Sequence[Any]],
    *,
    task_spec: Optional[Dict[str, Any]] = None,
    request: Optional[str] = None,
    locale: str = 'en',
    http_post: Optional[HttpPost] = None,
) -> PreparedRequest:
    require_english(locale)
    llm_cache_scope = get_llm_cache_scope()
    normalized_messages = _normalize_messages(messages)
    normalized_request = _normalize_string(request)
    if normalized_request and (
        not normalized_messages
        or normalized_messages[-1]['role'] != 'user'
        or normalized_messages[-1]['content'] != normalized_request
    ):
        normalized_messages.append({'role': 'user', 'content': normalized_request})

    task_spec_seed = _seed_from_task_spec(task_spec)
    seed_method = _normalize_method_name(task_spec_seed.get('method'))
    # Only a current correction may replace an unsupported seed choice.
    # An older message can describe a different calculation.
    invalid_solver = (
        seed_method in ('casci', 'casscf') and 'solver' in task_spec_seed
        and 'solver' in _required_field_questions(task_spec_seed, {})
    )
    method_messages = normalized_messages
    if invalid_solver or (seed_method and seed_method not in SUPPORTED_METHODS):
        method_messages = [item for item in normalized_messages if item['role'] == 'user'][-1:]
    requested_method_settings = _requested_method_settings(method_messages)
    requested_method = _normalize_method_name(requested_method_settings.get('method'))
    if invalid_solver and method_messages:
        text = method_messages[-1]['content']
        correction = _solver_correction(text)
        if correction and (not requested_method or (requested_method == 'fci' and 'solver' in text.lower())):
            requested_method_settings['method'] = requested_method = seed_method
        if requested_method and requested_method not in ('casci', 'casscf'):
            task_spec_seed.pop('solver')
            invalid_solver = False
        elif correction:
            requested_method_settings['active_space_solver'] = correction
            invalid_solver = False
    chosen_method = requested_method or seed_method
    if not normalized_messages or invalid_solver or (chosen_method and chosen_method not in SUPPORTED_METHODS):
        if requested_method:
            task_spec_seed['method'] = requested_method
        if task_spec_seed:
            required_questions = _required_field_questions(task_spec_seed, {})
            if required_questions:
                return {
                    'status': 'needs_clarification',
                    'source': 'user_input' if normalized_messages else 'structured_seed',
                    'llm_cache_scope': llm_cache_scope,
                    'request_text': '',
                    'execution_request_text': '',
                    'structured_request': task_spec_seed,
                    'approved_structured_request': task_spec_seed,
                    'clarification_questions': list(required_questions.values()),
                    'missing_fields': list(required_questions),
                    'messages': normalized_messages + [_assistant_message('\n'.join(required_questions.values()))],
                }
            task_spec_seed, probe_request = _prepare_active_space_requests(
                task_spec_seed,
                '',
                contract_from_seed=True,
            )
            approval = None if probe_request is not None else build_active_space_approval(task_spec_seed)
            return {
                'status': 'awaiting_approval' if approval is not None else 'ready',
                'source': 'structured_seed',
                'llm_cache_scope': llm_cache_scope,
                **_prepared_request_payload(task_spec_seed, probe_request),
                'structured_request': task_spec_seed,
                'approved_structured_request': (
                    approval['safe_structured_request'] if approval is not None else task_spec_seed
                ),
                'clarification_questions': [],
                'missing_fields': [],
                'approval': approval,
                'messages': (
                    [_assistant_message(approval['system_message'])] if approval is not None else []
                ),
            }
        return {
            'status': 'needs_clarification',
            'source': 'empty_input',
            'llm_cache_scope': llm_cache_scope,
            'request_text': '',
            'structured_request': {},
            'clarification_questions': [t('prepare_empty_input')],
            'missing_fields': ['atom', 'basis'],
            'messages': [_assistant_message(t('prepare_empty_input'))],
        }

    if not llm_request_builder_is_configured():
        return {
            'status': 'unavailable',
            'source': 'llm_unavailable',
            'llm_cache_scope': llm_cache_scope,
            'request_text': '',
            'structured_request': task_spec_seed,
            'execution_request_text': '',
            'clarification_questions': [],
            'missing_fields': [],
            'messages': normalized_messages + [_assistant_message(t('prepare_unavailable'))],
            'error': 'LLM request builder is not configured; the natural-language request was not applied',
        }

    llm_payload = _call_llm(normalized_messages, task_spec_seed, http_post=http_post)
    llm_cache_scope = get_llm_cache_scope()
    structured_request = _merge_structured_request(task_spec_seed, llm_payload, normalized_request, normalized_messages)
    proposed_changes = _collect_proposed_changes(task_spec_seed, structured_request)
    default_resolution = _apply_safe_defaults(
        task_spec_seed, structured_request, normalized_messages, normalized_request, llm_payload,
        requested_method_settings=requested_method_settings,
    )
    structured_request = default_resolution['structured_request']
    required_questions = _required_field_questions(
        structured_request, default_resolution['requested_method_settings'],
    )
    if 'basis' not in required_questions:
        question = _basis_revision_question(normalized_messages, _normalize_string(structured_request.get('basis')))
        if question:
            required_questions['basis'] = question
    probe_request = None
    if not required_questions:
        # Only the user approves an active space. A draft can keep that approval, not grant one.
        if isinstance(structured_request.get('active_space'), dict):
            structured_request['active_space']['approved'] = same_approved_selection(structured_request, task_spec_seed)
        structured_request, probe_request = _prepare_active_space_requests(
            structured_request,
            default_resolution['context_text'],
            contract_from_seed=_matching_active_space_contract_in_seed(task_spec_seed, structured_request),
        )
    consistency_feedback = _build_consistency_feedback(task_spec_seed, llm_payload)
    clarification_questions = consistency_feedback['clarification_questions']
    missing_fields = consistency_feedback['missing_fields']
    filtered_feedback = _filter_questions_for_auto_fields(
        clarification_questions,
        missing_fields,
        default_resolution['auto_fields'],
    )
    clarification_questions = filtered_feedback['clarification_questions']
    missing_fields = filtered_feedback['missing_fields']
    fields_with_questions = set(missing_fields) if len(clarification_questions) >= len(missing_fields) else set()
    for field, question in required_questions.items():
        _append_unique(missing_fields, field)
        if field not in fields_with_questions:
            _append_unique(clarification_questions, question)
    clarification_questions = _rewrite_modification_questions(
        clarification_questions,
        proposed_changes,
        modification_intent=_has_modification_intent(normalized_messages, normalized_request, llm_payload),
    )
    structure_approval = _build_structure_approval(
        task_spec_seed,
        structured_request,
        llm_payload,
        normalized_messages,
        normalized_request,
        missing_fields,
        clarification_questions,
    )
    active_space_approval = None if required_questions or probe_request is not None else build_active_space_approval(structured_request)
    if structure_approval is not None and active_space_approval is not None:
        structure_approval['next_approval'] = active_space_approval
    approval = structure_approval or active_space_approval

    safe_structured_request = structured_request
    if approval is not None:
        safe_structured_request = approval['safe_structured_request']

    if approval is not None:
        approval['probe_request'] = copy.deepcopy(probe_request)
        assistant_content = approval['system_message']
        return {
            'status': 'awaiting_approval',
            'source': 'llm',
            'llm_cache_scope': llm_cache_scope,
            **_prepared_request_payload(structured_request, probe_request),
            'structured_request': structured_request,
            'approved_structured_request': safe_structured_request,
            'applied_defaults': default_resolution['applied_defaults'],
            'generated_fields': default_resolution['generated_fields'],
            'precision_note': default_resolution['precision_note'],
            'clarification_questions': approval['remaining_clarification_questions'],
            'missing_fields': approval['remaining_missing_fields'],
            'approval': approval,
            'messages': normalized_messages + [_assistant_message(assistant_content)],
        }

    if clarification_questions or missing_fields:
        assistant_content = '\n'.join(clarification_questions) if clarification_questions else t('prepare_needs_more_info')
        return {
            'status': 'needs_clarification',
            'source': 'llm',
            'llm_cache_scope': llm_cache_scope,
            'request_text': '',
            'execution_request_text': '',
            'probe_request': copy.deepcopy(probe_request),
            'structured_request': structured_request,
            'approved_structured_request': safe_structured_request,
            'applied_defaults': default_resolution['applied_defaults'],
            'generated_fields': default_resolution['generated_fields'],
            'precision_note': default_resolution['precision_note'],
            'clarification_questions': clarification_questions,
            'missing_fields': missing_fields,
            'messages': normalized_messages + [_assistant_message(assistant_content)],
        }

    return {
        'status': 'ready',
        'source': 'llm',
        'llm_cache_scope': llm_cache_scope,
        **_prepared_request_payload(structured_request, probe_request),
        'structured_request': structured_request,
        'approved_structured_request': safe_structured_request,
        'applied_defaults': default_resolution['applied_defaults'],
        'generated_fields': default_resolution['generated_fields'],
        'precision_note': default_resolution['precision_note'],
        'clarification_questions': [],
        'missing_fields': [],
        'messages': normalized_messages,
    }
