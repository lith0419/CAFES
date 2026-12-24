from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any, Dict, List

from ..input_validation import reject_unknown_fields
from ..lifecycle import ensure_lifecycle, transition_lifecycle

from ..contracts import (
    DEFAULT_ANALYSIS,
    REQUEST_HINT_KEYS,
    SUPPORTED_ANALYSIS,
    SUPPORTED_JOBS,
    SUPPORTED_METHODS,
    SUPPORTED_MODEL_SOLVERS,
    SUPPORTED_TASK_TYPES,
    SolverSpec,
    TaskSpec,
    resolve_model_solver,
    task_spec_from_dict,
    task_spec_to_dict,
)
from .model_hamiltonian.solver import (
    load_model_spec_from_file,
    normalize_solver_name,
    normalize_model_spec,
    validate_model_hamiltonian_spec,
)
from .periodic.solver import periodic_solver_error, validate_periodic_settings
from .state import (
    _append_errors_to_state,
    _append_validation_issue,
    append_log,
    append_message,
)
from ..registry.platform import default_registry, periodic_solver_capability, task_input_fields
from ..task_input import canonical_task_input, inferred_task_type
from .request_parser import (
    _extract_basis_from_text as _extract_basis_from_text,
    _extract_first_match as _extract_first_match,
    _extract_json_object as _extract_json_object,
    _extract_key_value_block as _extract_key_value_block,
    _extract_xc_from_text as _extract_xc_from_text,
    parse_user_request,
)
from .system_input import resolve_geometry, validate_atom_format
from .validation import (
    MOLECULAR_MD_PROFILES,
    _validate_basis_format,
    _validate_embedding_spec,
    _validate_initial_state_spec,
    _validate_model_outputs,
    _validate_model_solver_spec,
    _validate_molecular_dynamics_spec,
    _validate_runtime,
    _validate_strong_correlation_spec,
    _validate_total_spin_scope,
    _validate_xc_format,
)
from ..pyscf_i18n import join_items, t


def intent_parser(state: Dict[str, Any]) -> Dict[str, Any]:
    state = copy.deepcopy(state)
    parsed = parse_user_request(state['user_request'])
    if state.get('task_spec') is None:
        state['task_spec'] = parsed
    else:
        merged = copy.deepcopy(state['task_spec'])
        merged.update(parsed)
        state['task_spec'] = merged
    append_log(state, 'info', 'workflow.intent_parsed', {
        'keys': sorted(state['task_spec'].keys()),
    })
    append_message(state, role='system', kind='intent', content=t('intent_parsed'), metadata={
        'task_spec': copy.deepcopy(state['task_spec']),
    })
    return state


def task_spec_from_partial(raw_spec: Dict[str, Any], *, applied_defaults=None) -> TaskSpec:
    """Resolve shared input aliases, then apply TaskSpec validation and defaults."""
    if not isinstance(raw_spec, dict):
        raise ValueError('task_spec must be an object')
    reject_unknown_fields(raw_spec, task_input_fields(), 'task_spec')
    inputs = canonical_task_input(raw_spec, check_conflicts=True)
    # Request metadata is accepted by the intent parser but is not part of TaskSpec.
    for key in ('schema', 'request_summary', *REQUEST_HINT_KEYS):
        inputs.pop(key, None)

    inputs['task_type'] = inferred_task_type(raw_spec, inputs)
    for section in ('method', 'solver'):
        entry = inputs.get(section)
        if isinstance(entry, dict) and 'name' in entry:
            if entry['name'] is not None and not isinstance(entry['name'], str):
                raise ValueError(f'task_spec.{section}.name must be a string')
            if not (entry['name'] or '').strip():
                entry.pop('name')
    task_spec = task_spec_from_dict(inputs, strict=True)
    if (applied_defaults is not None and task_spec.task_type == 'periodic'
            and not (inputs.get('periodic') or {}).get('density_fitting_method')):
        solver = periodic_solver_capability(task_spec.solver.name)
        if solver and solver.metadata.get('required_density_fitting_method'):
            applied_defaults.append({
                'field': 'periodic.density_fitting_method', 'value': task_spec.periodic.density_fitting_method,
                'reason': f'required_by_periodic_{solver.id}',
            })
    task_spec.system.atom, task_spec.system.unit = resolve_geometry(inputs)
    if task_spec.model_hamiltonian.input_file:
        task_spec.model_hamiltonian.input_file = task_spec.model_hamiltonian.input_file.strip()
    if 'outputs' not in inputs.get('analysis', {}):
        task_spec.analysis.outputs = _default_outputs(task_spec.task_type)

    return task_spec


def _default_outputs(task_type: str) -> List[str]:
    """Outputs of a request that names none; each task type has its own quantities."""
    return {
        'periodic': ['energy', 'band_gap', 'fermi_energy'],
        'model_hamiltonian': ['energy'],
    }.get(task_type, list(DEFAULT_ANALYSIS))


def spec_builder(state: Dict[str, Any]) -> Dict[str, Any]:
    state = copy.deepcopy(state)
    raw_spec = state.get('task_spec') or {}
    try:
        state['applied_defaults'] = []
        task_spec = task_spec_from_partial(raw_spec, applied_defaults=state['applied_defaults'])
    except (TypeError, ValueError) as exc:
        error = {'stage': 'validation', 'code': 'invalid_task_input', 'message': str(exc)}
        state.setdefault('errors', []).append(error)
        state['validation_errors'] = [str(exc)]
        state['lifecycle'] = transition_lifecycle(
            ensure_lifecycle(state.get('lifecycle'), 'task', entity_id=state.get('run_id')),
            'validation_failed', details={'error_count': 1},
        )
        return state
    if task_spec.task_type == 'model_hamiltonian' and task_spec.model_hamiltonian.input_file:
        # Builder output is the canonical source for mutable model Hamiltonians.
        # Inline specs may be stale UI state from an earlier preparation.
        try:
            task_spec.model_hamiltonian.spec = normalize_model_spec(
                load_model_spec_from_file(task_spec.model_hamiltonian.input_file)
            )
            # A file takes precedence over stale inline metadata. An options-only
            # solver does not override the name in the selected file.
            task_spec.solver = SolverSpec(**resolve_model_solver(
                task_spec.model_hamiltonian.spec.get('solver'), asdict(task_spec.solver),
            ))
        except Exception as exc:
            task_spec.model_hamiltonian.spec = {
                '_load_error': str(exc),
            }
    if (
        task_spec.task_type == 'model_hamiltonian'
        and isinstance(task_spec.model_hamiltonian.spec, dict)
        and '_load_error' not in task_spec.model_hamiltonian.spec
    ):
        task_spec.solver.name = normalize_solver_name(task_spec.solver.name)
        task_spec.model_hamiltonian.spec['solver'] = task_spec.solver.name
    state['task_spec'] = task_spec_to_dict(task_spec)
    append_log(state, 'info', 'workflow.spec_built', {
        'task_type': task_spec.task_type,
        'has_atom': bool(task_spec.system.atom),
        'basis': task_spec.system.basis,
        'charge': task_spec.system.charge,
        'spin': task_spec.system.spin,
        'symmetry': task_spec.system.symmetry,
        'method': task_spec.method.name,
        'restricted': task_spec.method.restricted,
        'xc': task_spec.method.xc,
        'job': task_spec.job.name,
        'outputs': list(task_spec.analysis.outputs),
        'max_cycle': task_spec.runtime.max_cycle,
        'conv_tol': task_spec.runtime.conv_tol,
        'verbose': task_spec.runtime.verbose,
        'scf_algorithm': task_spec.runtime.scf_algorithm,
        'solver': task_spec.solver.name,
        'has_model_hamiltonian': bool(task_spec.model_hamiltonian.spec),
        'model_hamiltonian_input_file': task_spec.model_hamiltonian.input_file,
        'periodic_structure_format': task_spec.periodic.structure_format,
        'periodic_basis': task_spec.periodic.basis,
        'periodic_pseudo': task_spec.periodic.pseudo,
        'periodic_kmesh': list(task_spec.periodic.kmesh),
        'periodic_kpoint_scheme': task_spec.periodic.kpoint_scheme,
        'periodic_kpoint_shift': list(task_spec.periodic.kpoint_shift),
        'periodic_precision': task_spec.periodic.precision,
        'periodic_ke_cutoff': task_spec.periodic.ke_cutoff,
        'periodic_fft_mesh': list(task_spec.periodic.fft_mesh) if task_spec.periodic.fft_mesh else None,
        'periodic_density_fitting_method': task_spec.periodic.density_fitting_method,
        'periodic_exxdiv': task_spec.periodic.exxdiv,
        'periodic_smearing_method': task_spec.periodic.smearing_method,
        'periodic_smearing_sigma': task_spec.periodic.smearing_sigma,
        'periodic_band_path_mode': task_spec.periodic.band_path_mode,
        'periodic_band_path': task_spec.periodic.band_path,
        'periodic_band_path_special_points': task_spec.periodic.band_path_special_points,
        'periodic_band_path_npoints': task_spec.periodic.band_path_npoints,
        'periodic_band_path_reference_distance': task_spec.periodic.band_path_reference_distance,
        'periodic_band_path_symprec': task_spec.periodic.band_path_symprec,
        'orbital_processing': task_spec.orbital_processing.enabled,
        'localization_method': task_spec.orbital_processing.localization_method,
        'active_space': task_spec.active_space.enabled,
        'ncas': task_spec.active_space.ncas,
        'nelecas': task_spec.active_space.nelecas,
    })
    return state


def spec_validator(state: Dict[str, Any]) -> Dict[str, Any]:
    state = copy.deepcopy(state)
    if any(error.get('code') == 'invalid_task_input' for error in state.get('errors', [])):
        return state
    task_spec = task_spec_from_dict(state['task_spec'])
    errors: List[Dict[str, Any]] = []
    validation_errors: List[str] = []
    questions: List[str] = []
    applied_defaults = list(state.get('applied_defaults') or [])

    for embedding_error in _validate_embedding_spec(task_spec):
        errors.append(embedding_error)
        validation_errors.append(embedding_error['message'])

    if task_spec.task_type not in SUPPORTED_TASK_TYPES:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'unsupported_task_type',
            'Unsupported task type: {0}'.format(task_spec.task_type),
            details={'task_type': task_spec.task_type},
        )

    # Model and periodic validation both return before the molecular checks.
    if task_spec.task_type != 'molecular':
        for spin_error in _validate_total_spin_scope(task_spec):
            errors.append(spin_error)
            validation_errors.append(spin_error['message'])

    if task_spec.task_type == 'model_hamiltonian':
        task_spec.solver.name = normalize_solver_name(task_spec.solver.name)
        if (
            task_spec.method.name not in ('hf', task_spec.solver.name)
            and task_spec.method.name not in SUPPORTED_MODEL_SOLVERS
        ):
            _append_validation_issue(
                errors, validation_errors, questions, 'unsupported_method',
                f'Unsupported Model Hamiltonian method: {task_spec.method.name}. '
                f'Supported solvers: {", ".join(SUPPORTED_MODEL_SOLVERS)}.',
                details={'method': task_spec.method.name},
            )
        elif task_spec.method.name not in ('hf', task_spec.solver.name) and task_spec.solver.name in SUPPORTED_MODEL_SOLVERS:
            _append_validation_issue(
                errors, validation_errors, questions, 'conflicting_model_solver',
                f'Conflicting model method {task_spec.method.name} and solver {task_spec.solver.name}. '
                'Specify one model solver.',
                details={'method': task_spec.method.name, 'solver': task_spec.solver.name},
            )
        model_spec = task_spec.model_hamiltonian.spec or {}
        if model_spec.get('_load_error'):
            _append_validation_issue(
                errors,
                validation_errors,
                questions,
                'model_hamiltonian_load_failed',
                'Failed to load Model Hamiltonian input: {0}'.format(model_spec['_load_error']),
                details={'input_file': task_spec.model_hamiltonian.input_file},
            )
        elif not model_spec:
            _append_validation_issue(
                errors,
                validation_errors,
                questions,
                'missing_model_hamiltonian',
                'Missing Model Hamiltonian spec or input file.',
                question='Please provide a Model Hamiltonian JSON spec or a builder-generated PySCF input file.',
            )
        if task_spec.solver.name not in SUPPORTED_MODEL_SOLVERS:
            _append_validation_issue(
                errors,
                validation_errors,
                questions,
                'unsupported_model_solver',
                f'Unsupported Model Hamiltonian solver: {task_spec.solver.name}. '
                f'Supported solvers: {", ".join(SUPPORTED_MODEL_SOLVERS)}.',
                details={'solver': task_spec.solver.name},
            )
        if model_spec and not model_spec.get('_load_error'):
            # An inline model gets the same defaults and checks as one from a file.
            model_spec = normalize_model_spec(model_spec)
            for message in validate_model_hamiltonian_spec(
                model_spec, solver_name=task_spec.solver.name, restricted=task_spec.method.restricted,
            ):
                _append_validation_issue(
                    errors,
                    validation_errors,
                    questions,
                    'invalid_model_hamiltonian',
                    message,
                )
            for option_error in (
                *_validate_runtime(task_spec),
                *_validate_model_outputs(task_spec),
                *_validate_model_solver_spec(task_spec, model_spec),
            ):
                errors.append(option_error)
                validation_errors.append(option_error['message'])
            task_spec.model_hamiltonian.spec = model_spec
        state['task_spec'] = task_spec_to_dict(task_spec)
        state['applied_defaults'] = copy.deepcopy(applied_defaults)
        state['errors'] = [
            error for error in state.get('errors', [])
            if error.get('stage') != 'validation'
        ]
        _append_errors_to_state(state, errors)
        state['validation_errors'] = validation_errors
        state['clarification_questions'] = [
            question for index, question in enumerate(questions)
            if question not in questions[:index]
        ]
        append_log(state, 'info', 'workflow.spec_validated', {
            'valid': not validation_errors,
            'error_count': len(validation_errors),
            'question_count': len(state['clarification_questions']),
            'applied_defaults': applied_defaults,
            'task_type': task_spec.task_type,
        })
        return state

    if task_spec.task_type == 'periodic':
        if task_spec.method.restricted is None:
            task_spec.method.restricted = task_spec.system.spin == 0
            applied_defaults.append({
                'field': 'method.restricted',
                'value': task_spec.method.restricted,
                'reason': 'inferred_from_spin',
            })
        if task_spec.method.name == 'dft' and task_spec.method.xc:
            task_spec.method.xc = str(task_spec.method.xc).strip().lower()
        solver_error = periodic_solver_error(task_spec)
        if solver_error:
            _append_validation_issue(
                errors, validation_errors, questions, 'unsupported_periodic_solver',
                solver_error, details={'solver': task_spec.solver.name},
            )
        for message in validate_periodic_settings(task_spec):
            _append_validation_issue(
                errors,
                validation_errors,
                questions,
                'invalid_periodic_task',
                message,
            )
        for runtime_error in _validate_runtime(task_spec):
            errors.append(runtime_error)
            validation_errors.append(runtime_error['message'])
        state['task_spec'] = task_spec_to_dict(task_spec)
        state['applied_defaults'] = copy.deepcopy(applied_defaults)
        state['errors'] = [
            error for error in state.get('errors', [])
            if error.get('stage') != 'validation'
        ]
        _append_errors_to_state(state, errors)
        state['validation_errors'] = validation_errors
        state['clarification_questions'] = []
        append_log(state, 'info', 'workflow.spec_validated', {
            'valid': not validation_errors,
            'error_count': len(validation_errors),
            'question_count': 0,
            'applied_defaults': applied_defaults,
            'task_type': task_spec.task_type,
        })
        return state

    if not task_spec.system.atom:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'missing_atom',
            t('validation_missing_atom'),
            question=t('question_missing_atom'),
        )
    if not task_spec.system.basis:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'missing_basis',
            t('validation_missing_basis'),
            question=t('question_missing_basis'),
        )

    atom_error = validate_atom_format(task_spec.system.atom)
    if atom_error is not None:
        errors.append(atom_error)
        validation_errors.append(atom_error['message'])
        questions.append(t('question_atom_format'))

    basis_error = _validate_basis_format(task_spec.system.basis)
    if basis_error is not None:
        errors.append(basis_error)
        validation_errors.append(basis_error['message'])
        questions.append(t('question_basis_format'))

    # CAS solvers have their own method-specific validation. Check explicit
    # choices on reference tasks and active-space probes before execution.
    choices = [
        ('active_space.target_method', task_spec.active_space.target_method, 'molecular.method'),
        ('active_space.target_solver', task_spec.active_space.target_solver, 'molecular.active_space_solver'),
    ]
    if task_spec.method.name not in ('casci', 'casscf'):
        choices.append(('solver', task_spec.solver.name, 'molecular.active_space_solver'))
    for field, name, namespace in choices:
        if name and not default_registry().capability_is_allowed(name, namespace=namespace):
            _append_validation_issue(
                errors, validation_errors, questions, 'unsupported_' + field.rsplit('.', 1)[-1],
                f'Unsupported {field}: {name}. Supported names: ' +
                ', '.join(c.id for c in default_registry().capabilities(namespace=namespace, backend_allowed=True)),
                details={field: name},
            )

    if task_spec.method.name not in SUPPORTED_METHODS:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'unsupported_method',
            t('validation_unsupported_method', method=task_spec.method.name, supported_methods=', '.join(SUPPORTED_METHODS)),
            question=t('question_unsupported_method'),
            details={'method': task_spec.method.name},
        )
    if task_spec.method.name == 'dft' and not task_spec.method.xc:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'missing_xc',
            t('validation_missing_xc'),
            question=t('question_missing_xc'),
        )

    xc_error = _validate_xc_format(task_spec.method.xc)
    if xc_error is not None:
        errors.append(xc_error)
        validation_errors.append(xc_error['message'])
        questions.append(t('question_xc_format'))

    if task_spec.job.name not in SUPPORTED_JOBS:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'unsupported_job',
            t('validation_unsupported_job', job=task_spec.job.name, supported_jobs=', '.join(SUPPORTED_JOBS)),
            details={'job': task_spec.job.name},
        )

    if task_spec.method.restricted is None:
        if task_spec.method.name in ('casci', 'casscf'):
            task_spec.method.restricted = True
            default_reason = 'spin_adapted_cas_default'
        else:
            task_spec.method.restricted = (task_spec.system.spin == 0)
            default_reason = 'inferred_from_spin'
        applied_defaults.append({
            'field': 'method.restricted',
            'value': task_spec.method.restricted,
            'reason': default_reason,
        })

    md_profile = MOLECULAR_MD_PROFILES.get(task_spec.molecular_dynamics.profile)
    if task_spec.job.name == 'molecular_dynamics' and md_profile is not None:
        for field_name, default_value in md_profile['runtime'].items():
            if getattr(task_spec.runtime, field_name) is None:
                setattr(task_spec.runtime, field_name, default_value)
                applied_defaults.append({
                    'field': 'runtime.{0}'.format(field_name),
                    'value': default_value,
                    'reason': 'qh9_molecular_dynamics_default',
                })
        if task_spec.analysis.outputs == list(DEFAULT_ANALYSIS):
            task_spec.analysis.outputs = ['trajectory']
            applied_defaults.append({
                'field': 'analysis.outputs',
                'value': ['trajectory'],
                'reason': 'molecular_dynamics_output_default',
            })

    normalized_outputs = []
    for output in task_spec.analysis.outputs:
        if output not in normalized_outputs:
            normalized_outputs.append(output)

    if not normalized_outputs:
        normalized_outputs = _default_outputs(task_spec.task_type)
        applied_defaults.append({
            'field': 'analysis.outputs',
            'value': list(normalized_outputs),
            'reason': 'default_outputs_applied',
        })

    unsupported_outputs = [
        output for output in normalized_outputs
        if output not in SUPPORTED_ANALYSIS
    ]
    if unsupported_outputs:
        _append_validation_issue(
            errors,
            validation_errors,
            questions,
            'unsupported_analysis_outputs',
            t('validation_unsupported_outputs', unsupported_outputs=', '.join(unsupported_outputs)),
            question=t('question_supported_outputs', outputs=join_items(SUPPORTED_ANALYSIS)),
            details={'unsupported_outputs': list(unsupported_outputs)},
        )

    task_spec.analysis.outputs = [
        output for output in normalized_outputs
        if output in SUPPORTED_ANALYSIS
    ]

    runtime_errors = _validate_runtime(task_spec)
    for runtime_error in runtime_errors:
        errors.append(runtime_error)
        validation_errors.append(runtime_error['message'])
        if runtime_error.get('code') == 'restricted_open_shell':
            questions.append(t('question_restricted_open_shell'))

    from .ccsd_labels import validate_ccsd_labels_request
    try:
        validate_ccsd_labels_request(task_spec)
    except ValueError as exc:
        _append_validation_issue(errors, validation_errors, questions,
                                 'invalid_ccsd_labels_request', str(exc))

    molecular_dynamics_errors = _validate_molecular_dynamics_spec(task_spec)
    for molecular_dynamics_error in molecular_dynamics_errors:
        errors.append(molecular_dynamics_error)
        validation_errors.append(molecular_dynamics_error['message'])

    initial_state_errors = _validate_initial_state_spec(task_spec)
    for initial_state_error in initial_state_errors:
        errors.append(initial_state_error)
        validation_errors.append(initial_state_error['message'])

    strong_correlation_errors = _validate_strong_correlation_spec(task_spec)
    for strong_correlation_error in strong_correlation_errors:
        errors.append(strong_correlation_error)
        validation_errors.append(strong_correlation_error['message'])
        if strong_correlation_error.get('code') in ('missing_active_space_ncas', 'missing_active_space_nelecas', 'active_space_not_approved'):
            questions.append('Please provide an approved active space with ncas and nelecas before running CASCI/CASSCF.')

    state['task_spec'] = task_spec_to_dict(task_spec)
    deduplicated_questions = []
    for question in questions:
        if question not in deduplicated_questions:
            deduplicated_questions.append(question)

    state['applied_defaults'] = copy.deepcopy(applied_defaults)
    state['errors'] = [
        error for error in state.get('errors', [])
        if error.get('stage') != 'validation'
    ]
    _append_errors_to_state(state, errors)
    state['validation_errors'] = validation_errors
    state['clarification_questions'] = deduplicated_questions
    lifecycle = ensure_lifecycle(
        state.get('lifecycle'),
        'task',
        entity_id=state.get('run_id'),
    )
    state['lifecycle'] = transition_lifecycle(
        lifecycle,
        'validation_failed' if validation_errors else 'validation_passed',
        details={
            'error_count': len(validation_errors),
            'question_count': len(deduplicated_questions),
        },
    )

    append_log(state, 'info', 'workflow.spec_validated', {
        'valid': not validation_errors,
        'error_count': len(validation_errors),
        'question_count': len(deduplicated_questions),
        'applied_defaults': applied_defaults,
    })
    return state
