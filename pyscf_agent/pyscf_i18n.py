"""English messages for calculation requests, validation, and results."""

from __future__ import annotations

from typing import Any, Dict, Iterable


LOCALE_ERROR = "Only English (locale 'en') is supported."
MESSAGES: Dict[str, str] = {
    'intent_parsed': 'Parsed user request',
    'question_missing_atom': 'Please provide the molecular structure, for example "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"',
    'question_missing_basis': 'Please provide a basis set, for example sto-3g, 6-31g, or cc-pvdz',
    'question_atom_format': 'Please describe each atom as "Element x y z", separated by semicolons or new lines',
    'question_basis_format': 'Please check that the basis-set name contains only letters, numbers, and common symbols, for example def2-svp or 6-31g*',
    'question_unsupported_method': 'Supported methods are HF, DFT, MP2, CCSD, CCSD(T), and Full CI. Please set method=hf/dft/mp2/ccsd/ccsd_t/fci',
    'question_missing_xc': 'Please provide a DFT xc functional, for example b3lyp or pbe',
    'question_xc_format': 'Please check the xc functional name, for example b3lyp, pbe0, or cam-b3lyp',
    'question_supported_outputs': 'Only the following analysis outputs are currently supported: {outputs}',
    'question_restricted_open_shell': 'For open-shell systems, set restricted=false or change spin to 0',
    'validation_missing_atom': 'Missing molecular geometry in system.atom.',
    'validation_missing_basis': 'Missing basis set in system.basis.',
    'validation_invalid_atom_type': 'The task was blocked because the atom coordinates must be specified as strings like "C 1.3950 0.0000 0.0000" and not as Python list/tuple values. Please resubmit the atom block in that flat text format, separated by semicolons or new lines.',
    'validation_invalid_atom_string': 'system.atom must be a non-empty string.',
    'validation_invalid_atom_empty': 'system.atom must contain at least one atom entry.',
    'validation_invalid_atom_entry': 'system.atom entries must look like "Element x y z".',
    'validation_invalid_atom_numeric': 'system.atom coordinates must be numeric.',
    'validation_invalid_basis_format': 'system.basis must be a non-empty string.',
    'validation_invalid_basis_chars': 'system.basis contains unsupported characters.',
    'validation_unsupported_method': 'Unsupported method "{method}". Supported methods: {supported_methods}.',
    'validation_missing_xc': 'DFT calculations require an xc functional.',
    'validation_invalid_xc_format': 'method.xc must be a non-empty string when provided.',
    'validation_invalid_xc_chars': 'method.xc contains unsupported characters.',
    'validation_unsupported_job': 'Unsupported job "{job}". Supported jobs: {supported_jobs}.',
    'validation_unsupported_outputs': 'Unsupported analysis outputs: {unsupported_outputs}.',
    'validation_invalid_spin': 'system.spin must be greater than or equal to 0.',
    'validation_invalid_max_cycle': 'runtime.max_cycle must be a positive integer.',
    'validation_invalid_conv_tol': 'runtime.conv_tol must be a positive number when provided.',
    'validation_invalid_verbose': 'runtime.verbose must be greater than or equal to 0.',
    'validation_restricted_open_shell': 'Restricted calculations currently require system.spin == 0.',
    'summary_blocked_prefix': 'Task was not executed: {details}',
    'summary_blocked_invalid': 'Task was not executed: input validation failed',
    'summary_failed': 'Task failed: {message}',
    'summary_failed_unknown': 'An unknown error occurred during execution',
    'summary_unconverged_intro': 'The task finished but SCF did not converge. The following results are for reference only',
    'summary_solver_unconverged_intro': 'The task finished but {solver} did not meet its convergence criteria. The following results are for reference only',
    'summary_current_energy': 'Current energy={value:.12f} Ha',
    'summary_total_energy': 'Total energy={value:.12f} Ha',
    'summary_homo_lumo_gap': 'HOMO={homo:.6f} Ha, LUMO={lumo:.6f} Ha, gap={gap:.6f} Ha',
    'summary_dipole': 'Dipole (Debye)=[{value}]',
    'summary_unknown_status': 'Unknown task status: {status}',
    'summary_scf_converged': 'SCF converged={value}',
    'yes': 'yes',
    'no': 'no',
    'summary_success_default': 'Task completed successfully',
    'summary_separator': '; ',
    'retry_message': 'The task will be retried with conservative parameters',
    'prepare_empty_input': 'Please provide the calculation goal, or fill in basic information such as structure and basis set first.',
    'prepare_unavailable': 'LLM is not configured, so natural-language-only request preparation is unavailable.',
    'prepare_needs_more_info': 'More information is required before execution.',
    'prepare_confirm_method': 'Please confirm the calculation method for this request.',
    'prepare_approval_system_message': 'I drafted an editable structure for you first. Please review constraints such as molecular identity, charge, and spin. After confirmation, I will write it into the execution request and continue the calculation.',
    'prepare_active_space_approval_system_message': 'The {method} request contains an unapproved CAS({nelecas}e, {ncas}o) active space. Review its orbitals, electron count, and solver settings before execution.',
    'prepare_active_space_confirm_label': 'Approve Active Space',
    'prepare_confirm_label': 'Confirm and continue',
    'prepare_cancel_label': 'Cancel',
    'prepare_modification_review': 'I will not apply these changes automatically yet. Proposed changes: {changes}. If you agree, I will continue with them; otherwise, tell me what to keep or change.',
    'prepare_supported_method': 'Supported methods are hf, dft, mp2, ccsd, ccsd_t, and fci. Which one do you want to use?',
    'prepare_supported_job': 'Supported jobs are single_point and molecular_dynamics. Please choose one of them.',
    'prepare_supported_outputs': 'You requested unsupported analysis outputs: {unsupported_outputs}. Currently supported outputs are {supported_outputs}. Please confirm which outputs to keep.',
    'prepare_missing_xc': 'DFT calculations require an xc functional, for example b3lyp or pbe0.',
}


def require_english(locale: str) -> None:
    if locale != 'en':
        raise ValueError(LOCALE_ERROR)


def t(key: str, **kwargs: Any) -> str:
    return MESSAGES.get(key, key).format(**kwargs)


def yes_no(value: bool) -> str:
    return t('yes' if value else 'no')


def join_items(items: Iterable[str]) -> str:
    return MESSAGES['summary_separator'].join(items)
