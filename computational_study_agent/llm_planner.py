from __future__ import annotations

import copy
import json
import logging
import os
import uuid
from dataclasses import is_dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, get_type_hints

from pyscf_agent.contracts import ActiveSpaceSpec, TaskSpec
from pyscf_agent.input_validation import reject_unknown_fields
from pyscf_agent.pyscf_i18n import require_english
from pyscf_agent.request_builder.approvals import same_approved_selection
from pyscf_agent.request_builder.constants import (
    HttpPost,
    LLM_BASE_URL_ENV,
    LLM_MODEL_ENV,
    _STRUCTURED_OUTPUT_SUPPORT,
)
from pyscf_agent.request_builder.llm import (
    _default_http_post,
    _extract_json_object,
    _extract_response_text,
    _extract_structured_payload,
    _llm_config_key,
    _llm_endpoint,
    _llm_headers,
    _llm_timeout,
    _should_retry_without_structured_output,
    _structured_output_support_status,
    llm_request_builder_is_configured,
)
from pyscf_agent.backend.model_hamiltonian.solver import (
    load_model_spec_from_file,
    normalize_model_spec,
)
from pyscf_agent.backend.request_parser import parse_user_request, unsupported_coupled_cluster_request
from pyscf_agent.schema_contracts import STUDY_SPEC_SCHEMA, validate_public_payload
from pyscf_agent.registry.platform import (
    default_registry, preferred_task_input_fields, preferred_task_input_map, task_input_fields,
    unsupported_active_space_solver_message,
)
from pyscf_agent.task_input import canonical_task_input, project_task_input

from .application.types import StudyApplicationValidationError
from .capabilities import default_study_capabilities
from .validation import ValidationIssue
from .normalization import (
    normalize_molecular_geometry_fields, normalize_study_mode, normalize_system_type, supported_study_modes,
)
from .planner import build_study_plan
from .schema import StudySpec
from .task_input import ACTIVE_SPACE_REVIEW_FIELDS
from .transformations import TEMPLATE_EXACT_RE, iter_request_updates, validate_model_parameter_updates
from .wiki_retriever import build_study_wiki_query, build_wiki_evidence_pack, format_wiki_evidence_for_prompt

LOGGER = logging.getLogger(__name__)


class PlannerDraftError(ValueError):
    """A rejected candidate with provider evidence, not a replacement draft."""

    def __init__(self, message: str, diagnostic: Dict[str, Any]):
        super().__init__(message)
        self.diagnostic = diagnostic


def _response_evidence(response: Dict[str, Any]) -> Dict[str, Any]:
    # Keep the public response channels used by parsing. Headers, credentials
    # and provider-specific reasoning channels are deliberately not recorded.
    choices = response.get('choices') or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get('message') or {}
    return {
        'model': response.get('model'), 'usage': response.get('usage'),
        'finish_reason': choice.get('finish_reason'),
        'message': {key: message[key] for key in ('content', 'parsed', 'refusal')
                    if isinstance(message, dict) and key in message},
    }


def save_planner_diagnostic(error: PlannerDraftError, work_dir: Any = None) -> str:
    """Persist a private failure record independently of scientific Study creation."""
    from pyscf_agent.paths import resolve_work_dir

    directory = resolve_work_dir(work_dir) / '.planner'
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / (uuid.uuid4().hex + '.json')
    record = dict(error.diagnostic, error=str(error), created_at=datetime.now(timezone.utc).isoformat())
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    LOGGER.warning('Planner failure evidence: %s', path)
    return str(path)


STUDY_SPEC_JSON_SCHEMA: Dict[str, Any] = {
    'name': 'pyscf_agent_study_spec',
    'strict': False,
    'schema': {
        'type': 'object',
        'properties': {
            'name': {'type': 'string'},
            'objective': {'type': 'string'},
            'system_type': {'type': 'string', 'enum': ['molecular', 'model_hamiltonian']},
            'base_task': {
                'type': 'object',
                'properties': {name: {} for name in preferred_task_input_fields()},
                'additionalProperties': False,
            },
            'base_model_input_file': {'type': ['string', 'null']},
            'base_model_spec': {'type': 'object'},
            'case_design': {'type': 'object'},
            'sweep': {'type': 'object'},
            'lattice_size_convergence': {'type': 'object'},
            'observables': {'type': 'array', 'items': {'type': 'string'}},
            'comparison': {'type': 'object'},
            'resource_policy': {'type': 'object'},
        },
        'required': ['name', 'objective', 'system_type', 'base_task', 'observables'],
        'additionalProperties': True,
    },
}


STUDY_SYSTEM_PROMPT = '''
You are the computational study planner for PySCF Agent. Convert the user's scientific goal into a constrained StudySpec JSON draft.

Rules:
- Return only one JSON object. Write all descriptions and summaries in English.
- Return a complete StudySpec, including name, objective, system_type, base_task, and observables. Do not return a partial update or rely on implicit defaults.
- When revising an existing scan, include the complete sweep or case_design. When the user asks for a separate predefined lattice-size preflight, its lattice_size_convergence policy supplies the new cases. If the user explicitly requests replacing another scan with one point, represent that point as an explicit nonempty case_design.cases list.
- Use the retrieved wiki_evidence for scientific planning guidance and documented capability boundaries. Do not treat roadmap items as executable capabilities. The backend validates methods, solvers, parameters, and observables against the runtime registry before a plan can run.
- Follow study_spec_schema for the output format. Wiki guidance does not change this response contract.
- Use only the preferred field names in study_spec_schema. An alias must mean exactly the same method. If the requested method is not registered, keep the user's name so validation can report it; never replace it with a similar one.
- Use registry_contracts for registered IDs and scientific constraints. Apply the preferred base_task fields to request_updates and to sweep keys that set task inputs. Do not invent parameters or infer new capabilities from a keyword.
- For molecular studies, use system_type "molecular" and put the coordinates in base_task.atom. Use the registered method request_variants to set restricted when a specific reference is requested.
- For model Hamiltonian studies, use system_type "model_hamiltonian". If the user provides a builder input path, put it in base_model_input_file; do not invent a lattice spec.
- If seed_study_spec already contains base_model_spec or base_model_input_file, preserve that model context unless the user explicitly asks to change models.
- Preserve an explicitly selected DMET execution_mode and interacting_bath from seed_study_spec unless the user asks to change them. Use the Registry execution-mode contract and backend validation; do not switch to finite_graph solely because V is nonzero, or change the bath approximation to make a mode valid. Leave an omitted execution_mode omitted unless the user requests a mode.
- If seed_study_spec already defines a scan and the user asks to change the method, basis, or runtime for one or a few existing points, preserve the complete scan and every unaffected case. For a grid scan, use case_design.overrides, for example {"selector": {"bond_factor": 1.6}, "request_updates": {"method": "casscf", "xc": null}}. Never replace the scan with an empty mode="cases" design or write a point-specific method into base_task, which would change every case.
- Use sweep for simple parameter scans, such as {"method": ["hf", "mp2"]} or {"U": [2, 4, 6]}.
- For molecular scans, sweep keys that are registered task input fields update that field; other keys are template variables and must be referenced in base_task. A bond length is a coordinate variable, not a task input field: use base_task.atom="N 0 0 0; N 0 0 $bond_length", base_task.unit="Angstrom", and sweep={"bond_length": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]} for 0.8–2.4 Angstrom in steps of 0.2. Never put bond_length into base_task or request_updates. Preserve absolute lengths and units; do not convert an Angstrom scan into equilibrium-length multiples.
- Lx and Ly are reserved static lattice-size variables in sweep or case_design.variables/cases[].variables. They rebuild a translation-equivalent 2D periodic Builder lattice before coefficient operations and preserve spin-resolved filling. Use integer sizes 2–64 and dimensions divisible by the fixed DMET impurity shape. Do not emit set_global_parameter for Lx/Ly, change impurity_shape, or enable automatic refinement for size scans. For a directional scan use one size list and one fixed value, e.g. {"Lx": [2], "Ly": [2, 4, 6]}. Keep the seeded primitive lattice, coefficients and solver unchanged unless requested.
- For a predefined mean-field lattice-size convergence test of a supported periodic model, use study_mode "static", solver.name "kuhf", and top-level lattice_size_convergence with enabled=true. Preserve the Builder model. Put selected U,V points, AFM ("af") or CDW ("cdw") seeds, and any explicit size or tolerance overrides in this policy. Its automatic case expansion supplies the meshes and seeds. Omit base solver kmesh and reference_density_guess, embedding, sweep, case_design, and grid_refinement for this check. Read the default scans and criteria from the Registry.
- Before a periodic DMET scan, the mean-field lattice-size test may be planned as a separate preflight at representative interaction points. Keep the user's DMET solver and settings for the production study. Report the check as finite k-mesh convergence at the recorded smearing and within the primitive-cell collinear ansatz. Discriminate directional errors from errors against the square reference when interpreting the selected lattice size.
- Hamiltonian coefficients U, V, t and epsilon belong in sweep or case_design.template.operations, never in request_updates.parameters. For example, variables {"U": [1, 2], "V": [0.5, 1]} use operations [{"op": "set_global_parameter", "parameter": "U", "value": "$U"}, {"op": "set_global_parameter", "parameter": "V", "value": "$V"}]. Preserve the seeded model and solver contract.
- Preserve seed_study_spec.grid_refinement. Refined axes may change only continuous Hamiltonian coefficient values, not solver options (including impurity beta), topology or electron counts. Put fixed solver settings in base_task.solver.
- Use case_design for richer studies: mode may be "grid" or "cases"; variables define case variables; template.operations defines controlled model Hamiltonian operations; template.request_updates defines method/solver/request-field changes.
- For mode="grid", every case_design.variables value must be a non-empty JSON array. Expand ranges directly, for example 0.2x to 3.0x in 0.2x steps becomes {"bond_factor": [0.2, 0.4, ..., 3.0]}; do not use a scalar or {"start": ..., "stop": ..., "step": ...} object.
- Use "$bond_length" or "${bond_length}" for direct template substitution. For derived numeric values, use the form "$(scale * reference_value)" only when every name is a defined numeric variable, and never put arithmetic inside "${...}". Expressions may contain numeric variables, numbers, +, -, *, /, and parentheses, including inside a molecular atom-coordinate string.
- For model Hamiltonian case_design.operations, use operations and parameter scopes documented in wiki_evidence; do not invent operation names.
- For defect-position scans, prefer case_design.mode="grid", put site ids in variables, for example {"defect_site": [0, 1, 2]}, and use a template operation like {"op": "add_site_defect", "site": "$defect_site", "parameter": "epsilon", "value": <defect_strength>}; do not invent an unsupported scalar field named defect_position.
- Site operations use site for one integer site ID, sites for a list of integer site IDs, or selector. A template reference must resolve to the corresponding scalar or list; never put a list in site. Bond operations must include bond, bonds, or selector.
- For equivalent-site requests, use only the explicit Builder metadata in model_site_context. Do not infer equivalence from coordinates and do not invent selector kinds.
- For an explicitly identified site group from model_site_context, use one operation with sites containing the group IDs. The shared operation engine applies the update to every selected site without splitting the operation.
- Bond ids and site ids are different namespaces. If the user says "bond 2,4" and means the bond between site 2 and site 4, write {"bond": [2, 4]} or {"selector": {"kind": "site_pair", "sites": [2, 4]}}; write {"bonds": [2, 4]} only when the user explicitly says bond indices/ids 2 and 4.
- If seed/base_model_spec contains graph.edges or bonds.source/target, use it to verify site-pair bonds; do not leave placeholder bond ids in notes.
- For electron-count scans, PySCF expects nelec=[nalpha, nbeta]. If the user gives total electron count N, use [N/2, N/2] for even N and [(N+1)/2, (N-1)/2] for odd N; do not treat scalar total electron count as final nelec.
- If information is incomplete, still create a conservative draft and put user-confirmation notes in comparison.notes.
- Preserve seed_study_spec.resource_policy; deterministic cost-estimate artifacts and approval state control execution, so never set approved to true on your own.
- Prefer small, low-cost plans by default; do not create many expensive cases unless requested.
'''.strip()


def _parse_llm_response(response: Dict[str, Any]) -> Dict[str, Any]:
    structured_payload = _extract_structured_payload(response)
    if structured_payload is not None:
        return structured_payload
    return _extract_json_object(_extract_response_text(response))


def _check_task_field_names(request, path, contract=TaskSpec):
    """Check field names while leaving template values and provider options unresolved."""
    hints = get_type_hints(contract)
    if contract is TaskSpec:
        allowed = set(task_input_fields())
    else:
        allowed = set(hints) | {'schema'}
        if contract is ActiveSpaceSpec:
            allowed.update(ACTIVE_SPACE_REVIEW_FIELDS)
    reject_unknown_fields(request, allowed, path)
    for key, value in request.items():
        if isinstance(value, dict) and is_dataclass(hints.get(key)):
            _check_task_field_names(value, f'{path}.{key}', hints[key])


def _study_spec_from_llm(payload: Dict[str, Any], seed_spec: Optional[Dict[str, Any]]) -> StudySpec:
    """Validate generated drafts before legacy input defaults can fill omissions."""
    candidate = copy.deepcopy(payload)
    candidate.setdefault('schema', STUDY_SPEC_SCHEMA)
    page_mode = (seed_spec or {}).get('study_mode')
    if (not candidate.get('study_mode') and page_mode
            and normalize_study_mode(page_mode) in supported_study_modes(candidate.get('system_type'))):
        candidate['study_mode'] = page_mode  # keep the mode selected on the page
    try:
        validate_public_payload(candidate, expected_schema=STUDY_SPEC_SCHEMA)
    except (TypeError, ValueError) as exc:
        raise ValueError('{0}; received top-level fields: {1}'.format(
            exc, ', '.join(sorted(payload)) or '(empty object)',
        )) from exc
    for field in ('name', 'objective', 'system_type'):
        if not isinstance(candidate[field], str) or not candidate[field].strip():
            raise ValueError('Planner StudySpec.{0} must be a nonempty string'.format(field))
    for field in ('base_task', 'case_design', 'sweep'):
        if field in candidate and not isinstance(candidate[field], dict):
            raise ValueError('Planner StudySpec.{0} must be a JSON object'.format(field))
    if not isinstance(candidate['observables'], list) or not candidate['observables']:
        raise ValueError('Planner StudySpec.observables must be a nonempty array')
    spec = StudySpec.from_input(candidate)
    if spec.system_type == 'model_hamiltonian':
        validate_model_parameter_updates(spec.case_design)
    _check_task_field_names(spec.base_task, 'base_task')
    for path, updates in iter_request_updates(spec.case_design):
        _check_task_field_names(updates, path)
    if isinstance(seed_spec, dict) and (seed_spec.get('sweep') or seed_spec.get('case_design')):
        design = spec.case_design
        size_check = candidate.get('lattice_size_convergence')
        has_predefined_cases = isinstance(size_check, dict) and size_check.get('enabled') is True
        if not (spec.sweep or design.get('variables') or design.get('cases') or has_predefined_cases):
            raise ValueError(
                'A scan revision must include the complete sweep or case_design. '
                'To replace it with a single point, supply an explicit case_design.cases entry.'
            )
    _discard_draft_approvals(spec, seed_spec)
    return spec


def _discard_draft_approvals(spec: StudySpec, seed_spec: Optional[Dict[str, Any]]) -> None:
    """Only the user approves a cost or an active space. A draft can keep that approval, not grant one."""
    policy = spec.resource_policy
    if policy.get('approved') and policy != (seed_spec or {}).get('resource_policy'):
        spec.resource_policy = {key: value for key, value in policy.items() if key != 'approval_scope'}
        spec.resource_policy['approved'] = False
    if spec.system_type != 'molecular':
        return

    def approved_cases(study):
        return [case.inputs for case in build_study_plan(study).cases
                if (case.inputs.get('active_space') or {}).get('approved')]

    def withdraw(node):
        for item in node.values() if isinstance(node, dict) else node:
            if isinstance(item, (dict, list)):
                withdraw(item)
        if isinstance(node, dict):
            for field in ('approved', 'active_space_approved'):
                if field in node:
                    node[field] = [False] if isinstance(node[field], list) else False

    try:
        drafted = approved_cases(spec)
        reviewed = approved_cases(StudySpec.from_dict(seed_spec)) if drafted and seed_spec else []
    except (TypeError, ValueError):
        drafted, reviewed = [{}], []  # Validation reports why the cases cannot be built.
    if not all(any(same_approved_selection(case, item) for item in reviewed) for case in drafted):
        for section in (spec.base_task, spec.case_design, spec.sweep):
            withdraw(section)


def _model_site_context(seed_spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Expose Builder-declared site identity without adding new planner selectors."""

    if not isinstance(seed_spec, dict):
        return {}
    system_type = str(seed_spec.get('system_type') or '').strip().lower().replace('-', '_')
    if system_type != 'model_hamiltonian':
        return {}
    try:
        input_file = seed_spec.get('base_model_input_file')
        if isinstance(input_file, str) and input_file.strip():
            model_spec = normalize_model_spec(load_model_spec_from_file(input_file.strip()))
        elif isinstance(seed_spec.get('base_model_spec'), dict):
            model_spec = normalize_model_spec(copy.deepcopy(seed_spec['base_model_spec']))
        else:
            return {}
    except Exception as exc:
        return {
            'available': False,
            'reason': 'Builder model context could not be loaded: {0}'.format(exc),
        }

    site_records = []
    groups: Dict[str, Dict[str, list]] = {
        'sublattice': {},
        'basis_index': {},
    }
    for site in model_spec.get('sites') or []:
        if not isinstance(site, dict) or 'id' not in site:
            continue
        site_id = int(site['id'])
        record = {
            'id': site_id,
            'U': site.get('U'),
            'epsilon': site.get('epsilon'),
        }
        for field in ('sublattice', 'basis_index', 'cell_index'):
            if site.get(field) is not None:
                record[field] = copy.deepcopy(site[field])
        site_records.append(record)
        for field in ('sublattice', 'basis_index'):
            value = site.get(field)
            if value is not None:
                groups[field].setdefault(str(value), []).append(site_id)

    declared_groups = {
        field: values
        for field, values in groups.items()
        if values
    }
    return {
        'available': True,
        'site_count': len(site_records),
        'sites': site_records,
        'builder_declared_groups': declared_groups,
        'rule': 'Use declared groups only as evidence, then emit explicit site operations.',
    }


def _planner_registry_contracts() -> Dict[str, Any]:
    """Expose preferred spellings while retaining scientific constraints."""
    registry = default_registry()
    namespaces = (
        'task.input', 'molecular.method', 'molecular.job',
        'model_hamiltonian.solver', 'model_hamiltonian.parameter',
        'model_hamiltonian.operation', 'study.policy',
    )
    contracts = {}
    for namespace in namespaces:
        contracts[namespace] = []
        for entry in registry.entries_for(namespace=namespace):
            if not (entry.contract.planner_allowed and entry.contract.backend_allowed):
                continue
            contract = entry.contract.to_dict()
            if namespace == 'task.input':
                contract['metadata'] = {'fields': list(preferred_task_input_fields())}
            else:
                contract['metadata'].pop('aliases', None)
            contracts[namespace].append({'id': entry.local_id, 'contract': contract})
    for option_id in ('options.molecular.basis', 'options.molecular.xc'):
        contracts[option_id] = [
            {key: value for key, value in item.to_dict().items() if key != 'aliases'}
            for item in registry.option_values(option_id, planner_allowed=True)
        ]
    return contracts


def _planner_seed(seed_spec):
    """Use the planner vocabulary on a copy. Coordinate variables keep their bindings."""
    seed = copy.deepcopy(seed_spec or {})
    domain = normalize_system_type(seed.get('system_type'))
    layout = {name: None for name in preferred_task_input_map().values() if '.' not in name}
    updates = [seed.get('base_task')]
    updates.extend(request for _, request in iter_request_updates(seed.get('case_design')))
    for request in updates:
        if not isinstance(request, dict):
            continue
        if domain == 'molecular':
            normalize_molecular_geometry_fields(request)
        canonical = canonical_task_input(request, check_conflicts=True, task_type=domain)
        request.clear()
        request.update(project_task_input(canonical, layout))
    return seed


def _build_payload(
    goal: str,
    *,
    seed_spec: Optional[Dict[str, Any]],
    structured_output: bool,
    wiki_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    evidence_text = format_wiki_evidence_for_prompt(wiki_evidence or {})
    payload = {
        'model': os.getenv(LLM_MODEL_ENV),
        'temperature': 0,
        'messages': [
            {'role': 'system', 'content': STUDY_SYSTEM_PROMPT},
            {
                'role': 'user',
                'content': json.dumps({
                    'goal': goal,
                    'seed_study_spec': _planner_seed(seed_spec),
                    'model_site_context': _model_site_context(seed_spec),
                    'wiki_evidence': evidence_text,
                    'study_spec_schema': STUDY_SPEC_JSON_SCHEMA['schema'],
                    'registry_contracts': _planner_registry_contracts(),
                }, ensure_ascii=False),
            },
        ],
    }
    if structured_output:
        payload['response_format'] = {
            'type': 'json_schema',
            'json_schema': copy.deepcopy(STUDY_SPEC_JSON_SCHEMA),
        }
    return payload


def _unsupported_planner_choice(draft: Any, seed: Optional[Dict[str, Any]]) -> Optional[ValidationIssue]:
    """Preserve explicit choices in the original goal and in malformed drafts."""
    registry = default_study_capabilities()
    system = (draft.get('system_type') if isinstance(draft, dict) else None) or (seed or {}).get('system_type')
    if isinstance(draft, str):
        name = unsupported_coupled_cluster_request(draft)
        if not name:
            return None
        if normalize_system_type(system) == 'model_hamiltonian':
            return ValidationIssue('error', 'unsupported_model_solver', registry.unsupported_solver_message(name))
        return ValidationIssue('error', 'unsupported_molecular_method', registry.unsupported_method_message(name))

    if not isinstance(draft, dict):
        return None
    design = draft.get('case_design')
    design = design if isinstance(design, dict) else {}
    bindings = [draft.get('sweep'), design.get('variables')]
    if isinstance(design.get('cases'), list):
        bindings.extend(case.get('variables') for case in design['cases'] if isinstance(case, dict))

    def names(value):
        for item in value if isinstance(value, list) else [value]:
            name = item.get('name') if isinstance(item, dict) else item
            token = TEMPLATE_EXACT_RE.match(name) if isinstance(name, str) else None
            if not token:
                yield name
                continue
            key = token.group('braced') or token.group('bare')
            for values in bindings:
                if isinstance(values, dict) and key in values:
                    bound = values[key]
                    for choice in bound if isinstance(bound, list) else [bound]:
                        yield choice.get('name') if isinstance(choice, dict) else choice

    def choices(node):
        if isinstance(node, list):
            for item in node:
                yield from choices(item)
        elif isinstance(node, dict):
            if (node.get('op') or node.get('operation')) == 'change_solver':
                for name in names(node.get('value')):
                    yield 'solver', name
            for field, value in node.items():
                if field in ('method', 'solver', 'active_space_solver', 'target_solver', 'target_method'):
                    for name in names(value):
                        yield field, name
                elif field in ('base_task', 'base_model_spec', 'active_space', 'sweep', 'case_design',
                               'template', 'cases', 'overrides', 'request_updates', 'variables', 'operations'):
                    yield from choices(value)

    model = normalize_system_type(system) == 'model_hamiltonian'
    for field, name in choices(draft):
        if not isinstance(name, str) or not name.strip() or '$' in name:
            continue  # Missing names and template expressions can be repaired.
        if model and field == 'method' and registry.supports_model_solver(name):
            continue  # A model method other than HF is shorthand for its solver.
        if field in ('method', 'target_method'):
            if not registry.supports_molecular_method(name):
                return ValidationIssue('error', 'unsupported_molecular_method', registry.unsupported_method_message(name))
        elif field == 'solver' and (not system or model):
            if not registry.supports_model_solver(name):
                return ValidationIssue('error', 'unsupported_model_solver', registry.unsupported_solver_message(name))
        elif not registry.platform_registry.capability_is_allowed(
            name, namespace='molecular.active_space_solver', action='planner'
        ):
            return ValidationIssue('error', 'unsupported_active_space_solver', unsupported_active_space_solver_message(name))
    return None


def _build_contract_repair_payload(
    goal: str,
    *,
    seed_spec: Optional[Dict[str, Any]],
    structured_output: bool,
    wiki_evidence: Dict[str, Any],
    invalid_payload: Any,
    validation_error: Exception,
) -> Dict[str, Any]:
    """Ask the planner to repair one invalid draft against the same contract."""

    payload = _build_payload(
        goal,
        seed_spec=seed_spec,
        structured_output=structured_output,
        wiki_evidence=wiki_evidence,
    )
    payload['messages'].extend([
        {
            'role': 'assistant',
            'content': (
                invalid_payload if isinstance(invalid_payload, str)
                else json.dumps(invalid_payload, ensure_ascii=False)
            ),
        },
        {
            'role': 'user',
            'content': json.dumps({
                'instruction': (
                    'The previous response was not valid StudySpec JSON. Return one '
                    'complete corrected StudySpec JSON object while preserving the '
                    'scientific request, the seed study, and every valid field from '
                    'the prior draft. Return JSON only, without explanatory prose. '
                    'For task inputs in base_task, request_updates, or sweep, use '
                    'only the names in preferred_task_input_fields. '
                    'Do not invent missing scientific choices; record clarification '
                    'needs in comparison.notes.'
                ),
                'validation_error': str(validation_error),
                'preferred_task_input_fields': preferred_task_input_fields(),
            }, ensure_ascii=False),
        },
    ])
    return payload


PLANNER_WIKI_TOP_K_ENV = 'PYSCF_AGENT_PLANNER_WIKI_TOP_K'


def planner_wiki_top_k() -> int:
    """Number of wiki pages retrieved for planning; 0 disables retrieval (used for ablation studies)."""
    raw = os.getenv(PLANNER_WIKI_TOP_K_ENV, '').strip()
    if not raw:
        return 5
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError('{0} must be a non-negative integer'.format(PLANNER_WIKI_TOP_K_ENV)) from exc
    if value < 0:
        raise ValueError('{0} must be a non-negative integer'.format(PLANNER_WIKI_TOP_K_ENV))
    return value


def build_study_spec_from_goal(
    goal: str,
    *,
    seed_spec: Optional[Dict[str, Any]] = None,
    locale: str = 'en',
    http_post: Optional[HttpPost] = None,
) -> Dict[str, Any]:
    result = build_study_spec_from_goal_with_evidence(
        goal,
        seed_spec=seed_spec,
        locale=locale,
        http_post=http_post,
    )
    return result['study_spec']


def build_study_spec_from_goal_with_evidence(
    goal: str,
    *,
    seed_spec: Optional[Dict[str, Any]] = None,
    locale: str = 'en',
    http_post: Optional[HttpPost] = None,
) -> Dict[str, Any]:
    require_english(locale)
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError('Study goal is required')
    unsupported = _unsupported_planner_choice(goal, seed_spec)
    if not unsupported and seed_spec:
        unsupported = _unsupported_planner_choice(seed_spec, None)
        # A method revision must come from the user, never from a model's guess.
        if unsupported and unsupported.code == 'unsupported_molecular_method':
            revision = parse_user_request(goal).get('method')
            if revision and default_study_capabilities().supports_molecular_method(revision):
                unsupported = None
    if unsupported:
        raise StudyApplicationValidationError('study_spec', [unsupported])
    if not llm_request_builder_is_configured():
        raise ValueError('LLM request builder is not configured. Set the model and base URL before drafting.')

    base_url = os.getenv(LLM_BASE_URL_ENV)
    model = os.getenv(LLM_MODEL_ENV)
    if not base_url or not model:
        raise ValueError('LLM request builder is not configured. Set the model and base URL before drafting.')
    config_key = _llm_config_key(base_url, model)
    endpoint = _llm_endpoint(base_url)
    post = http_post or _default_http_post
    headers = _llm_headers()
    evidence_query = build_study_wiki_query(goal, seed_spec)
    wiki_evidence = build_wiki_evidence_pack(evidence_query, top_k=planner_wiki_top_k())
    prefer_structured_output = _structured_output_support_status(config_key) != 'unsupported'
    structured_output_used = prefer_structured_output
    if prefer_structured_output:
        try:
            response = post(endpoint, _build_payload(
                goal,
                seed_spec=seed_spec,
                structured_output=True,
                wiki_evidence=wiki_evidence,
            ), headers, _llm_timeout())
            if config_key is not None and _extract_structured_payload(response) is not None:
                _STRUCTURED_OUTPUT_SUPPORT[config_key] = True
        except Exception as exc:
            if not _should_retry_without_structured_output(exc):
                raise
            structured_output_used = False
            if config_key is not None:
                _STRUCTURED_OUTPUT_SUPPORT[config_key] = False
            response = post(endpoint, _build_payload(
                goal,
                seed_spec=seed_spec,
                structured_output=False,
                wiki_evidence=wiki_evidence,
            ), headers, _llm_timeout())
    else:
        structured_output_used = False
        response = post(endpoint, _build_payload(
            goal,
            seed_spec=seed_spec,
            structured_output=False,
            wiki_evidence=wiki_evidence,
        ), headers, _llm_timeout())
    payload = None
    try:
        payload = _parse_llm_response(response)
        study_spec = _study_spec_from_llm(payload, seed_spec)
    except (TypeError, ValueError) as exc:
        diagnostic = {
            'goal': goal, 'seed_study_spec': seed_spec,
            'wiki_pages': [page.get('title') for page in wiki_evidence.get('pages', [])],
            'attempts': [{'error': str(exc), 'response': _response_evidence(response)}],
        }
        invalid_payload = payload
        if invalid_payload is None:
            try:
                invalid_payload = _extract_response_text(response)
            except ValueError:
                invalid_payload = ''
        unsupported = _unsupported_planner_choice(invalid_payload, seed_spec)
        if unsupported:
            raise PlannerDraftError(unsupported.message, diagnostic) from exc
        LOGGER.warning('Planner draft rejected; requesting one corrected response: %s', exc)
        response = post(
            endpoint,
            _build_contract_repair_payload(
                goal,
                seed_spec=seed_spec,
                structured_output=structured_output_used,
                wiki_evidence=wiki_evidence,
                invalid_payload=invalid_payload,
                validation_error=exc,
            ),
            headers,
            _llm_timeout(),
        )
        try:
            repaired_payload = _parse_llm_response(response)
            study_spec = _study_spec_from_llm(repaired_payload, seed_spec)
        except (TypeError, ValueError) as repair_exc:
            LOGGER.warning('Planner corrected draft rejected; existing draft retained: %s', repair_exc)
            diagnostic['attempts'].append({'error': str(repair_exc), 'response': _response_evidence(response)})
            raise PlannerDraftError(
                'Planner returned invalid StudySpec JSON after one contract-repair attempt: {0}'.format(
                    repair_exc
                ),
                diagnostic,
            ) from repair_exc
    return {
        'study_spec': study_spec.to_dict(),
        'wiki_evidence': wiki_evidence,
    }
