from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional

from pyscf_agent.input_validation import reject_unknown_fields
from pyscf_agent.schema_contracts import (
    ADAPTIVE_STUDY_REPORT_SCHEMA,
    STUDY_PLAN_SCHEMA,
    STUDY_REPORT_SCHEMA,
    STUDY_SPEC_SCHEMA,
    validate_public_payload,
)
from pyscf_agent.lifecycle import ensure_lifecycle
from pyscf_agent.serialization import canonical_json
from .normalization import normalize_molecular_geometry_fields, normalize_case_variables, normalize_system_type
from .transformations import iter_request_updates


def _read_observables(payload: Dict[str, Any]) -> Any:
    """Keep explicit values intact for validation, including empty lists."""
    value = payload.get('observables')
    return ['energy'] if value is None else copy.deepcopy(value)


def observables_shape_issue(value: Any) -> Optional[tuple[str, str]]:
    if value is None:
        return None
    if not isinstance(value, list):
        return 'invalid_observables', 'observables must be a list'
    if not value:
        return 'empty_observables', 'observables must contain at least one item'
    return None


def study_options(spec: Any, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read embedded options first, with explicit options overriding supplied keys."""
    embedded = spec.get('adaptive') if isinstance(spec, dict) else getattr(spec, 'adaptive', None)
    for value in (embedded, options):
        if value is not None and not isinstance(value, dict):
            raise ValueError('Adaptive options must be a dictionary')
    return copy.deepcopy({**(embedded or {}), **(options or {})})


def case_design_mode(design: Dict[str, Any]) -> str:
    """Read how a design lists its cases. An explicit case list needs no mode."""
    cases = bool(design.get('cases'))
    mode = str(design.get('mode') or ('cases' if cases and not design.get('variables') else 'grid')).strip().lower()
    if mode not in ('grid', 'cases'):
        raise ValueError('case_design.mode must be "grid" or "cases"')
    if mode == 'grid' and cases:
        raise ValueError('case_design.cases is not used by a grid. Set case_design.mode to "cases" or remove the list.')
    return mode


def check_design_fields(design: Any, sweep: Any) -> None:
    """Reject misspelled design keys before expansion can silently yield a base case."""
    if not isinstance(sweep, dict):
        raise ValueError('sweep must be an object')
    if not isinstance(design, dict):
        raise ValueError('case_design must be an object')
    reject_unknown_fields(design, {'mode', 'cases', 'variables', 'template', 'overrides'}, 'case_design')
    update = {'operations', 'request_updates'}
    template = design.get('template')
    if isinstance(template, dict):
        reject_unknown_fields(template, update, 'case_design.template')
    for key, allowed in (('cases', update | {'label', 'variables'}), ('overrides', update | {'selector'})):
        items = design.get(key)
        if isinstance(items, list):
            for index, item in enumerate(items):
                if isinstance(item, dict):
                    reject_unknown_fields(item, allowed, f'case_design.{key}[{index}]')
                    if key == 'cases' and 'variables' in item and not isinstance(item['variables'], dict):
                        raise ValueError(f'case_design.cases[{index}].variables must be an object')


@dataclass
class StudySpec:
    name: str
    objective: str
    system_type: str
    base_task: Dict[str, Any] = field(default_factory=dict)
    base_model_input_file: Optional[str] = None
    base_model_spec: Dict[str, Any] = field(default_factory=dict)
    case_design: Dict[str, Any] = field(default_factory=dict)
    sweep: Dict[str, List[Any]] = field(default_factory=dict)
    observables: List[str] = field(default_factory=lambda: ['energy'])
    comparison: Dict[str, Any] = field(default_factory=dict)
    resource_policy: Dict[str, Any] = field(default_factory=dict)
    workflow: Dict[str, Any] = field(default_factory=dict)
    study_mode: str = 'static'
    study_workflow: Dict[str, Any] = field(default_factory=dict)
    quality_gates: Dict[str, Any] = field(default_factory=dict)
    grid_refinement: Dict[str, Any] = field(default_factory=dict)
    lattice_size_convergence: Dict[str, Any] = field(default_factory=dict)
    adaptive: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.system_type = normalize_system_type(self.system_type)
        self.base_task = copy.deepcopy(self.base_task)
        self.case_design = copy.deepcopy(self.case_design)
        if isinstance(self.case_design, dict):
            if 'variables' in self.case_design:
                self.case_design['variables'] = normalize_case_variables(self.case_design['variables'])
        if self.system_type == 'molecular':
            normalize_molecular_geometry_fields(self.base_task)
            for _, updates in iter_request_updates(self.case_design):
                normalize_molecular_geometry_fields(updates)

    @classmethod
    def from_input(cls, payload: Dict[str, Any]) -> 'StudySpec':
        """Check authored fields without restricting reads of historical records."""
        if isinstance(payload, dict):
            allowed = {item.name for item in fields(cls)} | {'schema', 'task_type'}
            reject_unknown_fields(payload, allowed, 'StudySpec')
            check_design_fields(payload.get('case_design', {}), payload.get('sweep', {}))
            if 'adaptive' in payload:
                study_options(payload)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> 'StudySpec':
        if not isinstance(payload, dict):
            raise TypeError('StudySpec payload must be a dictionary')
        if payload.get('schema') is not None:
            validate_public_payload(payload, expected_schema=STUDY_SPEC_SCHEMA)
        return cls(
            name=str(payload.get('name') or 'computational-study'),
            objective=str(payload.get('objective') or 'compare_results'),
            system_type=str(payload.get('system_type') or payload.get('task_type') or 'molecular'),
            base_task=copy.deepcopy(payload.get('base_task') or {}),
            base_model_input_file=payload.get('base_model_input_file'),
            base_model_spec=copy.deepcopy(payload.get('base_model_spec') or {}),
            case_design=copy.deepcopy(payload.get('case_design') or {}),
            sweep=copy.deepcopy(payload.get('sweep') or {}),
            observables=_read_observables(payload),
            comparison=copy.deepcopy(payload.get('comparison') or {}),
            resource_policy=copy.deepcopy(payload.get('resource_policy') or {}),
            workflow=copy.deepcopy(payload.get('workflow') or {}),
            study_mode=str(payload.get('study_mode') or 'static'),
            study_workflow=copy.deepcopy(payload.get('study_workflow') or {}),
            quality_gates=copy.deepcopy(payload.get('quality_gates') or {}),
            grid_refinement=copy.deepcopy(payload.get('grid_refinement', {})),
            lattice_size_convergence=copy.deepcopy(payload.get('lattice_size_convergence', {})),
            adaptive=copy.deepcopy(payload.get('adaptive') or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if not self.lattice_size_convergence:
            payload.pop('lattice_size_convergence')
        if not self.adaptive:
            payload.pop('adaptive')
        payload['schema'] = STUDY_SPEC_SCHEMA
        return payload


@dataclass
class StudyCase:
    case_id: str
    label: str
    request: Dict[str, Any]
    variables: Dict[str, Any] = field(default_factory=dict)
    operations: List[Dict[str, Any]] = field(default_factory=list)
    model_spec: Dict[str, Any] = field(default_factory=dict)
    prepared_task: Dict[str, Any] = field(default_factory=dict)

    def _cache_inputs(self, stamp: str | None, inputs: Dict[str, Any]) -> None:
        # Keep the cache off the wire so it never changes an existing checkpoint.
        self._resolved_inputs: tuple[str | None, Dict[str, Any]] = (stamp, inputs)

    @classmethod
    def from_inputs(cls, *, inputs: Dict[str, Any], **fields: Any) -> 'StudyCase':
        """Keep the public request separate from the nested working copy."""
        case = cls(**fields)
        case._cache_inputs(case._input_stamp(), copy.deepcopy(inputs))
        return case

    def _input_stamp(self) -> str | None:
        try:
            stamp: str = canonical_json(self.request)
            return stamp
        except (TypeError, ValueError):
            # Invalid drafts are diagnosed by validation, never cached.
            return None

    @property
    def inputs(self) -> Dict[str, Any]:
        """Return an editable copy, accounting for direct edits through the public API."""
        from .normalization import canonical_task_input

        stamp = self._input_stamp()
        if stamp is None or not hasattr(self, '_resolved_inputs') or stamp != self._resolved_inputs[0]:
            inputs: Dict[str, Any] = canonical_task_input(self.request, legacy=True)
            self._cache_inputs(stamp, inputs)
        return copy.deepcopy(self._resolved_inputs[1])

    @inputs.setter
    def inputs(self, inputs: Dict[str, Any]) -> None:
        from .normalization import project_task_input

        self.request = project_task_input(inputs, self.request)
        self._cache_inputs(self._input_stamp(), copy.deepcopy(inputs))

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> 'StudyCase':
        if not isinstance(payload, dict):
            raise TypeError('StudyCase payload must be a dictionary')
        return cls(
            case_id=str(payload.get('case_id') or 'case'),
            label=str(payload.get('label') or payload.get('case_id') or 'case'),
            request=copy.deepcopy(payload.get('request') or {}),
            variables=copy.deepcopy(payload.get('variables') or {}),
            operations=copy.deepcopy(payload.get('operations') or []),
            model_spec=copy.deepcopy(payload.get('model_spec') or {}),
            prepared_task=copy.deepcopy(payload.get('prepared_task') or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StudyPlan:
    study_id: str
    name: str
    objective: str
    system_type: str
    cases: List[StudyCase]
    observables: List[str]
    comparison: Dict[str, Any] = field(default_factory=dict)
    capability_snapshot: Dict[str, Any] = field(default_factory=dict)
    resource_policy: Dict[str, Any] = field(default_factory=dict)
    cost_estimate: Dict[str, Any] = field(default_factory=dict)
    grid_refinement: Dict[str, Any] = field(default_factory=dict)
    grid_refinement_source: Dict[str, Any] = field(default_factory=dict)
    workflow_configuration: Dict[str, Any] = field(default_factory=dict)
    workflow_provenance: Dict[str, Any] = field(default_factory=dict)
    gate_configuration: Dict[str, Any] = field(default_factory=dict)
    gate_provenance: Dict[str, Any] = field(default_factory=dict)
    gate_decisions: List[Dict[str, Any]] = field(default_factory=list)
    lifecycle: Dict[str, Any] = field(default_factory=dict)
    lattice_size_convergence: Dict[str, Any] = field(default_factory=dict)
    input_resolutions: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.lifecycle = ensure_lifecycle(
            self.lifecycle,
            'study',
            entity_id=self.study_id,
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> 'StudyPlan':
        if not isinstance(payload, dict):
            raise TypeError('StudyPlan payload must be a dictionary')
        if payload.get('schema') is not None:
            validate_public_payload(payload, expected_schema=STUDY_PLAN_SCHEMA)
        cases_payload = payload.get('cases') or []
        if not isinstance(cases_payload, list):
            raise TypeError('StudyPlan cases must be a list')
        return cls(
            study_id=str(payload.get('study_id') or 'study'),
            name=str(payload.get('name') or 'computational-study'),
            objective=str(payload.get('objective') or 'compare_results'),
            system_type=str(payload.get('system_type') or 'molecular'),
            cases=[StudyCase.from_dict(item) for item in cases_payload],
            observables=_read_observables(payload),
            comparison=copy.deepcopy(payload.get('comparison') or {}),
            capability_snapshot=copy.deepcopy(payload.get('capability_snapshot') or {}),
            resource_policy=copy.deepcopy(payload.get('resource_policy') or {}),
            cost_estimate=copy.deepcopy(payload.get('cost_estimate') or {}),
            grid_refinement=copy.deepcopy(payload.get('grid_refinement', {})),
            grid_refinement_source=copy.deepcopy(payload.get('grid_refinement_source') or {}),
            workflow_configuration=copy.deepcopy(payload.get('workflow_configuration') or {}),
            workflow_provenance=copy.deepcopy(payload.get('workflow_provenance') or {}),
            gate_configuration=copy.deepcopy(payload.get('gate_configuration') or {}),
            gate_provenance=copy.deepcopy(payload.get('gate_provenance') or {}),
            gate_decisions=copy.deepcopy(payload.get('gate_decisions') or []),
            lifecycle=copy.deepcopy(payload.get('lifecycle') or {}),
            lattice_size_convergence=copy.deepcopy(payload.get('lattice_size_convergence', {})),
            input_resolutions=copy.deepcopy(payload.get('input_resolutions') or []),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if not self.lattice_size_convergence:
            payload.pop('lattice_size_convergence')
        # A retry may select fewer cases or change the scientific method.
        # Retain only names which still describe the plan being previewed.
        if self.input_resolutions:
            requests = {case.case_id: case.request for case in self.cases}
            for change in payload['input_resolutions']:
                path = change['field'].split('.')
                ids = []
                for case_id in change['case_ids']:
                    if case_id not in requests:
                        continue
                    current: Any = requests[case_id]
                    for field in path:
                        if isinstance(current, dict):
                            current = current.get(field)
                        elif field != 'name':
                            current = None  # A bare solver name has no options.
                    if current == change['resolved']:
                        ids.append(case_id)
                change['case_ids'] = ids
            payload['input_resolutions'] = [item for item in payload['input_resolutions'] if item['case_ids']]
        if not payload['input_resolutions']:
            payload.pop('input_resolutions')
        payload['schema'] = STUDY_PLAN_SCHEMA
        return payload


@dataclass
class StudyReport:
    study_id: str
    name: str
    objective: str
    system_type: str
    status: str
    work_dir: str
    cases: List[Dict[str, Any]]
    comparison_table: List[Dict[str, Any]]
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ''
    execution: Dict[str, Any] = field(default_factory=dict)
    gate_configuration: Dict[str, Any] = field(default_factory=dict)
    gate_provenance: Dict[str, Any] = field(default_factory=dict)
    gate_decisions: List[Dict[str, Any]] = field(default_factory=list)
    gate_execution_trace: List[Dict[str, Any]] = field(default_factory=list)
    workflow: Dict[str, Any] = field(default_factory=dict)
    lifecycle: Dict[str, Any] = field(default_factory=dict)
    dataset_manifest: Dict[str, Any] = field(default_factory=dict)
    grid_refinement: Dict[str, Any] = field(default_factory=dict)
    adaptive: Optional[Dict[str, Any]] = None
    postprocessing: Optional[Dict[str, Any]] = None
    schema: str = STUDY_REPORT_SCHEMA
    lattice_size_convergence: Dict[str, Any] = field(default_factory=dict)
    _extra_fields: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.schema not in (STUDY_REPORT_SCHEMA, ADAPTIVE_STUDY_REPORT_SCHEMA):
            raise ValueError('Unsupported StudyReport schema: {0}'.format(self.schema))
        for name in ('adaptive', 'postprocessing'):
            value = getattr(self, name)
            if value is not None and not isinstance(value, dict):
                raise TypeError('StudyReport {0} must be an object or null'.format(name))
        if self.schema == ADAPTIVE_STUDY_REPORT_SCHEMA and self.adaptive is None:
            raise ValueError('Adaptive StudyReport requires an adaptive object')
        self.lifecycle = ensure_lifecycle(
            self.lifecycle,
            'study',
            entity_id=self.study_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if not self.lattice_size_convergence:
            payload.pop('lattice_size_convergence')
        extra_fields = payload.pop('_extra_fields')
        # Additive v1 fields remain at their original top-level keys. Declared
        # fields always reflect the current object, including caller edits.
        return {**extra_fields, **payload}

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> 'StudyReport':
        if not isinstance(payload, dict):
            raise TypeError('StudyReport payload must be a dictionary')
        schema = payload.get('schema') or STUDY_REPORT_SCHEMA
        if schema not in (STUDY_REPORT_SCHEMA, ADAPTIVE_STUDY_REPORT_SCHEMA):
            raise ValueError('Unsupported StudyReport schema: {0}'.format(schema))
        validate_public_payload(
            payload,
            expected_schema=schema,
            allow_missing_schema=True,
        )
        field_names = {name for name, definition in cls.__dataclass_fields__.items() if definition.init}
        report = cls(**{
            key: copy.deepcopy(value)
            for key, value in payload.items()
            if key in field_names and key != 'schema'
        }, schema=schema)
        report._extra_fields = {
            key: copy.deepcopy(value)
            for key, value in payload.items()
            if key not in field_names
        }
        return report
