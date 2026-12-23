"""Path recovery use cases, composed by StudyApplicationService."""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from ..adaptive.path_diagnostics import ORBITAL_REVIEW_KINDS
from ..gates.presentation import build_report_workflow
from ..normalization import normalize_system_type
from ..schema import StudyPlan, StudyReport
from ..study_store import StudyStore
from .path_restart_review import (
    Branches,
    Payload,
    RestartProposal,
    prepare_proposal,
    previous_attempt,
    review_restart,
    unresolved_validation,
)
from .preparation import bind_continuation_resources

if TYPE_CHECKING:
    from typing import Protocol

    from pyscf_agent.executors import TaskExecutor

    _BuildPath = Callable[
        [StudyPlan, Payload, list[Payload], Payload, Payload | None], Payload | None
    ]
    _Evaluate = Callable[[Payload, Payload, list[Payload]], Payload]
    _Merge = Callable[[Payload, Payload, Payload, list[Payload], list[Payload], Payload], Payload]

    class _WriteArtifact(Protocol):
        def __call__(
            self, path: Path, payload: Payload, /, *, kind: str, description: str,
        ) -> Payload: ...

    class _RestartDependencies(Protocol):
        _path_restart_builder: _BuildPath
        _path_restart_evaluator: _Evaluate
        _path_restart_merger: _Merge
        _path_analyzer: Callable[[Payload], Payload]
        _task_executor: TaskExecutor | None

        @property
        def _study_runner(self) -> Callable[..., StudyReport | Payload]: ...
        @property
        def _write_result_analysis_artifact(self) -> _WriteArtifact: ...
        def _require_report(self, report: Payload) -> Payload: ...
        def _report_payload(self, value: StudyReport | Payload) -> Payload: ...
        def _bind_plan_resources(self, plan: StudyPlan, resource_profile: str | None) -> StudyPlan: ...
        def _attach_parent_lifecycle(self, plan: Payload, lifecycle: Payload) -> Payload: ...
        def _begin_approved_refinement(
            self, report: Payload, *, source: str, case_ids: list[str],
        ) -> Payload: ...

    class _RefinementDependencies(Protocol):
        _path_refinement_builder: _BuildPath

        def _completed_path_refinement_matches(self, report: Payload, candidate: Payload | None) -> bool: ...

    class _EntanglementDependencies(Protocol):
        _entanglement_active_space_builder: Callable[[Payload, Payload], Payload | None]


def _adaptive(report: Payload) -> Payload:
    value = report.get('adaptive')
    return value if isinstance(value, dict) else {}


def _path_inputs(adaptive: Payload) -> tuple[list[Payload], Payload | None]:
    decisions = adaptive.get('decision_log')
    options = adaptive.get('options')
    return (
        decisions if isinstance(decisions, list) else [],
        options if isinstance(options, dict) else None,
    )


def run_result_path_restarts(
    self: _RestartDependencies,
    report: Dict[str, Any],
    plan: Any,
    path_diagnostics: Dict[str, Any],
    *,
    locale: str = 'en',
    approval: Optional[Dict[str, Any]] = None,
    resource_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Retry a non-smooth molecular path before proposing method promotion."""
    working: Payload = copy.deepcopy(self._require_report(report))
    result: Payload = {
        'status': 'not_required',
        'summary': 'No projected-1RDM continuation restart was required.',
        'report': working,
        'path_diagnostics': copy.deepcopy(path_diagnostics),
        'plans': None,
        'decisions': [],
        'reports': {},
        'validation': None,
        'approval': None,
    }
    if path_diagnostics.get('status') != 'review_required' or not isinstance(plan, dict):
        return result
    anomalies = path_diagnostics.get('anomalies') or []
    if anomalies and all(item.get('kind') in ORBITAL_REVIEW_KINDS for item in anomalies):
        result['summary'] = 'Inspect the optimized orbitals before choosing a continuation direction.'
        return result
    try:
        study_plan = StudyPlan.from_dict(plan)
    except (TypeError, ValueError):
        return dict(
            result, status='unavailable',
            summary='Continuation restart requires the executable refined StudyPlan.',
        )
    if not study_plan.system_type or normalize_system_type(study_plan.system_type) != 'molecular':
        return result

    adaptive = _adaptive(working)
    decision = str(approval.get('decision') or '').strip().lower() if isinstance(approval, dict) else ''
    previous = previous_attempt(adaptive, decision)
    if previous is not None:
        decisions, validation = previous
        return dict(
            result, status='already_attempted',
            summary='Projected-1RDM continuation restart was already attempted for this path anomaly; '
                    'the stored validation is reused.',
            decisions=copy.deepcopy(decisions), validation=copy.deepcopy(validation),
        )

    decision_log, options = _path_inputs(adaptive)
    payload = self._path_restart_builder(study_plan, working, decision_log, path_diagnostics, options)
    if not isinstance(payload, dict):
        return dict(
            result, status='unavailable',
            summary='The path anomaly has no compatible starting 1RDM for both propagation directions; '
                    'method-refinement review is required.',
        )
    proposal = prepare_proposal(
        payload, bind_resources=partial(bind_continuation_resources, self, resource_profile=resource_profile),
    )
    if proposal is None:
        return dict(
            result, status='unavailable',
            summary='No executable projected-1RDM continuation candidates were produced.',
        )
    stop = review_restart(proposal, working, path_diagnostics, decision, previous=adaptive)
    if stop is not None:
        return dict(
            result, status=stop.status, summary=stop.summary, validation=stop.validation,
            plans=copy.deepcopy(proposal.plans), decisions=copy.deepcopy(proposal.decisions),
            approval=proposal.approval,
        )

    lifecycle = self._begin_approved_refinement(
        working, source='path_window_restart_review', case_ids=proposal.case_ids,
    )
    work_dir = working.get('work_dir')
    if not isinstance(work_dir, str) or not work_dir.strip():
        return dict(
            result, status='unavailable',
            summary='Continuation restart requires the parent StudyReport work_dir.',
        )
    root = Path(work_dir).expanduser().resolve()
    reports = _run_branches(
        proposal.plans, lifecycle, root / 'continuation-restarts', locale,
        runner=self._study_runner, task_executor=self._task_executor,
        attach_lifecycle=self._attach_parent_lifecycle, report_payload=self._report_payload,
    )
    merged, checks = _merge_restart_reports(
        working, proposal, reports, decision_log, lifecycle,
        evaluate=self._path_restart_evaluator, merge=self._path_restart_merger,
    )
    diagnostics = _persist_restart(
        root, merged, reports, payload, checks,
        analyze=self._path_analyzer, write=self._write_result_analysis_artifact,
    )
    return dict(
        result, status=checks.get('status') or 'review_required',
        summary=checks.get('summary') or 'Projected-1RDM continuation restart completed.',
        report=merged, path_diagnostics=diagnostics,
        plans=copy.deepcopy(proposal.plans), decisions=copy.deepcopy(proposal.decisions),
        reports=copy.deepcopy(reports), validation=copy.deepcopy(checks),
        approval=copy.deepcopy(proposal.approval),
    )


def _run_branches(
    plans: Branches,
    lifecycle: Payload,
    restart_root: Path,
    locale: str,
    *,
    runner: Callable[..., StudyReport | Payload],
    task_executor: TaskExecutor | None,
    attach_lifecycle: Callable[[Payload, Payload], Payload],
    report_payload: Callable[[StudyReport | Payload], Payload],
) -> Branches:
    reports: Branches = {}
    for direction in ('left', 'right'):
        plan = plans.get(direction)
        if not isinstance(plan, dict):
            continue
        kwargs: Payload = {
            'work_dir': str(restart_root),
            'locale': locale,
            'resume': False,
            'task_executor': task_executor,
            'batch_independent': False,
        }
        profile = plan['resource_policy'].get('resource_profile')
        if profile:
            kwargs['resource_profile'] = profile
        branch = StudyPlan.from_dict(attach_lifecycle(plan, lifecycle))
        reports[direction] = report_payload(runner(branch, **kwargs))
    return reports


def _merge_restart_reports(
    report: Payload,
    proposal: RestartProposal,
    reports: Branches,
    decision_log: list[Payload],
    lifecycle: Payload,
    *,
    evaluate: _Evaluate,
    merge: _Merge,
) -> tuple[Payload, Payload]:
    if 'left' in reports and 'right' in reports:
        left, right = reports['left'], reports['right']
        validation = evaluate(left, right, proposal.decisions)
        merged = merge(report, left, right, decision_log, proposal.decisions, validation)
    else:
        validation = unresolved_validation(
            'review_required', proposal.case_ids,
            'Both continuation branches must complete before a replacement can be accepted.',
        )
        merged = report

    adaptive = copy.deepcopy(_adaptive(merged))
    adaptive['decision_log'] = decision_log
    proposal.record_plans(adaptive)
    adaptive['path_window_restart_reports'] = copy.deepcopy(reports)
    adaptive['path_window_restart_validation'] = copy.deepcopy(validation)
    if proposal.approval is not None:
        adaptive['path_window_restart_review'] = {
            'schema': proposal.approval['schema'],
            'decision': 'approve',
        }
        adaptive['path_window_restart_approval'] = {
            **copy.deepcopy(proposal.approval),
            'status': 'completed',
            'decision': 'approve',
        }
    merged['adaptive'] = adaptive
    merged['lifecycle'] = copy.deepcopy(lifecycle)
    return merged, validation


def _persist_restart(
    root: Path,
    report: Payload,
    reports: Branches,
    payload: Payload,
    validation: Payload,
    *,
    analyze: Callable[[Payload], Payload],
    write: _WriteArtifact,
) -> Payload:
    """Archive both branches, then publish refreshed diagnostics and current validation."""
    restart_root = root / 'continuation-restarts'
    plan_artifact = write(
        restart_root / 'adaptive-path-window-restart-plan.json',
        payload,
        kind='adaptive-path-window-restart-plan',
        description='Bidirectional same-method continuation candidates using projected one-particle density matrices',
    )
    validation_artifact = write(
        restart_root / 'adaptive-path-window-restart-validation.json',
        validation,
        kind='adaptive-path-window-restart-validation',
        description='Consistency checks for independently restarted local path candidates',
    )
    artifacts = list(report.get('artifacts') or [])
    for branch in reports.values():
        artifacts.extend(branch.get('artifacts') or [])
    artifacts.extend((plan_artifact, validation_artifact))
    report['artifacts'] = artifacts

    diagnostics = analyze(report)
    report['adaptive']['path_diagnostics'] = copy.deepcopy(diagnostics)
    report['scan_path_diagnostics'] = copy.deepcopy(diagnostics)
    report['adaptive']['workflow'] = build_report_workflow(report, analysis_requested=True)
    current = write(
        root / 'adaptive-path-window-restart-validation.json',
        validation,
        kind='adaptive-path-window-restart-validation',
        description='Current bidirectional continuation validation state',
    )
    report['artifacts'] = [
        artifact
        for artifact in report.get('artifacts') or []
        if not (isinstance(artifact, dict) and artifact.get('path') == current['path'])
    ] + [current]
    write(
        StudyStore(root).adaptive_report_path,
        report,
        kind='adaptive-study-report',
        description='Adaptive study report updated after continuation review',
    )
    return diagnostics


def build_result_path_refinement(
    self: _RefinementDependencies,
    report: Dict[str, Any],
    plan: Any,
    path_diagnostics: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if path_diagnostics.get('status') != 'review_required' or not isinstance(
        plan, dict
    ):
        return None
    adaptive = _adaptive(report)
    full_plan = (
        adaptive.get('refined_plan')
        if isinstance(adaptive.get('refined_plan'), dict)
        else None
    )
    analysis_plan = full_plan or plan
    try:
        study_plan = StudyPlan.from_dict(analysis_plan)
    except (TypeError, ValueError):
        return None
    if not study_plan.system_type or normalize_system_type(study_plan.system_type) != 'molecular':
        return None
    decisions, options = _path_inputs(adaptive)
    try:
        result = self._path_refinement_builder(
            study_plan,
            report,
            decisions,
            path_diagnostics,
            options,
        )
    except (TypeError, ValueError):
        return None
    if self._completed_path_refinement_matches(report, result):
        return None
    return result


def _completed_path_refinement_matches(
    report: Dict[str, Any],
    candidate: Any,
) -> bool:
    """Return true when the same local CASSCF window already succeeded."""

    if not isinstance(candidate, dict):
        return False
    adaptive = _adaptive(report)
    previous_plan = adaptive.get('path_refinement_plan')
    previous_report = adaptive.get('path_refinement_report')
    candidate_plan = candidate.get('path_refinement_plan')
    if not (
        isinstance(previous_plan, dict)
        and isinstance(previous_report, dict)
        and isinstance(candidate_plan, dict)
    ):
        return False

    def contract(plan_payload: Dict[str, Any]) -> List[Any]:
        rows = []
        for case in plan_payload.get('cases') or []:
            if not isinstance(case, dict):
                continue
            request = case.get('request')
            if not isinstance(request, dict):
                request = {}
            active_space = request.get('active_space')
            if not isinstance(active_space, dict):
                active_space = {}
            rows.append(
                (
                    str(case.get('case_id') or ''),
                    str(request.get('method') or request.get('solver') or '')
                    .strip()
                    .lower(),
                    active_space.get('ncas'),
                    active_space.get('nelecas'),
                )
            )
        return rows

    candidate_rows = contract(candidate_plan)
    if contract(previous_plan) != candidate_rows:
        return False
    completed_rows = {
        str(row.get('case_id')): str(row.get('status') or '').strip().lower()
        for row in previous_report.get('comparison_table') or []
        if isinstance(row, dict) and row.get('case_id') is not None
    }
    case_ids = [item[0] for item in candidate_rows]
    return bool(case_ids) and all(
        completed_rows.get(case_id) == 'succeeded' for case_id in case_ids
    )


def build_result_entanglement_active_space(
    self: _EntanglementDependencies,
    report: Dict[str, Any],
    plan: Any,
) -> Optional[Dict[str, Any]]:
    if not isinstance(plan, dict):
        return None
    try:
        return self._entanglement_active_space_builder(plan, report)
    except (TypeError, ValueError):
        return None
