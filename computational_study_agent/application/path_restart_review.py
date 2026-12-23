"""Review a bidirectional continuation against the exact plans and budget shown."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..adaptive.refinement import path_window_restart_approval
from ..costing import approve_plan_cost, bind_continuation_budget, same_approval
from ..gates.presentation import build_report_workflow

Payload = dict[str, Any]
Branches = dict[str, Payload]


@dataclass(frozen=True)
class RestartProposal:
    plans: Branches
    decisions: list[Payload]
    approval: Payload | None

    @property
    def case_ids(self) -> list[str]:
        return [
            str(item['case_id'])
            for item in self.decisions
            if isinstance(item, dict) and item.get('case_id') is not None
        ]

    def record_plans(self, adaptive: Payload) -> None:
        adaptive['path_window_restart_plans'] = deepcopy(self.plans)
        adaptive['path_window_restart_decisions'] = deepcopy(self.decisions)


@dataclass(frozen=True)
class ReviewStop:
    status: Literal['approval_required', 'skipped']
    summary: str
    validation: Payload | None = None


def previous_attempt(
    adaptive: Payload, decision: str,
) -> tuple[list[Payload], Payload | None] | None:
    """Reuse a completed attempt, allowing an open review to be revisited."""
    decisions = adaptive.get('path_window_restart_decisions')
    reports = adaptive.get('path_window_restart_reports')
    validation = adaptive.get('path_window_restart_validation')
    decisions = decisions if isinstance(decisions, list) else []
    if decisions and isinstance(reports, dict) and reports:
        return decisions, validation
    if not isinstance(validation, dict):
        return None
    if validation.get('status') in ('approval_required', 'approved') or decision in ('approve', 'skip'):
        return None
    return decisions, validation


def prepare_proposal(
    payload: Payload,
    *,
    bind_resources: Callable[[Payload], None],
) -> RestartProposal | None:
    """Refresh both branches' resource profiles before binding the review budget."""
    plans = payload.get('path_window_restart_plans')
    decisions = payload.get('path_window_restart_decisions') or []
    if not isinstance(plans, dict) or not decisions:
        return None
    for branch in plans.values():
        bind_resources(branch)

    supplied = payload.get('path_window_restart_approval')
    approval: Payload | None = (
        deepcopy(supplied) if isinstance(supplied, dict)
        else path_window_restart_approval(decisions, plans)
    )
    if approval is not None:
        bind_continuation_budget(approval, plans)
        payload['path_window_restart_approval'] = approval
    return RestartProposal(plans, decisions, approval)


def unresolved_validation(
    status: Literal['approval_required', 'skipped', 'review_required'],
    case_ids: list[str],
    summary: str,
) -> Payload:
    return {
        'schema': 'pyscf-agent.path-window-restart-validation.v1',
        'kind': 'path_window_restart_validation',
        'status': status,
        'accepted_case_ids': [],
        'unresolved_case_ids': case_ids,
        'comparisons': [],
        'summary': summary,
    }


def review_restart(
    proposal: RestartProposal,
    report: Payload,
    diagnostics: Payload,
    decision: str,
    *,
    previous: Payload,
) -> ReviewStop | None:
    """Update the working report on a stop. Only a matched approval can grant costs."""
    approval = proposal.approval
    if approval is None:
        return None

    reviewed = same_approval(previous.get('path_window_restart_approval'), approval)
    if reviewed and decision == 'approve':
        # Both directions must fit the review before either can be submitted.
        for direction, branch in proposal.plans.items():
            approve_plan_cost(branch, require_preview_match=True, stage='path_restart_' + direction)
        approval.update(status='approved', decision='approve')
        return None

    stored = previous.get('path_window_restart_review')
    if reviewed and not decision and isinstance(stored, dict) and stored.get('decision') == 'skip':
        approval.update(status='skipped', decision='skip')
        return ReviewStop(
            'skipped', 'Projected-1RDM continuation remains skipped by the stored review decision.'
        )

    saved = report.get('adaptive')
    adaptive = deepcopy(saved) if isinstance(saved, dict) else {}
    skipped = reviewed and decision == 'skip'
    if skipped:
        approval.update(status='skipped', decision='skip')
        validation = unresolved_validation(
            'skipped', approval['case_ids'], 'Projected-1RDM continuation was skipped by review.'
        )
    else:
        proposal.record_plans(adaptive)
        validation = unresolved_validation('approval_required', approval['case_ids'], approval['summary'])

    adaptive['path_window_restart_review'] = {
        'schema': approval['schema'],
        'decision': 'skip' if skipped else 'pending',
    }
    adaptive['path_window_restart_approval'] = deepcopy(approval)
    adaptive['path_window_restart_validation'] = validation
    report['adaptive'] = adaptive
    report['scan_path_diagnostics'] = deepcopy(diagnostics)
    if skipped:
        # Only the nested report carries validation on a skipped review.
        return ReviewStop(
            'skipped',
            'Projected-1RDM continuation was skipped by review; '
            'method-refinement review is the next step.',
        )

    adaptive['workflow'] = build_report_workflow(report, analysis_requested=True)
    return ReviewStop('approval_required', approval['summary'], deepcopy(validation))
