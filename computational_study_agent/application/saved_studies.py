"""Saved studies use cases, composed by StudyApplicationService."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from pyscf_agent.paths import study_search_roots
from ..gates.review_actions import StudyReviewActionError, apply_study_review_action
from ..reports import refresh_report_workflow
from ..study_state import read_json
from ..schema import StudyPlan
from pyscf_agent.artifacts import default_artifact_repository


_RETRY_ACTIONS = {
    'increase_recovery_max_cycle', 'increase_dmet_iterations', 'try_fci_recovery',
    'retry_dmet_without_impurity_diis', 'retry_total_spin',
}


def _study_directory(self, study_id: str, work_dir=None) -> Path:
    if not study_id or Path(study_id).name != study_id or study_id in ('.', '..'):
        raise ValueError('study_id must be a single directory name')
    roots = study_search_roots(work_dir)
    root = next(
        (path for path in roots if (path / study_id).is_dir()), roots[0]
    ).resolve()
    directory = (root / study_id).resolve()
    directory.relative_to(root)
    if directory == root:
        raise ValueError('study_id must identify a Study below the work directory')
    return directory


def load_plan(self, study_id: str, *, work_dir=None) -> Dict[str, Any]:
    plan = read_json(self._study_directory(study_id, work_dir) / 'study-plan.json')
    if plan.get('study_id') != study_id:
        raise ValueError('Saved plan belongs to a different Study')
    return plan


def load_report(self, study_id: str, *, work_dir=None) -> Dict[str, Any]:
    """Read a saved report projection without fetching or submitting jobs."""
    directory = self._study_directory(study_id, work_dir)
    adaptive = directory / 'adaptive-study-report.json'
    report = read_json(
        adaptive if adaptive.exists() else directory / 'study-report.json'
    )
    if report.get('study_id') != study_id:
        raise ValueError('Saved report belongs to a different Study')
    # Older retries updated only the top-level queue. Repair the read-only
    # projection without rewriting the saved report or its stage evidence.
    previous = (report.get('adaptive') or {}).get('workflow') or {}
    if (previous.get('stage') in ('recovery_review_required', 'plan_ready')
            and report.get('workflow') and previous != report['workflow']
            and not report.get('pending_review')):
        refresh_report_workflow(report)
    return report


def _save_prepared_plan(self, plan, *, work_dir=None):
    directory = self._study_directory(plan.study_id, work_dir)
    directory.mkdir(parents=True, exist_ok=False)
    default_artifact_repository().write_json(
        directory / 'study-plan.json', plan.to_dict(), kind='study-plan', atomic=True
    )
    default_artifact_repository().write_json(
        directory / 'cost-estimate.json',
        plan.cost_estimate,
        kind='cost-estimate',
        atomic=True,
    )
    return directory


def _saved_report_path(self, study_id, work_dir=None):
    directory = self._study_directory(study_id, work_dir)
    return directory / (
        'adaptive-study-report.json'
        if (directory / 'adaptive-study-request.json').exists()
        or (directory / 'adaptive-study-report.json').exists()
        else 'study-report.json'
    )


def _save_report(self, report, *, work_dir=None):
    path = self._saved_report_path(report['study_id'], work_dir)
    default_artifact_repository().write_json(path, report, kind=path.stem, atomic=True)


def complete_saved_review(self, study_id, *, work_dir=None):
    """The runner has accepted this review; subsequent starts use its saved results."""
    report = self.load_report(study_id, work_dir=work_dir)
    if report.pop('pending_review', None) is not None:
        self._save_report(report, work_dir=work_dir)


def load_study_preparation(self, study_id: str, *, work_dir=None) -> Dict[str, Any]:
    directory = self._study_directory(study_id, work_dir)
    if not directory.is_dir():
        raise FileNotFoundError('Study not found: {0}'.format(study_id))
    if (directory / 'adaptive-study-request.json').is_file():
        request = read_json(directory / 'adaptive-study-request.json')
        result = {
            'study_id': study_id,
            'mode': 'adaptive',
            'study_spec': request.get('study_spec'),
            'options': request.get('adaptive_options'),
            'initial_scan_plan': read_json(
                directory / 'adaptive-initial-scan-plan.json'
            ),
        }
        if (directory / 'study-plan.json').is_file():
            result['plan'] = self.load_plan(study_id, work_dir=work_dir)
        return result
    return {
        'study_id': study_id,
        'mode': 'static',
        'plan': self.load_plan(study_id, work_dir=work_dir),
    }


def start_study(
    self,
    study_id: str,
    *,
    work_dir=None,
    prepared_plan=None,
    locale='en',
    rerun_case_ids=None,
    rerun_statuses=None,
    max_case_attempts=2,
    resource_profile=None,
    grid_round_target=None,
):
    """Start one complete agent invocation; the ordinary runners own every task and stage."""
    from .background import invocation_lock
    from ..execution_receipts import StudyExecutionBusy

    directory = self._study_directory(study_id, work_dir)
    try:
        with invocation_lock(directory) as lock:
            return self._start_saved_study(
                study_id,
                work_dir=work_dir,
                prepared_plan=prepared_plan,
                locale=locale,
                rerun_case_ids=rerun_case_ids,
                rerun_statuses=rerun_statuses,
                max_case_attempts=max_case_attempts,
                resource_profile=resource_profile,
                grid_round_target=grid_round_target,
                lock=lock,
            )
    except StudyExecutionBusy:
        return {'study_id': study_id, 'started': False, 'running': True}


def open_study(self, study_id: str, *, work_dir=None) -> Dict[str, Any]:
    """Read the saved preparation and report without executing or collecting tasks."""
    prepared = self.load_study_preparation(study_id, work_dir=work_dir)
    directory = self._study_directory(study_id, work_dir)
    report = (
        self.load_report(study_id, work_dir=work_dir)
        if self._saved_report_path(study_id, work_dir).is_file()
        else None
    )
    from .retries import refresh_pending_retry
    refresh_pending_retry(directory, (report or {}).get('pending_review'))
    return {**prepared, 'report': report, 'work_dir': str(directory.parent)}


def list_studies(self, *, work_dir=None) -> List[Dict[str, Any]]:
    """Discover saved Studies on disk; do not poll schedulers or create an index."""
    roots = study_search_roots(work_dir)
    if len(roots) > 1:
        # Search each root explicitly so duplicate IDs retain their location.
        entries = []
        for root in roots:
            entries.extend(self._list_studies_in_root(root))
        return sorted(entries, key=lambda entry: entry['study_id'], reverse=True)
    return self._list_studies_in_root(roots[0])


def _study_directories(root: Path) -> List[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (directory for directory in root.iterdir()
         if any((directory / filename).is_file()
                for filename in ('study-plan.json', 'adaptive-study-request.json'))),
        key=lambda path: path.name, reverse=True,
    )


def list_studies_page(self, *, work_dir, limit=20, offset=0, id_filter=None) -> Dict[str, Any]:
    """Read only the requested page of saved reports from one work directory."""
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError('limit must be 1-100 and offset must be nonnegative')
    root = Path(work_dir).resolve()
    directories = _study_directories(root)
    if id_filter is not None:
        directories = [path for path in directories if id_filter(path.name)]
    end = offset + limit
    return {
        'studies': self._list_studies_in_root(root, directories=directories[offset:end]),
        'total': len(directories),
        'next_offset': end if end < len(directories) else None,
    }


def _list_studies_in_root(self, root: Path, *, directories=None) -> List[Dict[str, Any]]:
    root = root.resolve()
    if directories is None:
        directories = _study_directories(root)
    entries = []
    for directory in directories:
        try:
            saved = self.open_study(directory.name, work_dir=str(root))
            plan = saved.get('plan') or saved.get('initial_scan_plan') or {}
            report = saved['report'] or {}
            entries.append(
                {
                    'study_id': directory.name,
                    'name': plan.get('name', directory.name),
                    'mode': saved['mode'],
                    'status': report.get('status', 'prepared'),
                    'work_dir': str(root),
                }
            )
        except (OSError, ValueError, KeyError) as exc:
            entries.append(
                {
                    'study_id': directory.name,
                    'status': 'unreadable',
                    'work_dir': str(root),
                    'error': str(exc),
                }
            )
    return entries


def _start_saved_study(
    self,
    study_id,
    *,
    work_dir,
    prepared_plan,
    locale,
    rerun_case_ids,
    rerun_statuses,
    max_case_attempts,
    resource_profile,
    lock,
    grid_round_target=None,
):
    from .background import launch_study
    from ..costing import require_plan_cost_approval

    directory = self._study_directory(study_id, work_dir)
    work_dir = str(directory.parent)
    prepared = self.load_study_preparation(study_id, work_dir=work_dir)
    if max_case_attempts < 1:
        raise ValueError('max_case_attempts must be at least 1')
    config = self._execution_config
    if config is None:
        description = (
            self._task_executor.describe() if self._task_executor is not None else {}
        )
        if description.get('executor_id') not in (None, 'local', 'local-process'):
            raise ValueError(
                'Background Study execution requires the configured executor connection options'
            )
        config = {
            'execution_target': 'local',
            'local_wall_time_seconds': description.get('wall_time_seconds'),
        }
    report_path = self._saved_report_path(study_id, work_dir)
    saved_report = read_json(report_path) if report_path.exists() else {}
    saved_review = saved_report.get('pending_review') or {}
    use_saved_review = prepared_plan is None and bool(saved_review)
    if use_saved_review and saved_review.get('kind') == 'retry_cases':
        from .retries import _read, _start_retry
        saved_retry = _read(directory, saved_review['action_id'])
        prepared_cases = saved_retry['execution_case_ids']
        prepared_profile = (saved_retry['plan'].get('resource_policy') or {}).get('resource_profile') or 'auto'
        if (rerun_statuses or (rerun_case_ids and set(rerun_case_ids) not in (
                set(prepared_cases), set(saved_retry['action']['case_ids'])))
                or (resource_profile or prepared_profile) != prepared_profile):
            raise ValueError(
                'This Study has a prepared retry of {0}. Start it without a different case, status or '
                'resource selection, or prepare a new retry.'.format(', '.join(prepared_cases))
            )
        return _start_retry(self, directory, saved_review['action_id'], lock, locale=locale)
    if use_saved_review:
        if not saved_review['can_run']:
            raise ValueError('The saved review requires approval before execution')
        prepared_plan = saved_review.get('plan')
        adaptive = saved_report.get('adaptive') or {}
        if (prepared['mode'] == 'adaptive' and isinstance(prepared_plan, dict)
                and prepared_plan.get('_review_kind') == 'refined'
                and adaptive.get('refined_plan') and not adaptive.get('refined_report')
                and not (directory / 'study-state.json').exists()):
            # Also resume approvals saved by older versions, which stored only
            # the CAS subset even though the whole refined stage was unstarted.
            prepared_plan = copy.deepcopy(adaptive['refined_plan'])
            prepared_plan.update(study_id=study_id, _review_kind='refined',
                                 lifecycle=copy.deepcopy(saved_review.get('lifecycle') or {}))
    adaptive_approval = (
        isinstance(prepared_plan, dict) and prepared_plan.get('mode') == 'adaptive'
    )
    if adaptive_approval:
        if prepared_plan.get('study_id') != study_id:
            raise ValueError('Prepared plan belongs to a different Study')
        prepared = prepared_plan
    policy = (prepared.get('study_spec') or prepared.get('plan') or {}).get(
        'resource_policy'
    ) or {}
    resource_profile = resource_profile or policy.get('resource_profile')
    kwargs = {'locale': locale, 'resource_profile': resource_profile}
    if grid_round_target is not None:
        kwargs['grid_round_target'] = grid_round_target
    if use_saved_review and saved_review.get('analysis_approval'):
        request = {'mode': 'analysis', 'kwargs': kwargs, 'review': saved_review}
    elif prepared['mode'] == 'adaptive' and (
        adaptive_approval or (prepared_plan is None and 'plan' not in prepared)
    ):
        if rerun_case_ids or rerun_statuses:
            raise ValueError(
                'Use a reviewed task plan to retry selected adaptive cases'
            )
        if not prepared.get('study_spec'):
            raise ValueError(
                'Historical adaptive input is unavailable; resume with the original StudySpec through the agent API'
            )
        bound = self._bind_spec_resources(
            self._coerce_spec(prepared['study_spec']), resource_profile
        )
        if bound.to_dict() != prepared['study_spec']:
            raise ValueError(
                'Prepare a new adaptive Study to change its saved resource profile'
            )
        request = {
            'mode': 'adaptive',
            'spec': prepared['study_spec'],
            'options': prepared['options'],
            'kwargs': kwargs,
        }
        first_payload = self.build_adaptive_plan(
            prepared['study_spec'],
            options=prepared['options'],
            resource_profile=resource_profile,
        )
        first = StudyPlan.from_dict(first_payload['initial_scan_plan'])
        require_plan_cost_approval(self._bind_plan_resources(first, resource_profile))
        if adaptive_approval:
            request['initial_cost_approved'] = True
    else:
        payload = prepared_plan if prepared_plan is not None else prepared['plan']
        plan, issues = self.validate_plan(payload)
        self._raise_for_issues('study_plan', issues)
        if plan.study_id != study_id:
            raise ValueError('Prepared plan belongs to a different Study')
        require_plan_cost_approval(self._bind_plan_resources(plan, resource_profile))
        normalized = plan.to_dict()
        if isinstance(payload, dict) and payload.get('_review_kind'):
            normalized['_review_kind'] = payload['_review_kind']
        kwargs.update(
            rerun_case_ids=rerun_case_ids,
            rerun_statuses=rerun_statuses,
            max_case_attempts=max_case_attempts,
        )
        request = {'mode': 'static', 'plan': normalized, 'kwargs': kwargs}
    request['consume_review'] = use_saved_review
    launcher = self._study_launcher or launch_study
    return launcher(directory, request, config, lock=lock)


def collect_saved_study(
    self, study_id: str, *, work_dir=None, locale='en'
) -> Dict[str, Any]:
    """Read a completed agent invocation, or recover existing handles after interruption."""
    from .background import invocation_lock

    directory = self._study_directory(study_id, work_dir)
    work_dir = str(directory.parent)
    with invocation_lock(directory):
        prepared = self.load_study_preparation(study_id, work_dir=work_dir)
        # Completed adaptive reports also contain reviewed subset updates.
        # Refreshing them through an older stage plan could replace those results.
        if prepared['mode'] == 'adaptive':
            if (directory / 'study-state.json').exists():
                return self.collect_study(
                    study_id, work_dir=work_dir, locale=locale
                ).to_dict()
            invocation = (
                read_json(directory / 'study-invocation.json')
                if (directory / 'study-invocation.json').exists()
                else {}
            )
            if (invocation.get('finished_at') and not invocation.get('error')
                    and self._saved_report_path(study_id, work_dir).is_file()):
                return self.load_report(study_id, work_dir=work_dir)
            if invocation.get('cancelled') and not any((directory / 'initial-scan').glob('*/study-state.json')):
                raise ValueError('The adaptive Study was cancelled before any stage could be collected.')
            return self.collect_adaptive_study(
                prepared['study_spec'],
                study_id=study_id,
                options=prepared['options'],
                work_dir=work_dir,
                locale=locale,
            )
        return self.collect_study(study_id, work_dir=work_dir, locale=locale).to_dict()


def review_study(
    self,
    study_id: str,
    action_id: str,
    *,
    work_dir=None,
    case_ids=None,
    approval_token=None,
    plan_kind=None,
) -> Dict[str, Any]:
    """Save a review decision without executing it; start later using the Study ID."""
    from .background import invocation_lock

    directory = self._study_directory(study_id, work_dir)
    work_dir = str(directory.parent)
    with invocation_lock(directory):
        return self._review_saved_study(
            study_id,
            action_id,
            work_dir=work_dir,
            case_ids=case_ids,
            approval_token=approval_token,
            plan_kind=plan_kind,
        )


def _check_recovery_selection(state, action_id, case_ids):
    """Recheck the displayed action against the latest saved evidence under the Study lock."""
    from ..gates.presentation import build_report_workflow

    workflow = build_report_workflow(copy.deepcopy(state))
    selected = set(case_ids or ())
    if not selected or not any(
        action['id'] == action_id and selected.issubset(action.get('case_ids') or ())
        for action in workflow['allowed_actions']
    ):
        raise StudyReviewActionError('This recovery action is unavailable for the selected cases. Refresh the Study.')
    return workflow.get('active_plan_kind')


def _review_saved_study(
    self, study_id, action_id, *, work_dir, case_ids, approval_token, plan_kind
):
    prepared = self.load_study_preparation(study_id, work_dir=work_dir)
    directory = self._study_directory(study_id, work_dir)
    plan = prepared.get('plan')
    checkpoint = (
        read_json(directory / 'study-state.json')
        if (directory / 'study-state.json').exists()
        else {}
    )
    if any(
        (case.get('execution') or {}).get('pending')
        for case in (checkpoint.get('cases') or {}).values()
    ):
        raise ValueError('Collect pending runs before preparing a review')
    if (directory / 'study-report.json').exists() or (
        directory / 'adaptive-study-report.json'
    ).exists():
        state = self.load_report(study_id, work_dir=work_dir)
    else:
        state = {
            'study_id': study_id,
            'lifecycle': copy.deepcopy((plan or {}).get('lifecycle') or {}),
        }
    previous_review = state.pop('pending_review', None) or {}
    action_id = str(action_id or '').strip().lower()
    if previous_review.get('kind') == 'retry_cases' and action_id == 'approve_cost_estimate':
        raise StudyReviewActionError(
            'A retry is pending. Review its cost and use start_retry with the saved '
            'action_id and approve_cost=True to approve this retry.'
        )
    recovery = action_id in _RETRY_ACTIONS or action_id in ('expand_active_space', 'promote_casscf_recovery')
    if recovery:
        # Explicit static reruns also exist outside a recovery queue.
        if (action_id == 'retry_total_spin' or (state.get('adaptive') or {}).get('workflow')
                or (state.get('workflow') or {}).get('stage') == 'recovery_review_required'):
            plan_kind = _check_recovery_selection(state, action_id, case_ids) or plan_kind
    if (
        previous_review.get('plan')
        and previous_review['plan'].get('mode') != 'adaptive'
    ):
        plan = previous_review['plan']
    if prepared['mode'] == 'adaptive':
        adaptive = state.get('adaptive') or {}
        plan_kind = plan_kind or adaptive.get('cost_review_plan_kind')
        if not adaptive or plan_kind == 'initial':
            plan = prepared['initial_scan_plan']
            plan_kind = 'initial'
        elif plan_kind:
            from ..gates.review_actions import _PLAN_KEY_BY_KIND

            plan = adaptive.get(_PLAN_KEY_BY_KIND.get(plan_kind, 'refined_plan'))
    if recovery and prepared.get('plan'):
        # Expansion and promotion must start from the same current parameters
        # as a retry. Approval still consumes the proposed active-space draft.
        plan = prepared.get('plan')
    elif action_id in _RETRY_ACTIONS:
        raise StudyReviewActionError('Recovery requires an executed Study plan.')
    result = self.apply_review_action(
        action_id,
        study_state=state,
        plan=plan,
        case_ids=case_ids,
        approval_token=approval_token,
        plan_kind=plan_kind,
    )
    adaptive_state = result['study_state'].get('adaptive') or {}
    # Before the first refined execution, HF rows are only diagnostic results.
    # Approving CAS cases must not leave the ordinary correlated cases behind
    # and merge a two-case refinement into an apparently completed HF scan.
    if (action_id == 'approve_active_space'
            and result['workflow'].get('active_plan_kind') == 'refined'
            and adaptive_state.get('refined_plan')
            and not adaptive_state.get('refined_report')
            and not (directory / 'study-state.json').exists()):
        from ..gates.evaluators import active_space_approval_items
        from ..gates.presentation import build_report_workflow

        full_plan = copy.deepcopy(adaptive_state['refined_plan'])
        full_plan.update(study_id=study_id, _review_kind='refined')
        full_plan['lifecycle'] = copy.deepcopy(result['lifecycle'])
        if ((result['plan'].get('resource_policy') or {}).get('approved')
                and (full_plan.get('cost_estimate') or {}).get('approval_required')):
            from ..gates.review_actions import _mark_cost_approved
            # The active-space gate displayed the full stage's cost. Preserve
            # that explicit approval when restoring its complete case list.
            _mark_cost_approved(full_plan)
        result['plan'] = full_plan
        remaining = active_space_approval_items(result['study_state'], 'refined')
        if remaining:
            workflow = build_report_workflow(result['study_state'])
            result.update(can_run=False, status='review_required', workflow=workflow,
                          message=workflow['message'], lifecycle=workflow['lifecycle'])
        else:
            result['workflow'].update(scope='full',
                                      pending_case_ids=[case['case_id'] for case in full_plan['cases']])
            result['message'] = 'Active spaces approved; the complete refined plan is ready to run.'
            result['workflow']['message'] = result['message']
        adaptive_state['workflow'] = copy.deepcopy(result['workflow'])
        adaptive_state['refined_plan'] = copy.deepcopy(full_plan)
        adaptive_state['refined_plan'].pop('_review_kind', None)
    if action_id in _RETRY_ACTIONS:
        from .retries import _prepare_retry
        from ..retry import RetryAction, saved_revision
        # Existing structured recovery buttons use the same typed retry boundary.
        source = {c['case_id']: c for c in plan['cases']}
        overrides = {}
        for case in result['plan']['cases']:
            old = source[case['case_id']]['request']
            overrides[case['case_id']] = {key: value for key, value in case['request'].items()
                                         if old.get(key) != value}
        action = RetryAction.from_dict({'study_id': study_id, 'case_ids': list(overrides),
            'case_overrides': overrides, 'reason': result['message'],
            'base_study_fingerprint': saved_revision(directory)})
        retry = _prepare_retry(self, action, directory)
        return dict(result, retry_action=retry, kind='retry_cases')
    if prepared['mode'] == 'adaptive' and result.get('study_spec_patch'):
        # Initial cost approval changes the saved adaptive request, not a
        # synthetic static child Study. It is still a draft until started.
        result['plan'] = {
            **prepared,
            'study_spec': copy.deepcopy(prepared['study_spec']),
        }
        for key, value in result['study_spec_patch'].items():
            result['plan']['study_spec'][key] = {
                **result['plan']['study_spec'].get(key, {}),
                **value,
            }
    if result.get('can_run') and isinstance(result.get('plan', {}).get('cases'), list):
        # Do not persist a "ready to run" action that the next click will
        # reject. Use the same contract as submission, after all review edits.
        _validated, issues = self.validate_plan(result['plan'])
        self._raise_for_issues('study_plan', issues)
    saved = {
        **self._review_report_scaffold(plan or prepared.get('initial_scan_plan') or {}),
        **result['study_state'],
        'study_id': study_id,
        'work_dir': str(directory),
    }
    saved['pending_review'] = {
        key: copy.deepcopy(result[key])
        for key in (
            'action_id',
            'status',
            'message',
            'plan',
            'can_run',
            'case_ids',
            'workflow',
            'lifecycle',
            'analysis_approval',
        )
        if key in result
    }
    saved['workflow'] = copy.deepcopy(result['workflow'])
    self._save_report(saved, work_dir=work_dir)
    return result


def apply_review_action(
    self,
    action_id: str,
    *,
    study_state: Optional[Dict[str, Any]] = None,
    plan: Optional[Dict[str, Any]] = None,
    case_ids: Optional[Sequence[str]] = None,
    approval_token: Optional[str] = None,
    plan_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply a displayed Planner review action without UI-owned state changes."""

    return apply_study_review_action(
        action_id,
        study_state=study_state,
        plan=plan,
        case_ids=case_ids,
        approval_token=approval_token,
        plan_kind=plan_kind,
    )


def _saved_case_checkpoints(self, study_id, work_dir=None):
    path = self._study_directory(study_id, work_dir) / 'study-state.json'
    return (read_json(path).get('cases') or {}) if path.exists() else {}
