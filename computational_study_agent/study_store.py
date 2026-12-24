"""Locate and persist the parent documents of a static or adaptive Study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from pyscf_agent.artifacts import default_artifact_repository
from pyscf_agent.schema_contracts import ADAPTIVE_STUDY_REPORT_SCHEMA

from .study_state import local_array_inputs, local_path, local_task_report, read_json


Document = dict[str, Any]


class StaticPreparation(TypedDict):
    study_id: str
    mode: Literal['static']
    plan: Document


class _AdaptiveRequest(TypedDict):
    study_id: str
    mode: Literal['adaptive']
    study_spec: Document | None
    options: Document | None
    initial_scan_plan: Document


class AdaptivePreparation(_AdaptiveRequest, total=False):
    # A reviewed subset may already have been executed under the parent ID.
    plan: Document


StudyPreparation = StaticPreparation | AdaptivePreparation


@dataclass(frozen=True)
class StudyStore:
    """Access one resolved Study directory without creating it or acquiring locks.

    Preparation and report selection are distinct. A saved adaptive request can
    precede the first report. Conversely a historical adaptive report can have
    only an ordinary plan, which is still usable for reviewed task execution.
    """

    directory: Path

    @property
    def plan_path(self) -> Path:
        return self.directory / 'study-plan.json'

    @property
    def request_path(self) -> Path:
        return self.directory / 'adaptive-study-request.json'

    @property
    def preview_path(self) -> Path:
        return self.directory / 'adaptive-initial-scan-plan.json'

    @property
    def adaptive_report_path(self) -> Path:
        return self.directory / 'adaptive-study-report.json'

    def report_path(self, supplied_report: Document | None = None) -> Path:
        # A direct active-space review also has an "adaptive" section. Only
        # the schema identifies an incoming adaptive report before it exists.
        adaptive = self.adaptive_report_path
        if adaptive.exists() or (supplied_report or {}).get('schema') == ADAPTIVE_STUDY_REPORT_SCHEMA:
            return adaptive
        # Reopen a legacy static result in place. A fresh request needs an
        # adaptive destination even when its first report is just a review.
        static = self.directory / 'study-report.json'
        if not static.exists() and self.request_path.is_file():
            return adaptive
        return static

    def has_preparation(self) -> bool:
        return self.plan_path.is_file() or self.request_path.is_file()

    def has_initial_checkpoint(self) -> bool:
        return any((self.directory / 'initial-scan').glob('*/study-state.json'))

    def load_plan(self, study_id: str) -> Document:
        plan: Document = read_json(self.plan_path)
        if plan.get('study_id') != study_id:
            raise ValueError('Saved plan belongs to a different Study')
        directory = self.directory.resolve()
        for case in plan.get('cases') or []:
            if isinstance(case, dict):
                local_array_inputs(case, directory)
        return plan

    def load_request(self) -> Document:
        request: Document = read_json(self.request_path)
        return request

    def load_preparation(self, study_id: str) -> StudyPreparation:
        if not self.directory.is_dir():
            raise FileNotFoundError('Study not found: {0}'.format(study_id))
        if not self.request_path.is_file():
            return {'study_id': study_id, 'mode': 'static', 'plan': self.load_plan(study_id)}
        request = self.load_request()
        prepared: AdaptivePreparation = {
            'study_id': study_id,
            'mode': 'adaptive',
            'study_spec': request.get('study_spec'),
            'options': request.get('adaptive_options'),
            'initial_scan_plan': read_json(self.preview_path),
        }
        if self.plan_path.is_file():
            prepared['plan'] = self.load_plan(study_id)
        return prepared

    def load_report(self, study_id: str, *, allow_legacy_review: bool = False) -> Document:
        report: Document = read_json(self.report_path())
        # Older approval projections stored only the pending action. They can
        # be inspected or cleared, but cannot stand in for a full Study report.
        if (allow_legacy_review and 'study_id' not in report and 'cases' not in report
                and isinstance(report.get('pending_review'), dict)):
            return report
        if report.get('study_id') != study_id:
            raise ValueError('Saved report belongs to a different Study')
        return self._report_paths(report, saving=False)

    def _report_paths(self, report: Document, *, saving: bool) -> Document:
        """Project Study-owned files only. Leave remote job and provider evidence intact."""
        directory = self.directory.resolve()
        origin = directory if saving else Path(report.get('work_dir') or directory)

        def reference(item: Document, field: str) -> Document:
            raw = item.get(field)
            if not isinstance(raw, str) or not raw:
                return item
            path = Path(raw)
            if path.is_absolute():
                if not path.is_relative_to(origin):
                    return item  # External artifacts remain subject to the reader's containment checks.
                path = path.relative_to(origin)
            value = str(path) if saving else str(local_path(directory, str(path)))
            return {**item, field: value}

        view = {**report, 'work_dir': '.' if saving else str(directory)}
        if report.get('artifacts'):
            view['artifacts'] = [reference(item, 'path') for item in report['artifacts']]
        if report.get('execution'):
            view['execution'] = reference(report['execution'], 'checkpoint')
        if report.get('cases'):
            cases = []
            for case in report['cases']:
                row = dict(case)
                if row.get('execution'):
                    row['execution'] = reference(row['execution'], 'receipt_path')
                if row.get('task_reference'):
                    row['task_reference'] = reference(row['task_reference'], 'checkpoint')
                if not saving:
                    local_array_inputs(row, directory)
                if not saving and isinstance(row.get('task_report'), dict):
                    row['task_report'] = local_task_report(row['task_report'], directory, report['study_id'])
                cases.append(row)
            view['cases'] = cases
        return view

    def save_request(self, request: Document, *, description: str = '') -> None:
        default_artifact_repository().write_json(
            self.request_path, request, kind='adaptive-request-manifest', description=description,
        )

    def save_report(self, report: Document, *, description: str = '') -> Document:
        path = self.report_path(report)
        artifact: Document = default_artifact_repository().write_json(
            path, self._report_paths(report, saving=True), kind=path.stem, description=description, atomic=True,
        )
        return artifact
