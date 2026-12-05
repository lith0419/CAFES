"""HTTP adapters for the local Wiki review workflow."""
from __future__ import annotations

import json
import logging
from _thread import LockType
from http import HTTPStatus
from threading import Lock
from typing import Any, Protocol
from weakref import WeakValueDictionary

from pyscf_agent.transport.json import JsonResponse, api_exception_response, json_error, json_response
from pyscf_agent.knowledge.service import KnowledgeService, KnowledgeConflictError, KnowledgeNotFoundError
from pyscf_agent.request_builder.wiki_candidates import validate_candidates


LOGGER = logging.getLogger(__name__)
_EXTRACTION_LOCKS: WeakValueDictionary[str, LockType] = WeakValueDictionary()
_EXTRACTION_LOCKS_GUARD = Lock()


class WikiCandidateBuilder(Protocol):
    def build_wiki_candidates(
        self, snapshot: dict[str, Any], *, existing_pages: list[dict[str, str]],
    ) -> object: ...


def record_analysis(*, source_kind: str, request: Any, report: Any, analysis: Any) -> dict[str, Any]:
    """Store the exact input/output pair used by the server, independent of browser state."""
    if isinstance(request, str):
        try:
            request = json.loads(request)
        except ValueError:
            request = {'text': request}
    return KnowledgeService().save_analysis(
        source_kind=source_kind, request=request, report=report, analysis=analysis,
    )


def _analysis_lock(analysis_id: str) -> LockType:
    with _EXTRACTION_LOCKS_GUARD:
        lock = _EXTRACTION_LOCKS.get(analysis_id)
        if lock is None:
            lock = Lock()
            _EXTRACTION_LOCKS[analysis_id] = lock
        return lock


def extract_candidates(
    service: KnowledgeService, analysis_id: str, builder: WikiCandidateBuilder | None,
) -> dict[str, Any]:
    # A second click must not launch another model call. The database also
    # enforces publication/staging idempotence across server processes.
    with _analysis_lock(analysis_id):
        snapshot = service.get_analysis(analysis_id)
        if snapshot.get('extraction_completed'):
            return {'candidates': service.stage_candidates(analysis_id, []), 'reused': True}
        if builder is None or not callable(getattr(builder, 'build_wiki_candidates', None)):
            raise ValueError('LLM Wiki extraction is unavailable')
        pages = [{'title': p['title'], 'summary': p['summary']} for p in service.effective_pages()]
        items = builder.build_wiki_candidates(snapshot, existing_pages=pages)
        candidates = service.stage_candidates(analysis_id, validate_candidates(snapshot, items))
        return {'candidates': candidates, 'reused': False}


def _request_identifier(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f'{key} must be nonempty text')
    return value


def handle_wiki_request(
    request_body: str | bytes, *, action: str, llm_request_builder: WikiCandidateBuilder | None = None,
    service: KnowledgeService | None = None,
) -> JsonResponse:
    try:
        payload = json.loads(request_body)
        if not isinstance(payload, dict):
            raise ValueError('Wiki request must be an object')
        service = service or KnowledgeService()
        result: dict[str, Any]
        if action == 'pages':
            result = {'pages': service.list_pages()}
        elif action == 'get-page':
            result = {'page': service.get_page(_request_identifier(payload, 'page_id'))}
        elif action == 'candidates':
            result = {'candidates': service.list_candidates()}
        elif action == 'get-candidate':
            result = {'candidate': service.get_candidate(_request_identifier(payload, 'candidate_id'))}
        elif action == 'get-analysis':
            result = {'analysis': service.get_analysis(_request_identifier(payload, 'analysis_id'))}
        elif action == 'extract':
            result = extract_candidates(service, _request_identifier(payload, 'analysis_id'), llm_request_builder)
        elif action == 'edit-page':
            result = {'candidate': service.create_edit(_request_identifier(payload, 'page_id'))}
        elif action == 'update-candidate':
            result = {'candidate': service.update_candidate(
                _request_identifier(payload, 'candidate_id'), revision=payload.get('revision'),
                **{key: payload.get(key) for key in ('title', 'summary', 'body', 'scope')},
            )}
        elif action == 'approve':
            result = {'page': service.approve_candidate(
                _request_identifier(payload, 'candidate_id'), revision=payload.get('revision'),
            )}
        elif action == 'reject':
            result = {'candidate': service.reject_candidate(
                _request_identifier(payload, 'candidate_id'), revision=payload.get('revision'),
            )}
        elif action == 'withdraw':
            result = {'page': service.withdraw_page(
                _request_identifier(payload, 'page_id'), revision=payload.get('revision'),
            )}
        elif action == 'history':
            result = {'history': service.page_history(_request_identifier(payload, 'page_id'))}
        else:
            return json_error(HTTPStatus.NOT_FOUND, 'Unknown Wiki action')
        return json_response(HTTPStatus.OK, result)
    except KnowledgeNotFoundError as exc:
        return json_error(HTTPStatus.NOT_FOUND, str(exc))
    except Exception as exc:
        return api_exception_response(exc, LOGGER, client_errors=(ValueError, TypeError),
                                      conflict_errors=(KnowledgeConflictError,))
