"""Reviewed local knowledge layered over the immutable packaged Wiki.

Extraction creates candidates only. Publication is a deterministic transaction
over the reviewed revision; no LLM or repository compiler runs here.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from datetime import datetime, timezone
from importlib import resources
import json
import re
from sqlite3 import Connection
from typing import Any, cast
import uuid

from pyscf_agent.serialization import canonical_json, json_fingerprint, sanitize_result_json

from .store import KnowledgeStore

KnowledgeRecord = dict[str, Any]


class KnowledgeConflictError(ValueError):
    """The reviewed candidate or its target page changed."""


class KnowledgeNotFoundError(KeyError):
    """The requested analysis, candidate or page does not exist."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: object, name: str, *, required: bool = False, limit: int = 100000) -> str:
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(name + ' must be ' + ('nonempty ' if required else '') + 'text')
    return value


def _revision(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError('revision must be a nonnegative integer')
    return value


def _editable(title: object, summary: object, body: object, scope: object) -> KnowledgeRecord:
    if not isinstance(scope, dict):
        raise ValueError('scope must be an object')
    return cast(KnowledgeRecord, json.loads(canonical_json({
        'title': _text(title, 'title', required=True, limit=300),
        'summary': _text(summary, 'summary', limit=4000),
        'body': _text(body, 'body', required=True),
        'scope': scope,
    })))


def _content_hash(page: Mapping[str, Any]) -> str:
    return cast(str, json_fingerprint({key: page.get(key) for key in
                                      ('title', 'summary', 'body', 'scope', 'aliases', 'links')}))


def _load_builtin_pages() -> dict[str, KnowledgeRecord]:
    raw = resources.files('computational_study_agent.knowledge').joinpath(
        'curated_wiki.json').read_text(encoding='utf-8')
    pages: dict[str, KnowledgeRecord] = {}
    for item in json.loads(raw).get('pages', []):
        slug = item['slug']
        page = {key: copy.deepcopy(item.get(key, [] if key in ('aliases', 'links') else ''))
                for key in ('slug', 'title', 'summary', 'body', 'aliases', 'links', 'path')}
        page.update(page_id='builtin:' + slug, origin='builtin', revision=0,
                    status='published', scope={}, evidence=[], needs_review=False)
        page['builtin_base_hash'] = _content_hash(page)
        page['source'] = {'kind': 'packaged', 'path': page['path'],
                          'content_hash': page['builtin_base_hash']}
        pages[page['page_id']] = page
    return pages


def _read(connection: Connection | None, table: str, key: str, value: str) -> KnowledgeRecord:
    _text(value, key, required=True, limit=300)
    row = (connection.execute(f'SELECT payload FROM {table} WHERE {key} = ?', (value,)).fetchone()
           if connection is not None else None)
    if row is None:
        raise KnowledgeNotFoundError(value)
    return cast(KnowledgeRecord, json.loads(row['payload']))


def _read_analysis(connection: Connection | None, analysis_id: str) -> KnowledgeRecord:
    value = _read(connection, 'analyses', 'analysis_id', analysis_id)
    assert connection is not None  # _read raises when the requested analysis is absent.
    value['extraction_completed'] = bool(connection.execute(
        'SELECT extraction_completed FROM analyses WHERE analysis_id = ?', (analysis_id,)
    ).fetchone()[0])
    return value


def _page_map(connection: Connection | None, builtins: dict[str, KnowledgeRecord]) -> dict[str, KnowledgeRecord]:
    pages = copy.deepcopy(builtins)
    if connection is None:
        return pages
    for row in connection.execute('SELECT payload FROM pages'):
        local = json.loads(row['payload'])
        page_id = local['page_id']
        builtin = builtins.get(page_id)
        if page_id.startswith('builtin:'):
            changed = builtin is None or local['builtin_base_hash'] != builtin['builtin_base_hash']
            if local['status'] == 'withdrawn' or changed:
                if builtin is not None:
                    page = copy.deepcopy(builtin)
                    page.update(revision=local['revision'],
                                override_status='withdrawn' if local['status'] == 'withdrawn' else 'needs_review',
                                needs_review=local['status'] != 'withdrawn' and changed)
                    pages[page_id] = page
                else:
                    # Removed baseline pages have no safe replacement to retrieve.
                    local.update(status='needs_review' if local['status'] != 'withdrawn' else 'withdrawn',
                                 needs_review=local['status'] != 'withdrawn')
                    pages[page_id] = local
                continue
        pages[page_id] = local
    return pages


def _require_page(pages: Mapping[str, KnowledgeRecord], page_id: str) -> KnowledgeRecord:
    _text(page_id, 'page_id', required=True, limit=300)
    try:
        return pages[page_id]
    except KeyError:
        raise KnowledgeNotFoundError(page_id) from None


def _pending(connection: Connection, candidate_id: str, revision: object) -> KnowledgeRecord:
    candidate = _read(connection, 'candidates', 'candidate_id', candidate_id)
    if candidate['revision'] != _revision(revision) or candidate['status'] != 'pending':
        raise KnowledgeConflictError('Candidate changed or is no longer pending; reload it before review')
    return candidate


def _write_candidate(connection: Connection, candidate: Mapping[str, Any], *, ordinal: int = 0, new: bool = False) -> None:
    encoded = canonical_json(candidate)
    if new:
        connection.execute('INSERT INTO candidates VALUES (?, ?, ?, ?, ?)',
                           (candidate['candidate_id'], candidate.get('analysis_id'), ordinal,
                            candidate['created_at'], encoded))
    else:
        connection.execute('UPDATE candidates SET payload = ? WHERE candidate_id = ?',
                           (encoded, candidate['candidate_id']))
    connection.execute('INSERT INTO candidate_history VALUES (?, ?, ?)',
                       (candidate['candidate_id'], candidate['revision'], encoded))


def _write_page(connection: Connection, page: Mapping[str, Any]) -> None:
    encoded = canonical_json(page)
    connection.execute('INSERT INTO pages VALUES (?, ?) ON CONFLICT(page_id) DO UPDATE SET payload=excluded.payload',
                       (page['page_id'], encoded))
    connection.execute('INSERT INTO page_history VALUES (?, ?, ?)',
                       (page['page_id'], page['revision'], encoded))


def _snapshot_evidence(snapshot: KnowledgeRecord, references: object) -> list[KnowledgeRecord]:
    if not isinstance(references, list):
        raise ValueError('evidence must be a list')
    checked = []
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {'pointer', 'value'}:
            raise ValueError('evidence entries require pointer and value')
        pointer = reference['pointer']
        if not isinstance(pointer, str) or not any(
            pointer == '/' + key or pointer.startswith('/' + key + '/')
            for key in ('request', 'report', 'analysis')
        ):
            raise ValueError('evidence must refer to the saved request, report or analysis')
        value: Any = snapshot
        try:
            for token in pointer[1:].split('/'):
                if re.search(r'~(?![01])', token):
                    raise ValueError('invalid JSON pointer escape')
                token = token.replace('~1', '/').replace('~0', '~')
                if isinstance(value, list):
                    if not re.fullmatch(r'0|[1-9][0-9]*', token):
                        raise ValueError('invalid JSON pointer index')
                    value = value[int(token)]
                elif isinstance(value, dict):
                    value = value[token]
                else:
                    raise ValueError('JSON pointer traverses a scalar')
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError('evidence pointer does not resolve in the saved snapshot') from exc
        if canonical_json(value) != canonical_json(reference['value']):
            raise ValueError('evidence value differs from the saved snapshot')
        checked.append({'pointer': pointer, 'value': copy.deepcopy(value)})
    return [{'analysis_id': snapshot['analysis_id'], 'snapshot_hash': snapshot['snapshot_hash'],
             'source_kind': snapshot['source_kind'], 'references': checked}]


class KnowledgeService:
    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store if store is not None else KnowledgeStore()

    def list_pages(self) -> list[KnowledgeRecord]:
        builtins = _load_builtin_pages()
        with self.store.transaction() as connection:
            pages = list(_page_map(connection, builtins).values())
        return sorted(pages, key=lambda page: (page['title'].casefold(), page['page_id']))

    def effective_pages(self) -> list[KnowledgeRecord]:
        # A needs-review override is already replaced by the current builtin.
        return [page for page in self.list_pages() if page['status'] == 'published']

    def get_page(self, page_id: str) -> KnowledgeRecord:
        builtins = _load_builtin_pages()
        with self.store.transaction() as connection:
            return _require_page(_page_map(connection, builtins), page_id)

    def list_candidates(self) -> list[KnowledgeRecord]:
        with self.store.transaction() as connection:
            return ([json.loads(row[0]) for row in connection.execute(
                'SELECT payload FROM candidates ORDER BY created_at DESC, candidate_id')]
                if connection is not None else [])

    def get_candidate(self, candidate_id: str) -> KnowledgeRecord:
        with self.store.transaction() as connection:
            return _read(connection, 'candidates', 'candidate_id', candidate_id)

    def save_analysis(self, *, source_kind: object, request: object, report: object, analysis: object) -> KnowledgeRecord:
        _text(source_kind, 'source_kind', required=True, limit=100)
        _text(analysis, 'analysis', required=True, limit=1000000)
        if not isinstance(request, (dict, str)) or not isinstance(report, dict):
            raise ValueError('request must be an object or text and report must be an object')
        # Study "request" is an analysis package, including computed comparison
        # rows. Normalize both source sections so failed/nonfinite observations
        # remain reviewable, and retain their exact paths in the audit warnings.
        normalized, warnings = sanitize_result_json({'request': request, 'report': report})
        payload = json.loads(canonical_json(dict(source_kind=source_kind, request=normalized['request'],
                                                report=normalized['report'], analysis=analysis,
                                                normalization_warnings=warnings)))
        snapshot_hash = json_fingerprint(payload)
        analysis_id = 'analysis:' + snapshot_hash
        payload.update(analysis_id=analysis_id, snapshot_hash=snapshot_hash, created_at=_now())
        with self.store.transaction(write=True) as connection:
            connection.execute('INSERT OR IGNORE INTO analyses (analysis_id, payload) VALUES (?, ?)',
                               (analysis_id, canonical_json(payload)))
            return _read_analysis(connection, analysis_id)

    def get_analysis(self, analysis_id: str) -> KnowledgeRecord:
        with self.store.transaction() as connection:
            return _read_analysis(connection, analysis_id)

    def stage_candidates(self, analysis_id: str, items: object) -> list[KnowledgeRecord]:
        if not isinstance(items, list):
            raise ValueError('candidate items must be a list')
        with self.store.transaction(write=True) as connection:
            snapshot = _read_analysis(connection, analysis_id)
            if snapshot['extraction_completed']:
                return [json.loads(row[0]) for row in connection.execute(
                    'SELECT payload FROM candidates WHERE analysis_id = ? ORDER BY ordinal', (analysis_id,))]
            candidates = []
            for item in items:
                if not isinstance(item, dict) or set(item) - {'title', 'summary', 'body', 'scope', 'evidence'}:
                    raise ValueError('invalid candidate fields')
                editable = _editable(item.get('title'), item.get('summary', ''),
                                     item.get('body'), item.get('scope', {}))
                candidates.append({**editable, 'candidate_id': 'candidate:' + uuid.uuid4().hex,
                                   'status': 'pending', 'revision': 1, 'target_page_id': None,
                                   'base_revision': None, 'base_body': '', 'base_hash': None,
                                   'base_title': '', 'base_summary': '', 'base_scope': {},
                                   'builtin_base_hash': None, 'analysis_id': analysis_id,
                                   'evidence': _snapshot_evidence(snapshot, item.get('evidence', [])),
                                   'source': {'kind': 'analysis', 'analysis_id': analysis_id,
                                              'snapshot_hash': snapshot['snapshot_hash']},
                                   'created_at': _now()})
            # Validate the entire batch before inserting; the marker also records
            # a legitimate empty extraction, so retries never call the LLM again.
            for ordinal, candidate in enumerate(candidates):
                _write_candidate(connection, candidate, ordinal=ordinal, new=True)
            connection.execute('UPDATE analyses SET extraction_completed = 1 WHERE analysis_id = ?',
                               (analysis_id,))
            return candidates

    def create_edit(self, page_id: str) -> KnowledgeRecord:
        builtins = _load_builtin_pages()
        with self.store.transaction(write=True) as connection:
            page = _require_page(_page_map(connection, builtins), page_id)
            if page['status'] == 'needs_review':
                raise KnowledgeConflictError('The packaged target page was removed; create a new local page instead')
            base_hash = _content_hash(page)
            for row in connection.execute('SELECT payload FROM candidates ORDER BY created_at'):
                candidate: KnowledgeRecord = json.loads(row[0])
                if (candidate['status'] == 'pending' and candidate['target_page_id'] == page_id
                        and candidate['base_revision'] == page['revision'] and candidate['base_hash'] == base_hash
                        and candidate['builtin_base_hash'] == page.get('builtin_base_hash')):
                    return candidate
            candidate = {
                **_editable(page['title'], page['summary'], page['body'], page['scope']),
                'candidate_id': 'candidate:' + uuid.uuid4().hex, 'status': 'pending', 'revision': 1,
                'target_page_id': page_id, 'base_revision': page['revision'], 'base_body': page['body'],
                'base_title': page['title'], 'base_summary': page['summary'],
                'base_scope': copy.deepcopy(page['scope']),
                'base_hash': base_hash, 'builtin_base_hash': page.get('builtin_base_hash'),
                'analysis_id': None, 'evidence': copy.deepcopy(page['evidence']),
                'source': {'kind': 'page_edit', 'page_id': page_id, 'base_revision': page['revision'],
                           'base_hash': base_hash}, 'created_at': _now(),
            }
            _write_candidate(connection, candidate, new=True)
            return candidate

    def update_candidate(
        self, candidate_id: str, *, revision: object, title: object, summary: object, body: object, scope: object,
    ) -> KnowledgeRecord:
        editable = _editable(title, summary, body, scope)
        with self.store.transaction(write=True) as connection:
            candidate = _pending(connection, candidate_id, revision)
            candidate.update(editable, revision=candidate['revision'] + 1, updated_at=_now())
            _write_candidate(connection, candidate)
            return candidate

    def approve_candidate(self, candidate_id: str, *, revision: object) -> KnowledgeRecord:
        builtins = _load_builtin_pages()
        with self.store.transaction(write=True) as connection:
            candidate = _pending(connection, candidate_id, revision)
            target = candidate['target_page_id']
            if target:
                if target.startswith('builtin:') and target not in builtins:
                    raise KnowledgeConflictError('The packaged target page was removed')
                current = _require_page(_page_map(connection, builtins), target)
                if (current['revision'] != candidate['base_revision'] or _content_hash(current) != candidate['base_hash']
                        or current.get('builtin_base_hash') != candidate['builtin_base_hash']):
                    raise KnowledgeConflictError('Target page changed; review a fresh edit against its current revision')
                if target.startswith('builtin:'):
                    connection.execute('INSERT OR IGNORE INTO page_history VALUES (?, 0, ?)',
                                       (target, canonical_json(builtins[target])))
            else:
                target = 'local:' + uuid.uuid4().hex
                current = {'slug': target.replace(':', '-'), 'revision': 0, 'aliases': [],
                           'path': 'local-wiki/' + target.replace(':', '-') + '.md'}
            timestamp = _now()
            page = {key: copy.deepcopy(candidate[key]) for key in
                    ('title', 'summary', 'body', 'scope', 'source', 'evidence')}
            page.update(page_id=target, slug=current['slug'], aliases=current['aliases'],
                        links=list(dict.fromkeys(re.findall(r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]', page['body']))),
                        path=current['path'], origin='override' if target.startswith('builtin:') else 'local',
                        revision=current['revision'] + 1, status='published', needs_review=False,
                        builtin_base_hash=candidate.get('builtin_base_hash'),
                        created_at=timestamp, candidate_id=candidate_id)
            _write_page(connection, page)
            candidate.update(status='approved', revision=candidate['revision'] + 1,
                             target_page_id=target, published_revision=page['revision'],
                             approved_at=timestamp, approved_content_hash=_content_hash(page))
            _write_candidate(connection, candidate)
            return page

    def reject_candidate(self, candidate_id: str, *, revision: object) -> KnowledgeRecord:
        with self.store.transaction(write=True) as connection:
            candidate = _pending(connection, candidate_id, revision)
            candidate.update(status='rejected', revision=candidate['revision'] + 1, rejected_at=_now())
            _write_candidate(connection, candidate)
            return candidate

    def withdraw_page(self, page_id: str, *, revision: object) -> KnowledgeRecord:
        _revision(revision)
        builtins = _load_builtin_pages()
        with self.store.transaction(write=True) as connection:
            _require_page(_page_map(connection, builtins), page_id)
            try:
                local = _read(connection, 'pages', 'page_id', page_id)
            except KnowledgeNotFoundError:
                raise ValueError('The installed baseline cannot be withdrawn; only local publications can') from None
            if local['revision'] != revision or local['status'] != 'published':
                raise KnowledgeConflictError('Page changed or is already withdrawn; reload it before review')
            local.update(status='withdrawn', revision=local['revision'] + 1, withdrawn_at=_now())
            _write_page(connection, local)
            return _require_page(_page_map(connection, builtins), page_id)

    def page_history(self, page_id: str) -> list[KnowledgeRecord]:
        builtins = _load_builtin_pages()
        with self.store.transaction() as connection:
            current = _require_page(_page_map(connection, builtins), page_id)
            history = ([json.loads(row[0]) for row in connection.execute(
                'SELECT payload FROM page_history WHERE page_id = ? ORDER BY revision DESC', (page_id,))]
                if connection is not None else [])
            if not history:
                return [current]
            if current.get('needs_review'):
                history[0]['needs_review'] = True
            return history
