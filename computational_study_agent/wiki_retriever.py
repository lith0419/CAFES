from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+(?:[+.'-][a-zA-Z0-9_]+)*")
_SCIENTIFIC_SYMBOLS = {'u', 'v', 't'}
_SEARCH_STOPWORDS = {
    'a',
    'an',
    'and',
    'are',
    'as',
    'at',
    'be',
    'by',
    'for',
    'from',
    'in',
    'is',
    'of',
    'on',
    'or',
    'the',
    'to',
    'with',
}


@dataclass
class WikiPage:
    title: str
    slug: str
    summary: str
    body: str
    aliases: List[str]
    links: List[str]
    path: str
    origin: str = 'builtin'
    revision: int = 0
    scope: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        return ' '.join([self.title, self.summary, ' '.join(self.aliases), self.body])


@dataclass
class WikiHit:
    page: WikiPage
    score: float
    reasons: List[str]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_wiki_root() -> Path:
    return _repo_root() / 'agent_knowledge'


def _tokenize(text: Any) -> List[str]:
    return [
        token.lower()
        for token in _TOKEN_RE.findall(str(text or ''))
        if (len(token) > 1 or token.lower() in _SCIENTIFIC_SYMBOLS)
        and token.lower() not in _SEARCH_STOPWORDS
    ]


def _scientific_values(value: Any, *, parameter_names: bool = False) -> Iterable[str]:
    """Read scientific values without turning JSON containers into search terms."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {'schema', 'label', 'notes', 'description'} or str(key).endswith(('_file', '_path', '_dir')):
                continue
            if parameter_names and key not in {'name', 'options', 'enabled'}:
                yield str(key)
            yield from _scientific_values(item, parameter_names=parameter_names)
    elif isinstance(value, list):
        for item in value:
            yield from _scientific_values(item, parameter_names=parameter_names)
    elif isinstance(value, str) and not value.startswith('$'):
        yield value


def build_study_wiki_query(goal: str, seed_spec: Optional[Dict[str, Any]] = None) -> str:
    """Project a study into scientific search context, separate from the full LLM seed."""
    seed = seed_spec or {}
    terms = [goal, str(seed.get('objective') or '')]
    terms.append(str(seed.get('system_type') or '').replace('_', ' '))
    terms.extend(_scientific_values(seed.get('observables')))
    size_check = seed.get('lattice_size_convergence')
    if isinstance(size_check, dict) and size_check.get('enabled') is True:
        terms.append('lattice size convergence periodic KUHF finite k-mesh')
    model = seed.get('base_model_spec') or {}
    if isinstance(model, dict):
        for field in ('model', 'preset', 'boundary'):
            terms.extend(_scientific_values(model.get(field)))

    requests = [seed.get('base_task') or {}]
    sweep = seed.get('sweep') or {}
    if isinstance(sweep, dict):
        terms.extend(str(parameter) for parameter in sweep)
        requests.append(sweep)
    design = seed.get('case_design') or {}
    if isinstance(design, dict):
        variables = design.get('variables')
        if isinstance(variables, dict):
            terms.extend(str(parameter) for parameter in variables)
        entries = [design.get('template') or {}]
        for field in ('cases', 'overrides'):
            if isinstance(design.get(field), list):
                entries.extend(design[field])
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            requests.append(entry.get('request_updates') or {})
            variables = entry.get('variables')
            if isinstance(variables, dict):
                terms.extend(str(parameter) for parameter in variables)
            operations = entry.get('operations')
            for operation in operations if isinstance(operations, list) else []:
                if isinstance(operation, dict):
                    for field in ('op', 'parameter'):
                        terms.extend(_scientific_values(operation.get(field)))

    for request in requests:
        if not isinstance(request, dict):
            continue
        for field in ('method', 'basis', 'xc', 'reference'):
            terms.extend(_scientific_values(request.get(field)))
        for field in ('solver', 'active_space', 'density_fitting', 'correlation_diagnostics'):
            value = request.get(field)
            if isinstance(value, dict) and value.get('enabled') is False:
                continue
            if value:
                if field != 'solver':
                    terms.append(field)
                terms.extend(_scientific_values(value, parameter_names=True))
        embedding = request.get('embedding')
        solver = request.get('solver')
        model_dmet = (solver.get('name') if isinstance(solver, dict) else solver) == 'dmet'
        if isinstance(embedding, dict) and (model_dmet or embedding.get('enabled') is True):
            # Model DMET selects its runtime here even with embedding.enabled=false.
            # Retain the provider so retrieval can distinguish its native API.
            terms.extend(_scientific_values(embedding.get('provider')))
    return '\n'.join(dict.fromkeys(term.strip() for term in terms if term.strip()))


def build_analysis_wiki_query(analysis_package: Dict[str, Any], report: Optional[Dict[str, Any]] = None) -> str:
    """Search context for result interpretation: the study, its methods, and what the diagnostics found."""
    package = analysis_package or {}
    terms = [str(package.get(field) or '') for field in ('objective', 'name', 'summary')]
    terms.append(str(package.get('system_type') or '').replace('_', ' '))
    for case in (report or {}).get('cases') or []:
        request = case.get('request') if isinstance(case, dict) else None
        if not isinstance(request, dict):
            continue
        for field in ('method', 'basis', 'reference', 'post_cas'):
            terms.extend(_scientific_values(request.get(field)))
        solver = request.get('solver')
        if solver:
            terms.extend(_scientific_values(solver, parameter_names=True))
        status = (case.get('task_report') or {}).get('execution_status')
        if status and status != 'succeeded':
            terms.append(str(status))
    diagnostics = package.get('scan_path_diagnostics') or {}
    if isinstance(diagnostics, dict):
        terms.append(str(diagnostics.get('summary') or ''))
        for anomaly in diagnostics.get('anomalies') or []:
            if isinstance(anomaly, dict):
                terms.extend(_scientific_values(anomaly.get('kind')))
    return '\n'.join(dict.fromkeys(term.strip() for term in terms if term and term.strip()))


def _clip_passage(text: str, *, max_chars: int, weights: Dict[str, float]) -> str:
    """For an oversized paragraph, keep the best matching window instead of its prefix."""
    if len(text) <= max_chars:
        return text
    marker = '[...]'
    width = max_chars - 2 * len(marker)
    if width <= 0:
        return text[:max(0, max_chars)]
    starts = {0}
    for match in _TOKEN_RE.finditer(text):
        if match.group().lower() in weights:
            starts.add(max(0, min(match.start() - width // 3, len(text) - width)))
    start = max(sorted(starts), key=lambda offset: sum(
        weights.get(token, 0.0) for token in set(_tokenize(text[offset:offset + width]))
    ))
    end = start + width
    return (marker if start else '') + text[start:end] + (marker if end < len(text) else '')


def _compact_body(body: str, *, max_chars: int, query_tokens: Sequence[str] = ()) -> str:
    normalized = re.sub(r'\n{3,}', '\n\n', str(body or '').strip())
    if max_chars <= 0:
        return ''
    if len(normalized) <= max_chars:
        return normalized

    # Keep section headings with selected paragraphs. Rank against the query,
    # then restore document order so the excerpt remains readable.
    passages = []
    headings: List[tuple] = []
    for block in re.split(r'\n\s*\n|(?=^(?:#{1,6}\s|[-*+]\s|\d+[.)]\s))', normalized, flags=re.MULTILINE):
        block = block.strip()
        if not block:
            continue
        for heading in re.finditer(r'^(#{1,6})\s+(.+)$', block, re.MULTILINE):
            level = len(heading.group(1))
            headings = [(depth, text) for depth, text in headings if depth < level]
            headings.append((level, heading.group()))
        context = '\n'.join(text for _depth, text in headings if text not in block)
        passages.append((context, block))
    token_sets = [set(_tokenize(block)) for _heading, block in passages]
    weights = {
        token: math.log((len(passages) + 1) / (1 + sum(token in terms for terms in token_sets))) + 1
        for token in query_tokens
    }
    scores = [sum(weights.get(token, 0.0) for token in terms) for terms in token_sets]
    if not any(scores):
        return _clip_passage(normalized, max_chars=max_chars, weights={})

    selected = {}
    remaining = max_chars
    separator = '\n\n[...]\n\n'
    for index in sorted(range(len(passages)), key=lambda i: (-scores[i], i)):
        if scores[index] <= 0:
            break
        heading, block = passages[index]
        prefix = heading + '\n\n' if heading else ''
        budget = remaining - (len(separator) if selected else 0)
        if budget <= len(prefix) + 2 * len('[...]'):
            continue
        excerpt = prefix + _clip_passage(block, max_chars=budget - len(prefix), weights=weights)
        selected[index] = excerpt
        remaining = budget - len(excerpt)
    return separator.join(selected[index] for index in sorted(selected)) or _clip_passage(
        normalized, max_chars=max_chars, weights=weights,
    )


def _strip_frontmatter(markdown: str) -> str:
    if not markdown.startswith('---\n'):
        return markdown.strip()
    end = markdown.find('\n---\n', 4)
    if end < 0:
        return markdown.strip()
    return markdown[end + 5 :].strip()


def _frontmatter_value(markdown: str, key: str) -> Optional[str]:
    match = re.search(r'^{}:\s+"?([^"\n]+)"?\s*$'.format(re.escape(key)), markdown, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _frontmatter_list(markdown: str, key: str) -> List[str]:
    lines = markdown.splitlines()
    output: List[str] = []
    in_key = False
    for line in lines:
        if line.startswith('{0}:'.format(key)):
            in_key = True
            continue
        if in_key and re.match(r'^[A-Za-z0-9_-]+:', line):
            break
        if in_key:
            match = re.match(r'\s*-\s+"?([^"\n]+)"?\s*$', line)
            if match:
                output.append(match.group(1).strip())
    return output


def _pages_from_export_payload(payload: Dict[str, Any]) -> List[WikiPage]:
    pages = []
    for item in payload.get('pages') or []:
        if not isinstance(item, dict):
            continue
        pages.append(WikiPage(
            title=str(item.get('title') or item.get('slug') or 'Untitled'),
            slug=str(item.get('slug') or ''),
            summary=str(item.get('summary') or ''),
            body=str(item.get('body') or ''),
            aliases=[str(value) for value in item.get('aliases') or []],
            links=[str(value) for value in item.get('links') or []],
            path=str(item.get('path') or ''),
            origin=str(item.get('origin') or 'builtin'),
            revision=int(item.get('revision') or 0),
            scope=item.get('scope') or {},
            evidence=(item['evidence'][0] if isinstance(item.get('evidence'), list) and item['evidence']
                      else item.get('evidence') if isinstance(item.get('evidence'), dict) else {}),
        ))
    return [page for page in pages if page.slug]


def _load_pages_from_packaged_export() -> List[WikiPage]:
    try:
        content = resources.files('computational_study_agent.knowledge').joinpath(
            'curated_wiki.json'
        ).read_text(encoding='utf-8')
    except (FileNotFoundError, ModuleNotFoundError):
        return []
    return _pages_from_export_payload(json.loads(content))


def _load_pages_from_markdown(wiki_root: Path) -> List[WikiPage]:
    concept_dir = wiki_root / 'wiki' / 'concepts'
    if not concept_dir.exists():
        return []
    pages = []
    for page_path in sorted(concept_dir.glob('*.md')):
        markdown = page_path.read_text(encoding='utf-8')
        body = _strip_frontmatter(markdown)
        title = _frontmatter_value(markdown, 'title') or page_path.stem.replace('-', ' ').title()
        summary = _frontmatter_value(markdown, 'summary') or ''
        links = [match.group(1) for match in re.finditer(r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]', body)]
        pages.append(WikiPage(
            title=title,
            slug=page_path.stem,
            summary=summary,
            body=body,
            aliases=_frontmatter_list(markdown, 'aliases'),
            links=links,
            path=str(page_path.relative_to(wiki_root)),
        ))
    return pages


def load_wiki_pages(wiki_root: Optional[Path] = None) -> List[WikiPage]:
    if wiki_root is None:
        from pyscf_agent.knowledge.service import KnowledgeService
        return _pages_from_export_payload({'pages': KnowledgeService().effective_pages()})
    return _load_pages_from_markdown(Path(wiki_root))


def _document_frequencies(pages: Sequence[WikiPage]) -> Dict[str, int]:
    frequencies: Dict[str, int] = {}
    for page in pages:
        for token in set(_tokenize(page.search_text)):
            frequencies[token] = frequencies.get(token, 0) + 1
    return frequencies


def _score_page(page: WikiPage, query_tokens: Sequence[str], frequencies: Dict[str, int], page_count: int) -> WikiHit:
    page_tokens = _tokenize(page.search_text)
    if not page_tokens:
        return WikiHit(page=page, score=0.0, reasons=[])
    counts: Dict[str, int] = {}
    for token in page_tokens:
        counts[token] = counts.get(token, 0) + 1
    title_tokens = set(_tokenize(page.title))
    alias_tokens = set(_tokenize(' '.join(page.aliases)))
    summary_tokens = set(_tokenize(page.summary))
    score = 0.0
    reasons = []
    for token in query_tokens:
        frequency = counts.get(token, 0)
        if not frequency:
            continue
        idf = math.log((page_count + 1) / (1 + frequencies.get(token, 0))) + 1.0
        weight = 1.0
        if token in title_tokens:
            weight += 2.5
        if token in alias_tokens:
            weight += 1.5
        if token in summary_tokens:
            weight += 1.0
        score += weight * idf * (1.0 + math.log(frequency))
        reasons.append(token)
    return WikiHit(page=page, score=score, reasons=sorted(set(reasons)))


def retrieve_wiki_pages(
    prompt: str,
    *,
    top_k: int = 5,
    wiki_root: Optional[Path] = None,
    include_neighbors: bool = True,
) -> List[WikiHit]:
    pages = load_wiki_pages(wiki_root)
    query_tokens = sorted(set(_tokenize(prompt)))
    if not pages or not query_tokens:
        return []
    # Approved experience must not change the IDF/ranking of the built-in rules.
    baseline = [page for page in pages if page.origin != 'local']
    experience = [page for page in pages if page.origin == 'local']
    scope_tokens = set(query_tokens)
    if re.search(r'\bmodel[\s_-]+hamiltonian\b', prompt, flags=re.IGNORECASE):
        scope_tokens.add('model_hamiltonian')

    def matches_scope(page: WikiPage) -> bool:
        if page.origin == 'builtin':
            return True
        for key in ('provider', 'system_type'):
            value = str(page.scope.get(key) or '').lower()
            choices = ({'libdmet', 'libdmet2', 'fcdmft'} if key == 'provider'
                       else {'molecular', 'periodic', 'model_hamiltonian'})
            requested = choices.intersection(scope_tokens)
            if value in choices and requested and value not in requested:
                return False
        return True

    frequencies = _document_frequencies(baseline)
    hits = [
        _score_page(page, query_tokens, frequencies, len(baseline))
        for page in baseline
    ]
    hits = [hit for hit in hits if hit.score > 0 and matches_scope(hit.page)]
    hits.sort(key=lambda hit: (-hit.score, hit.page.title))
    primary = hits[:max(1, top_k)]
    local_frequencies = _document_frequencies(experience)
    local_hits = [_score_page(page, query_tokens, local_frequencies, len(experience)) for page in experience]
    # Scope travels with every excerpt. Prefer experience matching explicit
    # scientific identifiers; never retrieve a different provider/system solely
    # because generic words in its analysis matched the query.
    local_hits = sorted((hit for hit in local_hits if hit.score > 0 and matches_scope(hit.page)),
                        key=lambda hit: (-hit.score, hit.page.title))
    if not include_neighbors:
        return (primary + local_hits[:2])[:max(1, top_k)]
    # Reuse two of the existing neighbor slots instead of increasing the prompt
    # budget or removing the primary capability/limitation pages.
    primary = primary + local_hits[:2]
    by_slug = {page.slug: page for page in pages}
    # A local page may intentionally reuse a title. It must not silently replace
    # the destination of a built-in rule's title links; its slug remains usable.
    by_title: Dict[str, WikiPage] = {}
    for page in baseline + experience:
        by_title.setdefault(page.title.lower(), page)
    selected = {hit.page.slug for hit in primary}
    expanded = list(primary)
    local_count = sum(hit.page.origin == 'local' for hit in expanded)
    for hit in primary:
        for link in hit.page.links:
            linked_page = by_slug.get(link) or by_title.get(link.lower())
            if (linked_page and linked_page.slug not in selected and matches_scope(linked_page)
                    and (linked_page.origin != 'local' or local_count < 2)):
                selected.add(linked_page.slug)
                expanded.append(WikiHit(page=linked_page, score=hit.score * 0.35, reasons=['linked']))
                local_count += linked_page.origin == 'local'
                if len(expanded) >= top_k + 3:
                    return expanded
    return expanded


def _local_prompt_excerpt(page: WikiPage, *, max_chars: int, query_tokens: Sequence[str]) -> str:
    """Charge editable metadata and provenance to the same budget as the body."""
    budget = max(0, max_chars)
    scope = json.dumps(page.scope or {}, ensure_ascii=False)
    scope_budget = min(600, budget // 3)
    scope_complete = len(scope) <= scope_budget
    if not scope_complete:
        scope = scope[:scope_budget] + ' [...]'
    parts = [
        '[Wiki Page: {0}]'.format(page.title[:min(200, budget // 5)]),
        'Human-reviewed local knowledge, revision {0}; applicability: {1}'.format(page.revision, scope),
    ]
    if scope_complete:
        parts.insert(1, 'Summary: ' + page.summary[:min(280, budget // 5)])
    if page.evidence.get('analysis_id'):
        parts.append('Source analysis: ' + str(page.evidence['analysis_id'])[:100])
    if not scope_complete:
        # Omitting conditions while retaining conclusions could broaden a rule.
        # Keep only a pointer to this page when its applicability cannot fit.
        parts.append('Applicability is incomplete. Read the full page before applying this knowledge; '
                     'the finding is omitted from this excerpt.')
    prefix = '\n'.join(parts)[:budget]
    if not scope_complete:
        return prefix
    content = _compact_body(page.body, max_chars=budget - len(prefix) - 1, query_tokens=query_tokens)
    return prefix + ('\n' + content if content else '')


def build_wiki_evidence_pack(
    prompt: str,
    *,
    top_k: int = 5,
    wiki_root: Optional[Path] = None,
    max_chars_per_page: int = 1800,
) -> Dict[str, Any]:
    if top_k <= 0:  # retrieval disabled: the planner receives no wiki evidence
        return {'query': prompt, 'pages': []}
    hits = retrieve_wiki_pages(prompt, top_k=top_k, wiki_root=wiki_root)
    return {
        'query': prompt,
        'pages': [
            {
                'title': hit.page.title,
                'slug': hit.page.slug,
                'summary': hit.page.summary,
                'score': round(hit.score, 4),
                'reasons': hit.reasons,
                'path': hit.page.path,
                'origin': hit.page.origin,
                'revision': hit.page.revision,
                'scope': hit.page.scope,
                'analysis_id': hit.page.evidence.get('analysis_id'),
                'content': _compact_body(hit.page.body, max_chars=max_chars_per_page,
                                         query_tokens=_tokenize(prompt)),
                **({'prompt_excerpt': _local_prompt_excerpt(
                    hit.page, max_chars=max_chars_per_page, query_tokens=_tokenize(prompt),
                )} if hit.page.origin in ('local', 'override') else {}),
            }
            for hit in hits
        ],
    }


def format_wiki_evidence_for_prompt(pack: Dict[str, Any]) -> str:
    pages = pack.get('pages') or []
    if not pages:
        return 'No local wiki rules were retrieved.'
    blocks = [
        'Local PySCF Agent Wiki Rules:',
        'Use these excerpts as planning and interpretation guidance. '
        'Runtime Registry capabilities, input schemas, and backend validation remain authoritative. '
        'Distinguish implemented behavior from heuristics, roadmap proposals, and archived evidence.',
    ]
    for page in pages:
        if 'prompt_excerpt' in page:
            blocks.append(str(page['prompt_excerpt']))
            continue
        blocks.append('\n[Wiki Page: {0}]'.format(page.get('title')))
        if page.get('summary'):
            blocks.append('Summary: {0}'.format(page.get('summary')))
        if page.get('origin') in ('local', 'override'):
            blocks.append('Human-reviewed local knowledge, revision {0}; applicability: {1}'.format(
                page.get('revision'), json.dumps(page.get('scope') or {}, ensure_ascii=False)))
            if page.get('analysis_id'):
                blocks.append('Source analysis: ' + str(page['analysis_id']))
        blocks.append(str(page.get('content') or '').strip())
    return '\n'.join(blocks).strip()
