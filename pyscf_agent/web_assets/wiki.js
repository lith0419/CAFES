'use strict';

// Knowledge text is rendered with DOM nodes only; source references are data, not file links.
function wikiElement(doc, tag, text, className) {
  const node = doc.createElement(tag);
  if (text !== undefined) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function wikiInline(doc, text, options = {}) {
  const span = wikiElement(doc, 'span');
  const known = new Map();
  (options.pages || []).forEach(page => {
    known.set(page.page_id, page); if (page.slug) known.set(page.slug, page);
  });
  const titles = new Map();
  (options.pages || []).forEach(page => {
    if (page.title) titles.set(page.title, titles.has(page.title) ? null : page);
  });
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[\[[^\]]+\]\]|\[[^\]]+\]\([^\s)]+\))/g;
  let offset = 0;
  for (const match of String(text).matchAll(pattern)) {
    span.append(doc.createTextNode(text.slice(offset, match.index)));
    const token = match[0]; let child;
    if (token.startsWith('`')) child = wikiElement(doc, 'code', token.slice(1, -1));
    else if (token.startsWith('**')) child = wikiElement(doc, 'strong', token.slice(2, -2));
    else {
      const wiki = token.startsWith('[[');
      const parts = wiki ? token.slice(2, -2).split('|') : token.match(/^\[([^\]]+)\]\(([^)]+)\)$/).slice(1);
      const target = wiki ? parts[0] : parts[1], label = wiki ? (parts[1] || parts[0]) : parts[0];
      const slug = target.replace(/\.md(?:#.*)?$/, '').split('/').pop();
      const page = known.get(target) || titles.get(target)
        || (!/^[a-z][a-z0-9+.-]*:/i.test(target) && known.get(slug));
      if (page) {
        child = wikiElement(doc, 'a', label); child.href = '../wiki/?page=' + encodeURIComponent(page.page_id);
        if (options.onNavigate) child.addEventListener('click', event => {
          event.preventDefault(); options.onNavigate(page.page_id);
        });
      } else if (!wiki && /^https?:\/\//i.test(target)) {
        try {
          const url = new URL(target);
          if (url.protocol === 'https:' || url.protocol === 'http:') {
            child = wikiElement(doc, 'a', label); child.href = url.href;
            child.target = '_blank'; child.rel = 'noopener noreferrer';
          }
        } catch (_) { /* Invalid links stay readable as text. */ }
      }
      if (!child) child = doc.createTextNode(token);
    }
    span.append(child); offset = match.index + token.length;
  }
  span.append(doc.createTextNode(text.slice(offset)));
  return span;
}

function wikiMarkdown(doc, text, options = {}) {
  const output = wikiElement(doc, 'div', undefined, 'markdown');
  const formatted = (tag, value) => {
    const element = wikiElement(doc, tag); element.append(wikiInline(doc, value, options)); return element;
  };
  const cells = value => value.trim().replace(/^\|/, '').replace(/\|$/, '').split(/(?<!\\)\|/).map(cell => cell.trim().replace(/\\\|/g, '|'));
  const lines = String(text || '').split('\n');
  let paragraph = [], code = null, list = null;
  const flush = () => {
    if (paragraph.length) output.append(formatted('p', paragraph.join('\n')));
    paragraph = []; list = null;
  };
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (/^\s*```/.test(line)) {
      flush();
      if (code !== null) { output.append(wikiElement(doc, 'pre', code.join('\n'))); code = null; }
      else code = [];
    } else if (code !== null) code.push(line);
    else if (!line.trim()) flush();
    else if (line.includes('|') && index + 1 < lines.length && cells(lines[index + 1]).every(cell => /^:?-{3,}:?$/.test(cell))) {
      flush();
      const wrap = wikiElement(doc, 'div', undefined, 'table-scroll'), table = wikiElement(doc, 'table');
      const header = wikiElement(doc, 'tr'); cells(line).forEach(cell => header.append(formatted('th', cell)));
      const head = wikiElement(doc, 'thead'); head.append(header); table.append(head);
      const body = wikiElement(doc, 'tbody'); index++;
      while (index + 1 < lines.length && lines[index + 1].includes('|') && lines[index + 1].trim()) {
        const row = wikiElement(doc, 'tr'); cells(lines[++index]).forEach(cell => row.append(formatted('td', cell))); body.append(row);
      }
      table.append(body); wrap.append(table); output.append(wrap);
    } else if (/^#{1,6}\s+/.test(line)) {
      flush(); output.append(formatted('h' + Math.min(4, line.match(/^#+/)[0].length + 1), line.replace(/^#+\s+/, '')));
    } else if (/^\s*(?:[-*+]|\d+[.)])\s+/.test(line)) {
      const tag = /^\s*\d/.test(line) ? 'ol' : 'ul';
      if (!list || list.tagName.toLowerCase() !== tag) { flush(); list = wikiElement(doc, tag); output.append(list); }
      list.append(formatted('li', line.replace(/^\s*(?:[-*+]|\d+[.)])\s+/, '')));
    } else if (/^>\s?/.test(line)) {
      flush(); output.append(formatted('blockquote', line.replace(/^>\s?/, '')));
    } else if (list && /^\s{2,}\S/.test(line)) {
      list.children[list.children.length - 1].append(doc.createTextNode(' '), wikiInline(doc, line.trim(), options));
    } else { if (list) flush(); paragraph.push(line); }
  }
  flush();
  if (code !== null) output.append(wikiElement(doc, 'pre', code.join('\n')));
  return output;
}

function wikiDiff(before, after) {
  const a = String(before || '').split('\n'), b = String(after || '').split('\n');
  const rows = [];
  let first = 0, lastA = a.length, lastB = b.length;
  while (first < lastA && first < lastB && a[first] === b[first]) {
    rows.push({type: 'context', text: a[first++]});
  }
  while (lastA > first && lastB > first && a[lastA - 1] === b[lastB - 1]) { lastA--; lastB--; }
  const n = lastA - first, m = lastB - first;
  // Bound memory for long imported pages. The fallback still displays every changed line.
  if (!n || !m || n * m > 160000) {
    for (let i = first; i < lastA; i++) rows.push({type: 'remove', text: a[i]});
    for (let j = first; j < lastB; j++) rows.push({type: 'add', text: b[j]});
  } else {
    const lengths = Array.from({length: n + 1}, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) {
      lengths[i][j] = a[first + i] === b[first + j] ? lengths[i + 1][j + 1] + 1
        : Math.max(lengths[i + 1][j], lengths[i][j + 1]);
    }
    let i = 0, j = 0;
    while (i < n || j < m) {
      if (i < n && j < m && a[first + i] === b[first + j]) {
        rows.push({type: 'context', text: a[first + i++]}); j++;
      } else if (j < m && (i === n || lengths[i][j + 1] > lengths[i + 1][j])) {
        rows.push({type: 'add', text: b[first + j++]});
      } else rows.push({type: 'remove', text: a[first + i++]});
    }
  }
  for (let i = lastA; i < a.length; i++) rows.push({type: 'context', text: a[i]});
  return rows;
}

function wikiStatus(item, candidate = false) {
  const status = item.status || (candidate ? 'pending' : 'published');
  return {status, label: {published: 'Published', pending: 'Pending review · not published', approved: 'Approved',
    rejected: 'Rejected', withdrawn: 'Withdrawn', needs_review: 'Needs review · not published'}[status] || status};
}

function wikiOrigin(item) {
  return {builtin: 'Built-in', override: 'Built-in · local revision', local: 'Local entry'}[item.origin] || 'Local entry';
}

function wikiScopeText(scope) {
  if (!scope || typeof scope !== 'object') return 'Scope not recorded';
  const labels = {observation: 'Scoped observation', procedure: 'Procedure', failure: 'Failure experience', hypothesis: 'Hypothesis to verify', case_observation: 'Single-case observation', study_trend: 'Within-Study trend',
    failure_experience: 'Failure experience', workflow_guidance: 'Workflow guidance', method_guidance: 'Method guidance'};
  const kind = scope.kind || scope.type || scope.claim_type;
  const parts = [kind ? (labels[kind] || kind) : '', scope.summary || scope.description || '',
    scope.system_type || '', scope.method || '', scope.provider || '',
    Array.isArray(scope.conditions) ? scope.conditions.join('; ') : scope.conditions || ''].filter(value => typeof value === 'string' && value);
  return parts.join(' · ') || 'See the scope details and check them against the evidence';
}

function createWikiApp(environment) {
  const {document: doc, window: win, fetch: fetchRequest} = environment;
  const el = id => doc.getElementById(id);
  const state = {tab: 'pages', pages: [], candidates: [], selected: null, draft: null,
    dirty: false, busy: false, selectionToken: 0, listToken: 0};
  const node = (tag, text, className) => wikiElement(doc, tag, text, className);
  const markdown = text => wikiMarkdown(doc, text, {pages: state.pages, onNavigate: id => openItem('page', id)});
  const controls = [];

  async function api(action, payload = {}) {
    const response = await fetchRequest('../api/wiki/' + action, {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    let data;
    try { data = await response.json(); }
    catch (_) { throw new Error('The server returned an unreadable response (HTTP ' + response.status + ').'); }
    if (!response.ok) {
      const detail = data.error || data.message || 'Request failed';
      const error = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function message(text = '', kind = '') {
    el('wiki-message').textContent = text;
    el('wiki-message').className = 'notice ' + kind;
    el('wiki-message').hidden = !text;
  }
  function errorMessage(error) {
    message((error.status === 409 ? 'The version has changed; your unsaved edits are kept. Check the latest version and try again.\n' : '')
      + error.message, 'error');
  }
  function canLeave() {
    return !state.busy && (!state.dirty || win.confirm('This candidate has unsaved changes. Discard them and continue?'));
  }
  function button(label, action, className = 'quiet', disabled = () => false) {
    const result = node('button', label, className);
    result.type = 'button';
    result.addEventListener('click', action);
    controls.push({node: result, disabled});
    result.disabled = state.busy || disabled();
    return result;
  }
  function syncControls() {
    controls.forEach(item => { item.node.disabled = state.busy || item.disabled(); });
    el('wiki-refresh').disabled = state.busy;
    el('wiki-detail').setAttribute('aria-busy', String(state.busy));
    const indicator = el('draft-state');
    if (indicator) indicator.textContent = state.dirty ? 'Unsaved changes · save before approving' : 'Reviewing the saved version';
  }
  function setBusy(busy) { state.busy = busy; syncControls(); renderList(); }
  function detailShell(item, candidate) {
    controls.length = 0;
    const root = el('wiki-detail'); root.replaceChildren();
    const header = node('header', undefined, 'detail-header');
    const badges = node('div', undefined, 'badges');
    const status = wikiStatus(item, candidate);
    badges.append(node('span', status.label, 'badge ' + status.status));
    if (!candidate) badges.append(node('span', wikiOrigin(item), 'badge'));
    badges.append(node('span', 'Revision ' + String(item.revision ?? 'not recorded'), 'badge'));
    if (item.needs_review) badges.append(node('span', 'Built-in entry updated · revision needs review', 'badge pending'));
    header.append(badges, node('h2', item.title || 'Untitled entry'), node('p', item.summary || '', 'muted'));
    root.append(header);
    return root;
  }
  function detail(label, content, open = false) {
    const container = node('details'); container.open = open;
    container.append(node('summary', label), content);
    return container;
  }
  function scopeView(item) {
    const result = node('div');
    result.append(node('p', 'Scope: ' + wikiScopeText(item.scope), 'scope-summary'),
      detail('Scope details', node('pre', JSON.stringify(item.scope || {}, null, 2), 'raw-evidence')));
    return result;
  }
  function evidenceView(item) {
    const container = node('div');
    const records = Array.isArray(item.evidence) ? item.evidence : item.evidence ? [item.evidence] : [];
    container.append(node('p', 'These are the source records of the candidate; an analysis is not a verified scientific conclusion.', 'editor-note'));
    if (!records.length && !item.source && !item.analysis_id) container.append(node('p', 'No analysis evidence attached; check the scope against the source.', 'muted'));
    if (item.source) container.append(detail('Source', node('pre', typeof item.source === 'string'
      ? item.source : JSON.stringify(item.source, null, 2), 'raw-evidence')));
    records.forEach((record, index) => {
      const facts = node('dl', undefined, 'evidence-facts');
      for (const [label, value] of [['Analysis snapshot', record.analysis_id], ['Source kind', record.source_kind],
        ['Snapshot hash', record.snapshot_hash]]) if (value != null) {
        facts.append(node('dt', label), node('dd', String(value)));
      }
      container.append(facts, detail('Evidence ' + (index + 1), node('pre', JSON.stringify(record, null, 2), 'raw-evidence')));
    });
    const ids = [...new Set([item.analysis_id, ...records.map(record => record.analysis_id)].filter(Boolean))];
    ids.forEach(id => {
      const output = node('div');
      const load = button('View original analysis snapshot', async () => {
        load.disabled = true; output.replaceChildren(node('p', 'Loading the original analysis…', 'muted'));
        try {
          const {analysis} = await api('get-analysis', {analysis_id: id});
          output.replaceChildren(node('p', 'Snapshot ' + id + ' · ' + (analysis.created_at || 'time not recorded'), 'editor-note'),
            node('p', 'This is the snapshot saved with the analysis; it is not updated by new calculations.', 'editor-note'));
          if (analysis.stale || analysis.freshness === 'stale') output.append(node('p',
            'The source has changed since; this snapshot records a past observation.', 'notice warning'));
          output.append(markdown(typeof analysis.analysis === 'string' ? analysis.analysis : ''),
            detail('Structured report and full snapshot', node('pre', JSON.stringify(analysis, null, 2), 'raw-evidence')));
        } catch (error) { output.replaceChildren(node('p', error.message, 'notice error')); }
        finally { load.disabled = state.busy; }
      });
      container.append(load, output);
    });
    return detail('Original evidence and analysis snapshot', container, true);
  }
  function setLocation(kind, id) {
    const url = new URL(win.location.href);
    url.searchParams.delete('candidate'); url.searchParams.delete('page');
    url.searchParams.set(kind, id);
    win.history.replaceState(null, '', url.toString());
  }
  function selectItem(kind, item) {
    state.selected = {kind, item}; state.dirty = false; state.draft = null;
    state.tab = kind === 'candidate' ? 'candidates' : 'pages';
    setLocation(kind, kind === 'candidate' ? item.candidate_id : item.page_id);
    configureTabs();
    if (kind === 'candidate') renderCandidate(item); else renderPage(item);
    renderList(); syncControls();
  }
  async function openItem(kind, id) {
    if (!canLeave()) return false;
    const token = ++state.selectionToken;
    setBusy(true); message('Loading…');
    try {
      const result = await api(kind === 'candidate' ? 'get-candidate' : 'get-page',
        kind === 'candidate' ? {candidate_id: id} : {page_id: id});
      if (token !== state.selectionToken) return false;
      selectItem(kind, result[kind]); message(); return true;
    } catch (error) { if (token === state.selectionToken) errorMessage(error); return false; }
    finally { if (token === state.selectionToken) setBusy(false); }
  }
  async function mutation(action, payload, accept) {
    if (state.busy) return false;
    ++state.selectionToken;
    setBusy(true); message('Saving…');
    try {
      const result = await api(action, payload);
      accept(result);
      message('Saved.', 'success');
      await refreshLists(false);
      return true;
    } catch (error) { errorMessage(error); return false; }
    finally { setBusy(false); }
  }
  function renderPage(page) {
    const root = detailShell(page, false);
    if (page.needs_review) root.append(node('p',
      'The built-in entry has been updated and its new text is shown. The earlier local revision is kept in the history; review it again and submit a new candidate if needed.', 'notice warning'));
    root.append(markdown(page.body), scopeView(page));
    const actions = node('div', undefined, 'actions');
    actions.append(button('Edit and submit candidate', () => mutation('edit-page', {page_id: page.page_id,
      revision: page.revision}, result => selectItem('candidate', result.candidate)), ''));
    const historyOutput = node('div');
    actions.append(button('View history', async () => {
      historyOutput.replaceChildren(node('p', 'Loading history…', 'muted'));
      try {
        const {history} = await api('history', {page_id: page.page_id});
        historyOutput.replaceChildren(node('h3', 'Revision history'));
        if (!history.length) historyOutput.append(node('p', 'No local revisions yet.', 'muted'));
        history.forEach(item => {
          const entry = node('div', undefined, 'history-item');
          entry.append(node('strong', 'Revision ' + String(item.revision ?? '—') + ' · ' + wikiStatus(item).label),
            node('p', item.withdrawn_at || item.updated_at || item.created_at || '', 'muted'),
            detail(item.title || 'View this revision', markdown(item.body)));
          historyOutput.append(entry);
        });
      } catch (error) { historyOutput.replaceChildren(node('p', error.message, 'notice error')); }
    }));
    if (page.origin !== 'builtin' && page.status !== 'withdrawn') actions.append(button('Withdraw', () => {
      const prompt = page.origin === 'override' ? 'Withdraw this local revision and restore the built-in entry? The history is kept.'
        : 'Withdraw this published entry? It will be removed from the knowledge base; the history is kept.';
      if (win.confirm(prompt)) return mutation('withdraw', {page_id: page.page_id, revision: page.revision},
        result => selectItem('page', result.page));
    }, 'danger'));
    root.append(actions, node('p', page.origin === 'builtin' || page.origin === 'override'
      ? 'Editing creates a local revision candidate. It takes effect only after approval; the packaged entry is not changed.' : 'Edits are reviewed as a candidate and update the published entry only after approval.', 'editor-note'),
    evidenceView(page), historyOutput);
  }
  function draftValues() {
    return {title: el('candidate-title').value, summary: el('candidate-summary').value,
      body: el('candidate-body').value, scopeText: el('candidate-scope').value};
  }
  function changed() {
    state.draft = draftValues();
    const saved = state.selected.item;
    state.dirty = state.draft.title !== (saved.title || '') || state.draft.summary !== (saved.summary || '')
      || state.draft.body !== (saved.body || '') || state.draft.scopeText !== JSON.stringify(saved.scope || {}, null, 2);
    syncControls();
  }
  function diffView(before, after) {
    const diff = node('div', undefined, 'diff');
    wikiDiff(before, after).forEach(line => diff.append(node('div',
      ({add: '+ ', remove: '− ', context: '  '}[line.type]) + line.text, 'diff-line ' + line.type)));
    return diff;
  }
  function showDiff(target, candidate, body, metadata = {}) {
    target.replaceChildren(node('p', '− Base revision (' + String(candidate.base_revision ?? 'new entry')
      + ')   + Candidate', 'editor-note'));
    for (const [label, key] of [['Title', 'title'], ['Summary', 'summary'], ['Scope', 'scope']]) {
      if (!Object.prototype.hasOwnProperty.call(candidate, 'base_' + key)) continue;
      const before = key === 'scope' ? JSON.stringify(candidate.base_scope, null, 2) : candidate['base_' + key];
      const after = key === 'scope' ? (metadata.scopeText ?? JSON.stringify(candidate.scope, null, 2))
        : (metadata[key] ?? candidate[key]);
      if (before !== after) target.append(detail(label + ' changes', diffView(before, after), key !== 'scope'));
    }
    target.append(node('h3', 'Body changes'), diffView(candidate.base_body, body));
  }
  async function saveCandidate() {
    const candidate = state.selected && state.selected.item;
    if (!candidate || state.selected.kind !== 'candidate' || candidate.status !== 'pending' || state.busy) return false;
    const draft = draftValues();
    let scope;
    try {
      scope = JSON.parse(draft.scopeText);
      if (!scope || typeof scope !== 'object' || Array.isArray(scope)) throw new Error('object required');
    } catch (_) { message('The scope must be a valid JSON object. Your other edits are kept.', 'error'); return false; }
    if (!draft.title.trim() || !draft.body.trim()) { message('Enter a title and a body.', 'error'); return false; }
    return mutation('update-candidate', {candidate_id: candidate.candidate_id, revision: candidate.revision,
      title: draft.title, summary: draft.summary, body: draft.body, scope}, result => selectItem('candidate', result.candidate));
  }
  async function reviewCandidate(action) {
    if (state.busy || state.dirty || !state.selected || state.selected.kind !== 'candidate') return false;
    const candidate = state.selected.item;
    if (candidate.status !== 'pending' || candidate.revision == null) return false;
    if (action === 'reject' && !win.confirm('Reject the saved version of this candidate? The candidate and its evidence are kept.')) return false;
    return mutation(action, {candidate_id: candidate.candidate_id, revision: candidate.revision}, result => {
      if (result.page) selectItem('page', result.page);
      else selectItem('candidate', result.candidate);
    });
  }
  function renderCandidate(candidate) {
    const root = detailShell(candidate, true);
    root.append(node('p', candidate.target_page_id
      ? 'Target: ' + candidate.target_page_id + ' · base revision ' + String(candidate.base_revision ?? 'not recorded')
      : 'New entry candidate · added to the knowledge base only after approval', 'editor-note'));
    if (candidate.target_page_id) root.append(button('View the published entry', () => openItem('page', candidate.target_page_id)));
    root.append(node('p', 'Before approving, check that single-case observations are not generalized, failure experience keeps its failure conditions, and every conclusion can be found in the original evidence.', 'notice warning'));
    if (candidate.status !== 'pending') {
      root.append(markdown(candidate.body), scopeView(candidate));
      const comparison = node('div'); showDiff(comparison, candidate, candidate.body);
      root.append(detail('Changes from the base revision', comparison), evidenceView(candidate));
      return;
    }
    const editor = node('div', undefined, 'editor');
    for (const [id, label, value, tag] of [['candidate-title', 'Title', candidate.title, 'input'],
      ['candidate-summary', 'Summary', candidate.summary, 'textarea'], ['candidate-body', 'Body · Markdown', candidate.body, 'textarea']]) {
      const caption = node('label', label); caption.htmlFor = id;
      const field = node(tag); field.id = id; field.value = value || '';
      if (id === 'candidate-body') field.className = 'body-editor';
      controls.push({node: field, disabled: () => false});
      field.addEventListener('input', changed); editor.append(caption, field);
    }
    const advanced = node('div');
    const scopeField = node('textarea'); scopeField.id = 'candidate-scope'; scopeField.rows = 7;
    scopeField.setAttribute('aria-label', 'Scope JSON');
    scopeField.value = JSON.stringify(candidate.scope || {}, null, 2);
    controls.push({node: scopeField, disabled: () => false});
    scopeField.addEventListener('input', changed);
    advanced.append(node('p', 'Keep the system, case, failure conditions and evidence coverage; do not turn a single result into a general rule.', 'editor-note'), scopeField);
    editor.append(node('p', wikiScopeText(candidate.scope), 'scope-summary'), detail('Advanced: edit scope', advanced));
    const preview = node('div'), comparison = node('div');
    preview.append(markdown(candidate.body)); showDiff(comparison, candidate, candidate.body);
    const previewActions = node('div', undefined, 'actions');
    previewActions.append(button('Update preview and changes', () => {
      preview.replaceChildren(markdown(el('candidate-body').value));
      showDiff(comparison, candidate, el('candidate-body').value, draftValues());
    }));
    editor.append(previewActions, node('p', 'The preview supports tables, lists, code, bold text and links to known Wiki pages. HTML is shown as text.', 'editor-note'),
      detail('Body preview', preview), detail('Changes from the base revision', comparison, true));
    root.append(editor, evidenceView(candidate));
    const actions = node('div', undefined, 'actions');
    const indicator = node('span', '', 'draft-state'); indicator.id = 'draft-state';
    actions.append(indicator, button('Save candidate', saveCandidate, '', () => !state.dirty),
      button('Approve saved version', () => reviewCandidate('approve'), '', () => state.dirty || candidate.revision == null),
      button('Reject', () => reviewCandidate('reject'), 'danger', () => state.dirty || candidate.revision == null),
      button('Reload', () => openItem('candidate', candidate.candidate_id)));
    const review = node('div', undefined, 'editor'); review.append(actions); root.append(review);
  }
  function configureTabs() {
    for (const tab of ['pages', 'candidates']) {
      el('tab-' + tab).setAttribute('aria-selected', String(tab === state.tab));
      el('tab-' + tab).className = tab === state.tab ? 'selected' : '';
    }
    const options = state.tab === 'pages' ? [['all', 'All published entries'], ['builtin', 'Built-in entries'],
      ['local', 'Local entries and revisions'], ['needs_review', 'Needs review'], ['withdrawn', 'Withdrawn']]
      : [['pending', 'Pending review'], ['all', 'All candidates'], ['approved', 'Approved'], ['rejected', 'Rejected']];
    el('wiki-filter').replaceChildren(...options.map(([value, label]) => {
      const option = node('option', label); option.value = value; return option;
    }));
    el('wiki-filter').value = state.tab === 'pages' ? 'all' : 'pending';
  }
  function renderList() {
    const candidates = state.tab === 'candidates', filter = el('wiki-filter').value;
    const search = el('wiki-search').value.trim().toLocaleLowerCase();
    const items = (candidates ? state.candidates : state.pages).filter(item => {
      const matches = [item.title, item.summary, item.slug].filter(Boolean).join(' ').toLocaleLowerCase().includes(search);
      if (!matches) return false;
      if (candidates) return filter === 'all' || wikiStatus(item, true).status === filter;
      if (filter === 'withdrawn') return item.status === 'withdrawn';
      if (filter === 'needs_review') return item.needs_review || item.status === 'needs_review';
      return wikiStatus(item).status === 'published' && (filter === 'all' || (filter === 'builtin' ? item.origin === 'builtin' : item.origin !== 'builtin'));
    });
    const list = el('wiki-list'); list.replaceChildren();
    items.forEach(item => {
      const kind = candidates ? 'candidate' : 'page', id = candidates ? item.candidate_id : item.page_id;
      const selected = state.selected && state.selected.kind === kind && state.selected.item[kind + '_id'] === id;
      const entry = node('button', undefined, 'list-item' + (selected ? ' active' : ''));
      entry.type = 'button'; entry.disabled = state.busy;
      entry.setAttribute('aria-pressed', String(Boolean(selected)));
      const status = wikiStatus(item, candidates);
      entry.append(node('strong', item.title || 'Untitled entry'), node('span', (item.summary || '').slice(0, 160), 'excerpt'),
        node('span', status.label, 'badge ' + status.status));
      if (!candidates) entry.append(node('span', wikiOrigin(item), 'badge'));
      entry.addEventListener('click', () => openItem(kind, id)); list.append(entry);
    });
    if (!items.length) list.append(node('p', 'No matching entries.', 'muted'));
    el('list-summary').textContent = items.length + ' entries';
    el('pages-count').textContent = String(state.pages.filter(item => wikiStatus(item).status === 'published').length);
    el('candidates-count').textContent = String(state.candidates.filter(item => item.status === 'pending').length);
  }
  async function refreshLists(showMessage = true) {
    const token = ++state.listToken;
    if (showMessage) message('Refreshing…');
    const results = await Promise.allSettled([api('pages'), api('candidates')]);
    if (token !== state.listToken) return;
    if (results[0].status === 'fulfilled') state.pages = results[0].value.pages;
    if (results[1].status === 'fulfilled') state.candidates = results[1].value.candidates;
    renderList();
    const failures = results.filter(result => result.status === 'rejected');
    if (failures.length) message('Some lists could not be loaded: ' + failures.map(result => result.reason.message).join('; '), 'error');
    else if (showMessage) message();
  }
  async function start() {
    for (const tab of ['pages', 'candidates']) el('tab-' + tab).addEventListener('click', () => {
      state.tab = tab; configureTabs(); renderList();
    });
    el('wiki-search').addEventListener('input', renderList);
    el('wiki-filter').addEventListener('change', renderList);
    el('wiki-refresh').addEventListener('click', () => refreshLists());
    win.addEventListener('beforeunload', event => {
      if (state.dirty || state.busy) { event.preventDefault(); event.returnValue = ''; }
    });
    configureTabs();
    await refreshLists();
    const query = new URL(win.location.href).searchParams;
    if (query.get('candidate')) await openItem('candidate', query.get('candidate'));
    else if (query.get('page')) await openItem('page', query.get('page'));
  }
  return {start, openItem, saveCandidate, reviewCandidate, refreshLists, state};
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {createWikiApp, wikiDiff, wikiMarkdown, wikiStatus, wikiOrigin, wikiScopeText};
} else if (typeof document !== 'undefined') {
  createWikiApp({document, window, fetch: window.fetch.bind(window)}).start().catch(error => {
    const message = document.getElementById('wiki-message');
    message.textContent = error.message; message.className = 'notice error'; message.hidden = false;
  });
}
