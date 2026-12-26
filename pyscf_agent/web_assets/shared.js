// Pure UI helpers. All mutable task/scientific state stays with its page owner.
globalThis.AgentUI = (() => {
  'use strict';

  // The application may be mounted below a prefix (e.g. /user/ada/proxy/8123/
  // on JupyterHub). This file is always served from <root>/assets/.
  const script = typeof document === 'undefined' ? null : document.currentScript;
  const applicationRoot = script && script.src ? new URL('..', script.src) : null;

  // Turn an application path such as '/api/run' into a URL below that root.
  function appUrl(path) {
    return applicationRoot ? new URL(path.replace(/^\/+/, ''), applicationRoot).href : path;
  }

  function escapeHtml(value) {
    return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function makeRunId() {
    const timestamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-');
    return `${timestamp}-${Math.random().toString(16).slice(2, 10).padEnd(8, '0')}`;
  }

  function makeSessionId(prefix) {
    return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
  }

  function findSession(sessions, id) {
    return sessions.find(item => item.id === id) || null;
  }

  function sessionOptions(sessions, activeId, label, status) {
    return sessions.map((session, index) => {
      const selected = session.id === activeId ? ' selected' : '';
      const text = `${index + 1}. ${label(session)} · ${status(session.status)}`;
      return `<option value="${escapeHtml(session.id)}"${selected}>${escapeHtml(text)}</option>`;
    }).join('');
  }

  // Objects read as their own summary, as a value with its unit, or as "field: value" pairs.
  function cellText(value, nested = false) {
    if (value === null || value === undefined) return '';
    if (Array.isArray(value)) return value.map(item => cellText(item, true)).join(', ');
    if (typeof value !== 'object') return String(value);
    if (typeof value.summary === 'string' && value.summary) return value.summary;
    const keys = Object.keys(value);
    if (keys.length && 'value' in value && keys.every(key => key === 'value' || key === 'unit')) {
      return [value.value, value.unit].map(item => cellText(item)).filter(Boolean).join(' ');
    }
    const text = keys.map(key => `${key}: ${cellText(value[key], true)}`).join('; ');
    return nested ? `(${text})` : text;
  }

  function tableMarkup(headers, rows, {className = '', rowHeaders = false} = {}) {
    const head = headers.length
      ? `<thead><tr>${headers.map(value => `<th>${escapeHtml(value)}</th>`).join('')}</tr></thead>` : '';
    const body = rows.map(row => `<tr>${row.map((value, index) => {
      const tag = rowHeaders && index === 0 ? 'th' : 'td';
      return `<${tag}>${escapeHtml(cellText(value))}</${tag}>`;
    }).join('')}</tr>`).join('');
    return `<table${className ? ` class="${escapeHtml(className)}"` : ''}>${head}<tbody>${body}</tbody></table>`;
  }

  return Object.freeze({appUrl, escapeHtml, makeRunId, makeSessionId, findSession, sessionOptions, cellText, tableMarkup});
})();
