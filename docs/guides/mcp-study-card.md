# MCP Apps Study Card

`show_study(study_id)` returns a compact, read-only view of a saved Study. Hosts
that support MCP Apps can show it inline; other clients receive the same data
as structured output and text. Planning, review, execution and analysis stay in
the [workbench](study-workbench.md) and the agent.

## Contents

- Study name, ID, mode, execution status and report status.
- Case counts from the Task state (or the saved plan and report); scheduler job
  counts are shown separately.
- Up to 20 cases with method, basis, CAS size, status, energy and the report's
  convergence flag. The card uses the final method and energy when available.
- The saved review message and flagged scan points, including cases where
  the runner finished and scientific review is still required.
- **Refresh status** calls the app-only tool `refresh_study_view`.
- **Open full workbench** calls `open_workbench` and opens its URL, with a
  visible link as fallback.

Refreshing rereads saved files and checks the executor; it does not collect,
create Runs, approve reviews or advance the Study. During a retry, the shown
energy may be the previous result. There is no automatic polling, and the card
reaches nothing outside the host's MCP bridge.

## Protocol

`show_study` declares `_meta.ui.resourceUri = ui://pyscf-agent/study-v1.html`,
a self-contained `text/html;profile=mcp-app` resource with no external domains.
It uses `ui/initialize`, tool result notifications, `tools/call`,
`ui/open-link`, theme and size notifications, following the
[MCP Apps specification](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx).
Incompatible changes require a new versioned URI.

The protocol and a local browser host have been tested; inline rendering in
Codex has not. If a host does not render the card, use the structured summary
and the `open_workbench` link.

## Browser preview

```sh
.venv/bin/python tools/preview_mcp_study.py --study-id STUDY_ID --work-dir ./runs
```

This starts a temporary local test host that loads the real UI resource in a
sandboxed iframe and submits nothing. To test an installed plugin, add
`--transport-json` with the output of `codex mcp get pyscf-agent --json`. Stop it
with Ctrl-C.
