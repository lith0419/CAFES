# Wiki Browsing and Review

Open **Wiki** above **Planner Agent** on the single-task page, or from the
Planner. The `/wiki/` page shows the built-in pages and locally published pages;
pending candidates are labeled amber and published pages green, always with a
text label as well.

## Adding knowledge from an analysis

1. Run **Analyze Results** for a task or saved Study. The analysis and the
   report and request behind it are stored under an immutable analysis ID.
2. Select **Extract and stage Wiki candidates**. The configured LLM proposes up
   to five observations, procedures, failure experiences or hypotheses, each
   with its scope. No calculation is started, and an empty result is valid.
3. Open a candidate in the Wiki, check its conditions, source analysis and
   evidence, and edit it if needed.
4. Approve the saved version to publish it, or reject it. Pending and rejected
   candidates are not used for planning or exposed through MCP.

Extraction is idempotent for a given analysis ID. Artifacts are referenced as
evidence but not opened, executed or downloaded.

A candidate from a single case must keep its conditions, and failed or
unconverged results count as failure experience, not as validated results. A
source pointer does not verify an LLM-generated claim; the reviewer decides.

## Editing existing pages

Choose **Edit and submit candidate** on a page. The copy is edited as a
candidate; the published page changes only when the saved candidate is
approved, without an LLM call. Concurrent edits produce a version conflict
rather than an overwrite.

Approved edits of built-in pages are local overrides; the packaged text and the
revision history are kept. Withdrawing an override restores the built-in page,
and withdrawing a local page removes it from retrieval. If an upgrade changes a
built-in page, its local override is flagged for review and retrieval uses the
new built-in text until then.

## Storage and retrieval

The local Wiki is stored in `$XDG_DATA_HOME/pyscf-agent/wiki`
(`~/.local/share/pyscf-agent/wiki` by default), or in `PYSCF_AGENT_WIKI_DIR`.
It is separate from calculation outputs, not committed or released, and must
be shared by the Web UI, Planner and MCP server.

Published pages are retrieved immediately. Local pages are scored separately
and use a bounded share of the retrieval budget, so the built-in capability
pages stay available. Retrieved local passages include their scope, revision
and source analysis ID; if the conditions do not fit in the budget, the passage
is replaced by a pointer to the full page. The capability registry and backend
validation always take precedence over Wiki text.

The built-in baseline is maintained with the `agent_knowledge` curate and lint
workflow ([LLM Wiki maintenance](../../agent_knowledge/README.md)); reviewing
pages at runtime needs neither Node nor a source checkout.
