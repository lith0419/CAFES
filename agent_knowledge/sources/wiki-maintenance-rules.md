# Wiki Maintenance Rules

## Scope

This document defines how conversation-derived rules enter the maintained
CAFES wiki.

## Current Design

`agent_knowledge/conversation_rules/` is an inbox for rules discovered during
agent/user work sessions. `agent_knowledge/sources/` contains reviewed source
material that can be compiled or curated into the main wiki.

The installed Web UI also has a runtime Wiki review flow. Results Analysis
produces an immutable source snapshot. Explicit extraction creates pending
candidates, and human approval publishes the exact reviewed version in a local
knowledge database. These records are separate from the repository compiler inbox.

## Runtime Knowledge Review

- Open Wiki above Planner Agent to browse published pages and amber pending candidates.
- Task and Study analyses can produce scoped, evidence-linked candidates on request;
  extraction never launches a calculation and repeated clicks reuse the same snapshot.
- Candidates carry conditions and source fields. Failed calculations can support
  failure experience, not validated success claims. Single cases do not establish
  general rules; distinguish hypotheses from observed evidence.
- Editing existing knowledge creates a revision candidate. Save and preview it
  before approval. Approval publishes that exact revision without another LLM call.
- Approved edits to built-in pages are local overrides. Keep the original and
  revision history; withdrawing the override restores the built-in baseline.
  If a package upgrade changes the baseline, require renewed review.
- Store runtime Wiki data outside the installation and run directories, under
  XDG_DATA_HOME/pyscf-agent/wiki or PYSCF_AGENT_WIKI_DIR. Web and MCP use the same
  configured root. Pending/rejected/withdrawn local pages never enter retrieval.
- Preserve the primary built-in retrieval ranking and prompt budget when adding
  local experience. Cite its scope, revision and source analysis. Wiki approval
  does not alter Registry support or backend validation.

## Rules

- Capture conversation-derived rules in `conversation_rules/` first.
- Periodically merge stable inbox notes into `sources/`.
- Keep rough, contradictory, or unreviewed notes out of `sources/`.
- After source promotion, recompile or curate the wiki and run lint before
  trusting generated pages.
- Runtime code should not read `conversation_rules/`.
- The planner should use compiled wiki evidence only as explanatory or planning
  context; capability execution still depends on backend validation and the
  runtime capability registry.
- Generated capability markdown is a documentation snapshot from code. Regenerate
  it from the registry instead of editing generated capability tables by hand.
- Maintained source notes outrank historical compiler candidates and exports
  during curation. Explicit `pageGuidance` replaces a page body; update that
  guidance together with the reviewed source when its behavior changes.
- Curate deterministically, lint links, then inspect retrieved excerpts from the
  packaged export. Page generation alone does not prove that relevant guidance
  reaches the planner within its passage budget.
- Use English for maintained guidance and constructed retrieval context. Keep
  runtime Registry facts separate from explanatory heuristics, proposals, and
  archived validation evidence. Do not claim proposed benchmarks have passed.

## Promotion Checklist

- Decide whether the rule belongs in an existing source or a new source file.
- Preserve the original rationale or failure case when it explains why the rule
  exists.
- Add or update related-page links.
- If a source changes a runtime behavior rule, make sure code and tests enforce
  it.
- Run the wiki curate/lint flow after source updates.

## Failure Cases

- Conversation notes are assumed to be available to the planner even though they
  were never compiled into the wiki.
- Generated wiki pages are edited directly and overwritten by the next curate
  run.
- Capability tables in wiki text drift away from the runtime registry.

## Related Pages

- [[Wiki Compilation Goals]]
- [[Capability Registry]]
