# CAFES Knowledge Wiki

This directory holds the sources of the curated wiki that CAFES retrieves
during planning and interpretation: architecture notes, workflow and approval
rules, model-Hamiltonian and planner rules, method support, and records of
real failures. It is compiled with `llm-wiki-compiler` (`llmwiki`).

```text
agent_knowledge/
  conversation_rules/   inbox of rules found in work sessions, awaiting review
  sources/              maintained source notes
  curated_structure.json  page routes and editorial guidance
  wiki/                 generated pages (do not edit)
  .llmwiki/             compiler state, candidates, lint and review exports (do not edit)
```

Edit only `sources/`, `conversation_rules/` and `curated_structure.json`.
Notes in `conversation_rules/` enter the wiki only after a maintainer merges
them into `sources/`. `llmwiki` 0.9.0 reads Markdown files directly under
`sources/`, so file names carry topic prefixes such as `model-hamiltonian-*`
and `planner-agent-*`.

## Setup

`llmwiki` needs Node.js ≥ 24:

```bash
cd agent_knowledge
npm install
```

The helper scripts reuse the CAFES LLM configuration
([LLM configuration](../docs/guides/llm-configuration.md)); load `llm.env` from
the repository root before entering this directory. Compilation needs a model
with tool calling; if the agent model does not support it, set only
`LLMWIKI_MODEL`. `llmwiki` can also be configured directly, for example with
Ollama:

```bash
export LLMWIKI_PROVIDER=ollama
export LLMWIKI_MODEL=llama3.1
export LLMWIKI_EMBEDDING_MODEL=nomic-embed-text
export OLLAMA_HOST=http://localhost:11434/v1
```

## Updating the runtime wiki

1. Update the source notes (and the `pageGuidance` of a guided page in
   `curated_structure.json`).
2. Optionally generate candidate material for review:

   ```bash
   npm run wiki:compile:review
   npm run wiki:review:list
   npm run wiki:review:bundle   # writes .llmwiki/review-export/review-candidates.{md,html}
   ```

3. Build and check the curated wiki:

   ```bash
   npm run wiki:curate
   node curate_wiki.js --check
   npm run wiki:lint
   ```

`wiki:curate` is deterministic and makes no LLM call. It merges the material
into a small set of action-guide pages, writes review pages to `wiki/concepts/`,
and updates the only runtime export,
`computational_study_agent/knowledge/curated_wiki.json`. The read-only
`--check` command reconstructs the export from `sources/` and
`curated_structure.json` alone, then compares every page with the packaged
copy. This check runs in CI and needs no LLM, compiler cache or npm install.

Give each new page a route in `curated_structure.json`. By default, `source`
matches the heading of a maintained note. When a page combines several notes
or uses a historical name, set `sourceFiles` to the ordered list of Markdown
filenames under `sources/`. For pages with `pageGuidance`, the guidance
supplies the body and `mergeInto` preserves older names as search aliases.
Update the guidance alongside the notes. Missing inputs or broken `seeAlso`
links stop the build before it replaces the current export.

`npm run wiki:compile` writes raw pages into `wiki/` and is meant only for
exploration; run `wiki:curate` afterward before relying on retrieval.

Retrieval ranks pages locally with English scientific terms and passes only
bounded passages to the LLM, never the whole wiki or registry. After a content
change, check the passages actually retrieved, not just the page count. The
export is reread on each retrieval, so no restart is needed; changes to the
Python retrieval code do need a reload.

## Rule extraction

```bash
llmwiki rules extract
llmwiki rules list
llmwiki rules approve <candidate-id>
llmwiki rules export
```

Approved rules can be turned into a compact Codex skill; the wiki remains the
detailed reference.

## Guidelines

- Record new rules in `conversation_rules/`, and merge stable ones into
  `sources/`.
- Write one source file per important design rule or failure case, with a
  concrete example, the rationale and known failure modes.
- Keep implementation facts tied to the current code; update the source first
  when behavior changes, then curate and lint.
