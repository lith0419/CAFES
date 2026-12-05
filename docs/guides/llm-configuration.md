# Optional LLM Configuration

Preparation, validation, execution and result parsing work without an LLM. To
enable request drafting and result analysis, create a private environment file
in the application working directory, edit it, and load it before starting an
interface:

```bash
pyscf-agent-configure init-llm
source ./llm.env
pyscf-agent-web --no-open-browser
```

The template is the package resource `pyscf_agent/resources/templates/llm.env`.
Generated `llm.env` files have mode `0600`, are ignored by Git, and are
excluded from source and offline bundles. The variables are never copied into
`TaskSpec`, Slurm requests or scientific artifacts.

## What the Study Planner sends

The Planner retrieves Wiki passages that match the goal and the scientific
content of the StudySpec (methods, solvers, options, observables and scan
parameters); labels, file paths and disabled features are not used as search
terms. For long pages, only the matching paragraphs and their headings are
included, within a fixed per-page budget. The prompt contains these passages,
the current Study, the Builder site context and the StudySpec schema. The
capability registry is not sent; the backend uses it to validate the result.

The Planner expects a complete StudySpec. A malformed or incomplete response
gets one correction request; if that fails or the provider is unavailable, the
current draft is kept and no locally guessed scan replaces it. Contract
failures are logged to the Web service's stderr. Restart the service after
Python changes; a browser refresh reloads only the frontend.
