# 2026-06-15 Planner Postprocessing And Wiki Process

Status: promoted to sources on 2026-06-16
Merge targets:

- `agent_knowledge/sources/capability-registry-runtime-boundary.md`
- `agent_knowledge/sources/planner-agent-postprocessing.md`
- `agent_knowledge/sources/ui-design-planner-ui-layout-rules.md`
- `agent_knowledge/sources/model-hamiltonian-builder-template-catalog.md`
- `agent_knowledge/sources/model-hamiltonian-input-contract.md`
- `agent_knowledge/sources/model-hamiltonian-supported-model-operations.md`
- `agent_knowledge/sources/wiki-maintenance-rules.md`

## Rules

- Planner postprocessing should start with a small general-purpose interface
  layer before supporting user-defined reusable functions.
- Built-in plotting should use matplotlib and keep a consistent publication
  style across generated plots.
- Sweep plotting must be generic: users should be able to choose x and y fields
  from available case variables and numeric result columns instead of relying
  on hardcoded domain names such as `U`, `t`, or `energy`.
- Plot artifact paths shown in the Web UI should follow the same relative-path
  convention as other planner artifacts.
- Internal plot spec artifacts should not be surfaced as primary user-facing
  path entries in the Web UI.
- Web UI helper text should stay concise and action-oriented, especially inside
  dense planner and postprocessing panels.
- Planner LLM drafts must preserve existing model Hamiltonian context from the
  seed study spec. If the draft is `system_type="model_hamiltonian"` and omits
  both `base_model_spec` and `base_model_input_file`, the API should inherit the
  seed model context instead of asking for the same model again.
- The planner Web UI should synchronize linked builder input paths into the
  seed StudySpec before sending an LLM draft request.
- Model Hamiltonian energy-like parameters should display the selected
  `energy_unit` wherever users inspect values. This includes builder parameter
  labels, preview text, distance-coupled canvas labels, planner comparison
  tables, TSV exports, and plot axis labels. Electron counts, site ids,
  geometry sizes, and dimensionless distance-function exponents should stay
  unitless.
- Postprocessing should support two-dimensional heatmaps for grid sweeps. Heatmap
  specs use `x` and `y` as the plane coordinates and `color` as the plotted
  numeric observable. Heatmap colorbars use a red-blue diverging colormap with
  zero fixed at the white midpoint.
- Planner UI should mirror the single-calculation task-session pattern. Each
  planner task keeps its own StudySpec, linked model input, work directory,
  run id, planner messages, plan, report, postprocessing specs, and plot
  artifacts. Switching tasks snapshots the current task before restoring the
  selected task.
- Small periodic model-Hamiltonian lattices must preserve wrap bonds even when
  the translated neighbor maps onto a site pair that is already directly bonded.
  For example, 2x2 square and triangular cells need distinct periodic image
  bonds instead of suppressing them as duplicate direct bonds. Self-image bonds
  should still be omitted unless the backend explicitly supports them.
- Periodic lattice auto-generation should also preserve the lattice template's
  allowed sublattice connectivity. Distance-only periodic completion is not
  enough for decorated lattices such as dice, where some same-distance image
  pairs are not legal nearest-neighbor bonds.
- Model-Hamiltonian builder templates should generate lattice bonds through a
  shared offset-distance routine where possible. Templates should provide site
  positions, cell vectors, nearest-neighbor distance, optional sublattice
  `pairFilter`, and optional `indexHint` for bond ordering/modulation instead
  of hand-writing boundary wrap bonds per template.
- Platform capability facts should live in a central runtime registry. Backend
  validation, planner capability snapshots, Web APIs, UI option state, and wiki
  generated capability summaries should derive from that registry instead of
  maintaining separate hardcoded truth tables.
- Capability-registry changes should be covered by audit tests across the
  backend constants, single-calculation UI options, model-Hamiltonian builder
  options, planner postprocessing tools, and planner operation names. These
  tests are drift detectors, not business-logic tests.
- Capability entries should carry an explicit status such as `executable`,
  `design_only`, `planned`, or `reference_only`. The `design_only` status is
  important for builder-visible but backend-nonexecutable systems such as
  Holstein-Hubbard.
- Conversation-derived rules should be captured in `conversation_rules/` first.
  A maintainer can later merge stable notes into `sources/` and recompile the
  main wiki.

## Rationale

- Postprocessing is task dependent, but many tasks share basic visualizations
  such as point-line plots.
- Generic axis selection is more durable than case-by-case logic for individual
  model parameters.
- User instructions such as "sweep U and t" are valid refinements of the current
  model, not requests to define a brand-new model from scratch.
- The model `energy_unit` is metadata, but it is metadata for all energy-like
  model parameters, not only for final energies.
- For signed scientific observables, fixed zero-centered heatmap colors make
  positive and negative regions comparable across plots.
- Planner studies often branch into several independent sweeps or model
  variants, so task sessions should prevent one conversation from overwriting
  another task's state.
- Tiny periodic cells collapse some neighboring images onto the same displayed
  site pair. The bond offset is part of the physical/display identity, so
  filtering only by source-target pair loses valid neighbors.
- For small-cell lattice regression tests, check bond counts, periodic bond
  counts, and degree histograms across every built-in template instead of only
  visual spot checks.
- Offset-based bond generation must preserve existing semantic ordering such as
  SSH strong/weak alternation. When refactoring manual bond loops, add tests for
  both topology and bond `kind` ordering.
- Wiki pages may explain capability rationale and roadmap, but runtime code
  should not depend on compiled wiki output to decide whether a feature is
  executable. The registry is the runtime source of truth.
- Generated capability markdown is a documentation snapshot from the runtime
  registry. Regenerate it from code instead of editing generated capability
  tables by hand.
- Keeping conversation notes out of `sources/` avoids accidentally promoting
  rough or unreviewed rules into planner-retrievable wiki evidence.

## Follow-up

- Decide whether each inbox note should be merged as a new source file or folded
  into an existing source.
- After promotion, run the normal llmwiki compile, curate, and lint flow.
