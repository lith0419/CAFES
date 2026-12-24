# Saved Study Workbench

The Web UI can create a saved Study or open one prepared through MCP or the
Python API. Both show and continue the same saved plan, report and review
workflow from the same output directory; no separate database or scientific
workflow runs in the browser.

## Opening the workbench

With the Codex plugin, ask to open a Study in the workbench. The
`open_workbench(study_id)` tool starts or reuses the Web UI and returns its
`url` (without an ID, the home page and Study list). Once the service runs,
Study tool responses also include `workbench_url`. Opening never runs or
collects calculations.

The service uses the MCP process's Python environment, output root and executor
settings, binds a free port on `127.0.0.1`, and survives MCP reconnects. If a
link stops responding, call `open_workbench` again. State and logs are in
`<work-dir>/.workbench/`. Stop this process before updating an editable
installation and reopen it to load the new code; stopping it does not cancel
calculations.

To start it manually, use the same environment, output root and executor
options as MCP:

```sh
.venv/bin/python -m pyscf_agent.web.server \
  --no-open-browser --port 8765 --work-dir ./runs
```

Open `http://127.0.0.1:8765/computational-study/`, expand **Open a saved Study
or example**, paste the Study ID from `prepare_study` and choose **Open by ID**.
The same panel lists the Studies saved in the work directory, read from local
metadata without polling a scheduler. A link of
the form `/computational-study/?study=STUDY_ID` opens that Study once and then
clears the address, so refreshing starts a new draft. For a remote profile,
start the server with the same `--executor remote --remote PROFILE
--remote-config CONFIG` options as MCP.

## Continuing a saved Study

- **Refresh Status** rereads the saved state and checks the executor.
- Review buttons save a decision through `StudyApplicationService.review_study`;
  the approved plan or selected retry cases are kept when the Study is reopened.
- **Run Plan** calls `start_study`. The agent runs in the background,
  independent of the browser, and enforces the scientific and resource gates.
- **Collect Results** calls `collect_saved_study`; it collects existing work and
  never submits missing tasks.
- **Analyze Results** (with an LLM configured) calls `analyze_study`, which
  saves the diagnostics and review state before the language interpretation.
  Analysis does not authorize further calculations.

Retries keep the Study and Task identities and add a Run only to the retried
Tasks. Requests from the browser carry the Study ID and the action, not a copy
of the plan; the saved inputs are authoritative. Use **New Task** for different
inputs.

## Creating a Study in the browser

Choose **New Task**, set the inputs and execution profile, and select
**Build Plan**. This saves the Study (its ID appears in the URL) without running
anything; after any required review, **Run Plan** starts the agent. Plans
drafted by an LLM are previews until **Build Plan** saves them, after which the
inputs are locked.

Static and adaptive Studies use the agent's `prepare_study`, the Hamiltonian
dataset template uses `prepare_dataset`, and CASSCF requests that need an
active space go through the usual probe and review steps. For molecular
Studies, **Build Plan** validates every case with the same input builder,
validator and workflow compiler as single tasks and reports invalid fields per
case. Use `restricted: true` for a restricted reference (`spin: 0` selects RHF),
not a top-level `reference` field.

The allowed input vocabulary is defined by the Registry entry
`task.input.shorthand`, shared by the parser and the Planner schema; the LLM
interprets requests within these definitions and cannot add execution
parameters. Each saved case keeps its original request and a prepared TaskSpec,
which is used for execution; a changed request is prepared again. An invalid
input gives a blocked TaskReport with `rejected_input`. Preparation neither
approves a review nor guarantees convergence.

## Comparing methods and solvers

Use Study `observables` for quantities to compare across cases. For example,
a molecular scan over `["hf", "fci"]` with `["energy", "excited_states"]`
reports both energies and requests excited states only from FCI. The HF row
explains why that cell is empty. An explicit task output still has to be
valid for the case that requests it. In a model scan, case-level `outputs`
can replace extra outputs inherited from the base task and omit automatic
diagnostics. They retain the Study's explicit observables wherever supported.

- The initial adaptive probe computes its own diagnostics. The selected
  method determines which outputs the refined case can compute.
- Requesting `excited_states` implies at least two roots. To request more,
  set `solver.options.nroots`. The cost preview accounts for the root count.
- For CASCI and CASSCF, put the provider and its options in `solver`.
  The input parser also accepts `active_space_solver` and
  `active_space.target_solver`. A diagnostic calculation can carry a
  separate CAS target while running its own method.
- Each case applies its solver overrides together. Changing only `nroots`
  keeps the provider. Changing the solver or method keeps the requested states
  (`nroots`, `state_average_weights`) and orbital restart where the new choice
  supports them. The preview lists every other inherited option as not used.
  This applies to cases, sweeps, retries and adaptive routing. Options given
  with the new solver must be valid for it.
  Conflicting spellings in one override fail validation. A new orbital
  selection requires its own approval.
- With block2, SZ fixes the spin projection and SU(2) fixes total spin.
  Molecular CASSCF requires spin-free densities and accepts `auto` or
  `su2`. Only CASSCF accepts a block2 orbital restart manifest.
  Finite models default to SZ. To compare states in one total-spin sector,
  set `solver.options.symmetry` to `su2` and omit outputs that require
  spin-resolved densities, such as double occupancy.
- Cost estimates and approval details include workflow overrides. A case
  that requests orbitals from another case waits for a converged donor and
  its artifact before starting.
- For model FCI and DMRG, the auxiliary HF solution supplies a reference
  energy for comparison. Check its reference type and convergence separately
  from the convergence of the correlated calculation.

## Specifying a finite model

Choose one way to target sites or bonds in each operation. For example,
use either `site` or `sites`. Coordinate selectors use lowercase `x` and `y`.

By default, each bond contributes hopping in both directions. With
`add_hermitian_conjugate=false`, supply both hopping directions explicitly.
Their sums must form a Hermitian matrix. The flag applies only to hopping.
Set `V` on one of the two directions. CAFES rejects a nonzero `V` on both
because the interaction would count twice.
KUHF and DMET require the default undirected form.

## Moving a Study

Copy the complete Study directory with its original name. Open it using
the new parent directory as `work_dir`. CAFES resolves Study-owned reports
and receipts under the opened directory, including legacy absolute paths.
Keep the `arrays/` directory with the plan. CAFES reads the local copies
of stored orbital inputs without rewriting the submitted requests.
External scheduler files and provider checkpoints still need to be
accessible at the submitted locations. Moving a directory does not
transfer a running job.

## Limits

The old plan and run HTTP endpoints remain for existing clients but are no
longer used by the browser; do not use them to write a Study that a background
agent is running. Saved start, review, collect and analysis share the MCP
invocation lock. The read-only [MCP Apps Study card](mcp-study-card.md) can
link to the workbench but does not embed it. If MCP runs on another host, its
localhost URL needs port forwarding.
