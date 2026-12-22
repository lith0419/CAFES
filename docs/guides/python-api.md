# Python API

The package roots export the application services and contracts. Workflow
nodes, parsers, runners, retry helpers, registry constants and executor
implementations are imported from their own modules, not from the roots.

## Single calculations

```python
from pyscf_agent import (
    CalculationApplicationService,
    PlatformRegistry,
    TaskReport,
    TaskSpec,
    default_registry,
)
from pyscf_agent.contracts import task_spec_from_dict, task_spec_to_dict
from pyscf_agent.executors import LocalExecutor, SlurmExecutor
from pyscf_agent.registry import CapabilityContract, ProviderContract
from pyscf_agent.schema_contracts import public_schema_manifest
from pyscf_agent.request_builder import build_prepared_request
```

`CalculationApplicationService.validate_task_spec(payload)` normalizes and
validates a nested TaskSpec or shorthand request and compiles its workflow and
gates, without running a calculation or calling an LLM. It returns `valid`,
`task_spec`, `errors`, `applied_defaults`, `clarification_questions` and
`workflow_configuration`. Scientific approval is a separate step. The
[MCP adapter](mcp.md) uses this operation together with `submit_request`,
`job_status`, `collect_request` and `cancel_job`.

### SCF stability

Correlation diagnostics and UNO candidates do not run SCF stability analysis
unless requested:

```python
request.setdefault('workflow', {}).setdefault('module_config', {})[
    'molecular.correlation_diagnostics'
] = {'scf_stability': True}
```

Otherwise `structured_results.scf_stability` has `status='not_requested'` and
`stable=None`. A UHF occupation-window candidate is built from the spin-summed
AO 1-RDM; its audit keeps the UNO occupations and the full `initial_mo_coeff`.
The candidate still needs active-space approval before CAS runs.

### CASSCF stability

After a restricted, single-state CASSCF with the FCI solver converges, CAFES
checks the lowest eigenvalue of the orbital-CI Hessian. At a saddle point it
follows the negative direction and optimizes again, so the reported result is a
local minimum. `cas_result.orbital_optimization.stability` records the
eigenvalue and the energies of any saddle points that were left. DMRG,
state-averaged and unrestricted CASSCF report `not_evaluated`.

### Density fitting

For an approved restricted or ROHF CASSCF task (FCI or Block2):

```python
request['density_fitting'] = {
    'enabled': True,
    'auxbasis': None,  # PySCF chooses the fitting basis
    'apply_to': 'scf_and_casscf',
}
```

Both the reference SCF and the CASSCF integrals are fitted; `apply_to='scf'` on
restricted CASSCF is normalized to the combined scope. Other molecular tasks use
`scf`. `structured_results.density_fitting` records the applied scope, the
resolved auxiliary basis and the CASSCF implementation. Unrestricted DF-CASSCF
is not supported, and the Block2 CASCI route still uses conventional active
two-electron integrals.

### Local process execution

```python
from pyscf_agent.executors import LocalProcessExecutor

executor = LocalProcessExecutor(wall_time_seconds=600, terminate_timeout=5)
handle = executor.submit_task(request, work_dir="runs", run_id="local-task")
# Save handle.to_dict(); after the submitting process exits:
reconnected = LocalProcessExecutor()
status = reconnected.status(handle)
status = reconnected.cancel(handle)
```

Every executor uses a `run_id` once per work directory, also in the synchronous
`execute_task`; a second task with the same ID raises `JobConflictError`. Leave
`run_id` out to get a new one.

On POSIX hosts a supervisor records the process identity and controls the
calculation's process group. The wall-time limit persists after the submitting
process exits; omit `wall_time_seconds` for no limit. Cancellation completes only
after the process group has stopped. If the recorded identity does not match,
CAFES reports an error instead of signalling the PID. The synchronous
`execute_task` uses the same supervision and turns a timeout into a failed
TaskReport.

## Studies

```python
from computational_study_agent import (
    StudyApplicationService,
    StudyCase,
    StudyPlan,
    StudyReport,
    StudySpec,
)
# Lower-level operations, for tests and internal integrations:
from computational_study_agent.planner import build_study_plan
from computational_study_agent.executor import run_study
from computational_study_agent.postprocessing import run_postprocessing
```

Clients should use `StudyApplicationService`. A Study owns its Tasks (cases);
each Task owns its current Run. `study-plan.json` keeps the full set of Tasks,
and `study-state.json` keeps each Task's current Run, attempt count and
TaskReport.

### Saved Studies

| Call | Effect |
| --- | --- |
| `prepare_study(spec, work_dir=..., options=...)` | Saves a static or adaptive preparation; returns `study_id`, `mode`, `plan` |
| `load_study_preparation`, `load_plan`, `load_report` | Read the saved inputs, plan and report |
| `start_study(study_id, work_dir=...)` | Starts `run_study` or `run_adaptive_study` in the background |
| `inspect_execution`, `collect_saved_study` | Check and collect by Study ID; never submit |
| `review_study(study_id, action_id, work_dir=..., case_ids=...)` | Saves a review decision; the next `start_study` executes it |
| `diagnose_results(report, plan=...)` | Scientific diagnostics, no LLM |
| `analyze_results(..., llm_request_builder=...)`, `analyze_study(study_id)` | Adds the language interpretation; proposes but does not run continuations |
| `prepare_dataset(dataset_spec, seed_geometries, work_dir=...)`, `load_dataset(study_id)` | Hamiltonian dataset Studies |

The background runner executes the whole Task and stage sequence; clients do
not step through it. Remote and Slurm clients pass `execution_config` with the
options of `create_task_executor`. The synchronous `run_study` and
`run_adaptive_study` remain available for in-process use. Missing direct-CAS
active-space inputs go through the same probe and review as in the Web UI.

### Retry and collection

```python
service = StudyApplicationService(task_executor=executor)
status = service.inspect_execution(plan.study_id, work_dir="runs")
report = service.collect_study(plan, work_dir="runs")

# Run selected Tasks again under the same Study.
report = service.run_study(plan, work_dir="runs", rerun_case_ids=["case-0001"])

# Or run an approved subset from apply_review_action(); it keeps the Study ID.
report = service.run_study(approved_plan, work_dir="runs", resume=False)
```

- Collect never submits work or increases attempt counts. Adaptive Studies use
  `collect_adaptive_study(spec, study_id=..., options=..., work_dir=...)`, which
  may return the next prepared plan without running it.
- A retry keeps the Study and case IDs, gives the new attempt its own run
  directory and keeps earlier artifacts. Pending runs are recovered before a new
  retry. A Study succeeds only when every Task's current result succeeds.
- A second Run of a busy Study raises `StudyExecutionBusy`. A Run without a
  subset retries failed cases up to the automatic limit; an explicit Run can
  exceed it.
- A missing or corrupt checkpoint, or an unknown submission outcome, needs
  reconciliation rather than resubmission. For an SSH submission:

```python
service.reconcile_execution(
    plan, work_dir="runs",
    submission_path="/scratch/user/agent/remote-submissions/remote-.../submission.json",
)
report = service.collect_study(plan, work_dir="runs")
```

Reconciliation checks request fingerprints, case IDs and pending run IDs before
attaching job handles; it never submits, retries or collects. Submissions made
before the SSH endpoint recorded this evidence must be checked by hand. See
[selected-case retries](selected-case-retries.md) for the scientific rules.

### Datasets

Local dataset generation writes each successful attempt to its own
`generation-*` directory; the receipt's `dataset_root` points to it. A failed
retry keeps the previous dataset and receipt. `materialize_hamiltonian_dataset`
refuses to write into an existing directory.

### Report serialization

`StudyReport.from_dict()` reads `study-report.v1`, `adaptive-study-report.v1`
and older reports without a schema field. It keeps `adaptive`, `postprocessing`
and other additional top-level fields, and `to_dict()` writes them back under
the input schema. Use `to_dict()`, not `dataclasses.asdict()`.

## Removed APIs

| Removed | Use instead |
| --- | --- |
| `pyscf_agent.pyscf_agent_backend` | Public services, or the focused internal modules |
| `from pyscf_agent import build_prepared_request` | `pyscf_agent.request_builder` |
| `from computational_study_agent import build_study_plan, run_study` | `.planner`, `.executor` |
| `submit_study` / `submit_only` | `start_study` (the MCP tool keeps the name `submit_study`) |
| `parent_report=`, `integrate_review_execution` | Run and Collect rebuild the full report from current TaskReports |

Completed results from older child or stage Studies can be imported into the
original Study without recalculation; pending ones must be collected first.
