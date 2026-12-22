# MCP Interface

The optional stdio MCP server lets an external agent use the CAFES calculation
and Study services. It adds no scientific logic, task store or retry loop of its
own: requests go through the same validation, gates and runners as the Web UI
and Python API. It serves a trusted local client with the user's own executor
permissions and is not a multi-user endpoint.

## Starting the server

With Python ≥ 3.10:

```bash
python -m pip install 'pyscf-agent[mcp]'
pyscf-agent-mcp --work-dir /absolute/path/to/runs
```

In a source checkout, install with `python -m pip install -e '.[mcp]'` instead.

The extra installs the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
(`>=2.1,<3`); the core package does not need it. `python -m pyscf_agent.mcp_server`
is equivalent. The server is started by an MCP client and talks over stdout;
logs go to stderr, `study-worker.log` and the usual run logs. Background Studies
use POSIX processes and file locks (macOS, Linux).

Each server uses one execution target:

```bash
pyscf-agent-mcp --executor local --work-dir /absolute/path/to/runs \
  --local-wall-time-seconds 600
pyscf-agent-mcp --executor remote --remote mycluster \
  --remote-config /absolute/path/to/remote.ini
pyscf-agent-mcp --executor slurm --slurm-profile default \
  --slurm-config /absolute/path/to/server-slurm.ini
```

See [remote execution](remote-execution.md) for the remote options.

## Client configuration

For Codex, the [plugin](../../plugins/pyscf-agent/README.md) bundles this server
with a workflow skill. Other clients that accept `mcpServers` can use:

```json
{
  "mcpServers": {
    "pyscf-agent": {
      "command": "/absolute/path/to/venv/bin/pyscf-agent-mcp",
      "args": ["--executor", "local", "--work-dir", "/absolute/path/to/runs"],
      "env": {"OMP_NUM_THREADS": "1"}
    }
  }
}
```

The tools need no LLM credentials: the external agent writes structured
requests and CAFES validates and runs them.

## Tools

| Tool | Purpose |
| --- | --- |
| `get_capabilities` | Registry index or one namespace (e.g. `molecular.method`), executor and resource URIs |
| `validate_task` | Normalize and validate a TaskSpec and compile its workflow; runs nothing |
| `submit_task` | Validate and submit one calculation (unique `run_id`); returns a JobHandle |
| `list_tasks` | Recover standalone JobHandles and saved state, optionally by exact Run ID |
| `get_task_status`, `collect_task`, `cancel_task` | Follow a calculation by its handle |
| `list_studies` | Find saved Study IDs and report status in the configured work directory |
| `prepare_study` | Save a static or adaptive Study plan and cost estimate |
| `submit_study` | Start the background Study runner |
| `get_study_status`, `collect_study` | Runner status; rebuilt Study summary and report |
| `cancel_study` | Stop the local Study coordinator and active workers while keeping completed results |
| `review_study` | Save a review decision (subset, cost approval, continuation); runs nothing |
| `get_retry_context`, `prepare_retry`, `start_retry` | Preview a selected retry against a saved revision and start it by action ID |
| `analyze_study` | Diagnostics, continuation proposals and plots; no LLM, no calculations |
| `analyze_dmet_branches` | Compare saved DMET candidates and write branch analysis artifacts |
| `prepare_dmet_continuation`, `start_dmet_continuation` | Preview and start a density-only continuation sweep |
| `prepare_dataset` | Save a Hamiltonian dataset (MD) Study plan |
| `open_workbench` | Start or reuse the local [Study workbench](study-workbench.md) |
| `show_study`, `refresh_study_view` | Read-only [Study card](mcp-study-card.md) |
| `show_task`, `refresh_task_view`, `open_task_monitor` | [Task monitor](task-monitor.md) |

The two `refresh_*` tools are used by the cards themselves. `task_spec` accepts
the nested contract or shorthand:

```json
{
  "task_type": "molecular",
  "atom": "H 0 0 0; H 0 0 0.74",
  "basis": "sto-3g",
  "method": "hf",
  "outputs": ["energy"]
}
```

A Registry entry does not guarantee that an optional provider is installed on
the target; execution checks it. Passing validation does not grant
active-space or other scientific approval. Invalid input to `submit_task`
returns `submitted=false` with details; malformed arguments and executor
failures are MCP errors; scientific failure or nonconvergence appears in the
collected TaskReport. The `collect_task` summary includes warnings and gate
outcomes when available. Use `include_report=true` for the full TaskReport.

## Single calculations

Keep the returned JobHandle and report URI. After a reconnect or restart with
the same target and output root, the handle works with `get_task_status`,
`collect_task` and `cancel_task`. Scheduler `state` and scientific `task_status`
are separate; collect once a TaskReport exists. A local process that ends
without a report is collected as a failed TaskReport.

### Find a previous task

Use `list_tasks(limit=20, offset=0)` for recent standalone submissions or
`list_tasks(run_id="accept-h2")` for an exact match. The response includes
`tasks`, `total`, `next_offset` and a count of `skipped` records. Follow
`next_offset` until it is null. The maximum page size is 100.

Each row has the saved `handle`, `report_uri`, submission time and last recorded
status. Results are ordered by submission time, newest first. A Slurm receipt
with `source="submission"` has unknown state until a worker writes its status.
Use `get_task_status(handle)` for live state. If several submissions share a Run
ID, use the submission time and scheduler job ID to identify the correct handle.

History reads small job records for the configured executor and excludes nested
Study workers. It never polls the scheduler, collects reports or starts work.
Local and direct Slurm use the configured work directory. SSH uses the remote
profile's standalone submission directories and requires a server with the
`list-tasks` RPC. The client cannot choose an arbitrary remote directory.

If a connection fails during submission, check history and executor evidence
before submitting again. A missing record cannot rule out a running job.
Submission is never retried automatically.

## Studies

Use `list_studies(limit=20, offset=0)` to recover an ID after reconnecting.
The response includes `studies`, `total` and `next_offset`. Follow the offset
until it is null. The maximum page size is 100. The list uses saved report
status in descending ID order. Use `get_study_status` for live progress.
For a legacy checkout, point the server's `--work-dir` at that checkout's
`runs` directory.

Example `study_spec`:

```json
{
  "name": "H2 basis comparison",
  "objective": "compare_results",
  "system_type": "molecular",
  "base_task": {
    "task_type": "molecular",
    "atom": "H 0 0 0; H 0 0 0.74",
    "basis": "sto-3g",
    "method": "hf",
    "outputs": ["energy"]
  },
  "sweep": {"basis": ["sto-3g", "6-31g"]},
  "observables": ["energy"]
}
```

Add `"study_mode": "adaptive"` for the adaptive workflow (initial scan,
diagnostics, method routing, refinement and recovery). Preparation saves the
plan and cost estimate and runs nothing.

1. `submit_study(study_id)` starts the runner in the background and returns.
   The client may disconnect.
2. The runner stops on completion, a required review or interruption.
3. `get_study_status` reports `agent.running`, `agent.interrupted` or
   `agent.error`; `can_collect` becomes true when the runner has returned.
   Then read the report for scientific status and pending decisions.

Starting a running Study again returns `started=false`. After it stops, a new
start reuses successes, recovers pending jobs and retries failed or
unconverged static cases up to `max_case_attempts` (two attempts by default).
Direct CASSCF/CASCI Studies go through the usual active-space probe and review.

Call `review_study` with a displayed action ID and case IDs. The decision
survives a restart. For cost approval (`approve_cost_estimate`) or an approved
continuation, use `submit_study` when `can_run` is true. If the response contains
`retry_action`, review that preview and use its nested `retry_action.action_id`
with `start_retry`. The top-level `action_id` names the original review command.

### Stop a local Study

1. Call `get_study_status(study_id)` and check `can_stop`. Keep the exact
   `agent.started_at` value.
2. Call `cancel_study(study_id, expected_started_at=...)` with that value.
   The optional timestamp protects a newer invocation of the same Study.
   A mismatch requires another status check.
3. Check `status` and `errors`. A confirmed stop returns `cancelled`. A
   prepared or finished Study returns `not_running` and keeps its prior state.
   For `stop_incomplete`, inspect the errors and refresh status before retrying.

The local process executor stops the coordinator before cancelling its workers.
The Study keeps completed reports, checkpoints and logs. Repeating the request
for the same cancelled invocation leaves those records unchanged. The worker
state can be `cancelled` while the scientific report records an interrupted
calculation as failed. Use the Study status to check cancellation.

Whole-Study cancellation is local only. Direct Slurm and SSH reject it.
`cancel_task` targets a single JobHandle and cannot stop Study orchestration.

### Selected retries

1. Collect the saved results and call `get_retry_context(study_id)` to obtain
   `base_study_fingerprint`.
2. Call `prepare_retry` with that fingerprint, the Study ID and a nonempty list
   of `case_ids`. Optionally supply request changes such as
   `{"case_overrides":{"case-0001":{"runtime.max_cycle":100}}}`. A stale
   fingerprint requires a fresh preview. Preparation saves a pending action
   without running it.
3. Check `execution_case_ids`, `dependent_case_ids`, `changes` and `cost_estimate`.
   Use `start_retry(study_id, action_id)` with the returned ID. Set
   `approve_cost=true` only for explicit approval of this estimate. Starting a
   submitted action again cannot create duplicate Runs.
4. After reconnecting, use `get_study_status` to find a pending action with
   `kind="retry_cases"`. Check the saved preview in the report before starting
   the action. Once it finishes, use `collect_study`. The Study and Task IDs
   are stable. Only the previewed Tasks get new Runs.

### Execution evidence

`study-invocation.json` and `.study-invocation.lock` record and serialize the
background calls across MCP processes and the workbench. TaskReports,
`study-state.json` and execution receipts remain the evidence. If a submission
is `submission_unknown`, check the executor evidence; reconciliation is
available only through the [Python API](python-api.md#retry-and-collection).

`analyze_study(study_id)` saves path diagnostics, state tracking and follow-up
proposals. The `collect_study` summary includes saved scan diagnostics when
available. Use `postprocess=true` with analysis to write plots and plot data. The language
interpretation is available through the Web UI and Python API.

`prepare_dataset` takes a HamiltonianDatasetSpec and JSON geometries and uses
the same review, start, status and collection tools. The MD path currently uses
B3LYP/def2-SVP with the QH9 SCF settings. Read the manifest from the report or
`dataset_uri`.

## Resources

| URI | Content |
| --- | --- |
| `pyscf://schemas` | Public contract manifest |
| `pyscf://capabilities` | Full Registry |
| `pyscf://wiki`, `pyscf://wiki/{slug}` | Index and content of built-in pages and approved local pages or revisions |
| Report URI from submit/collect | Full TaskReport |
| `pyscf://studies/{study_id}/plan` | Saved StudyPlan (or adaptive inputs and initial plan) |
| `pyscf://studies/{study_id}/report` | Saved StudyReport |
| `pyscf://studies/{study_id}/dataset` | Dataset manifest |

Treat report URIs as opaque. Binary artifacts stay as references; there is no
file-download tool. Clients without resource support can use
`collect_task(..., include_report=true)`.

Not provided: Streamable HTTP, MCP Tasks, binary transfer and MCP-level
reconciliation.

## Verification

```bash
python -m unittest tests.pyscf_agent.test_mcp_server tests.pyscf_agent.test_mcp_studies -v
PYSCF_AGENT_TEST_MCP_NUMERICAL=1 \
  python -m unittest tests.pyscf_agent.test_mcp_server tests.pyscf_agent.test_mcp_studies -v
```

The numerical run submits H2/STO-3G HF over a real stdio client, restarts the
server and collects the same job; runs a two-case Study, retries one case and
checks that two Tasks keep three Runs (attempts `[2, 1]`); and covers the
adaptive workflow and a direct CASSCF probe–review–run. The tests are skipped
without the SDK.
