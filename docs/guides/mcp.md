# MCP Interface

The optional stdio MCP server lets an external agent use the CAFES calculation
and Study services. It adds no scientific logic, task store or retry loop of its
own: requests go through the same validation, gates and runners as the Web UI
and Python API. It serves a trusted local client with the user's own executor
permissions and is not a multi-user endpoint.

## Starting the server

With Python ≥ 3.10:

```bash
python -m pip install -e '.[mcp]'
pyscf-agent-mcp --work-dir /absolute/path/to/runs
```

The extra installs the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
(`>=2.1,<3`); the core package does not need it. `python -m pyscf_agent.mcp_server`
is equivalent. The server is started by an MCP client and talks over stdout;
logs go to stderr, `study-worker.log` and the usual run logs. Background Studies
use POSIX processes and file locks (macOS, Linux).

Each server uses one execution target:

```bash
pyscf-agent-mcp --executor local --work-dir /absolute/path/to/runs \
  --local-wall-time-seconds 600
pyscf-agent-mcp --executor remote --remote amarel \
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
| `get_task_status`, `collect_task`, `cancel_task` | Follow a calculation by its handle |
| `prepare_study` | Save a static or adaptive Study plan and cost estimate |
| `submit_study` | Start the background Study runner |
| `get_study_status`, `collect_study` | Runner status; rebuilt Study summary and report |
| `review_study` | Save a review decision (subset, cost approval, continuation); runs nothing |
| `analyze_study` | Diagnostics, continuation proposals and plots; no LLM, no calculations |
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
collected TaskReport. `collect_task` returns a summary; `include_report=true`
adds the full TaskReport.

## Single calculations

Keep the returned JobHandle and report URI. After a reconnect or restart with
the same target and output root, the handle works with `get_task_status`,
`collect_task` and `cancel_task`. Scheduler `state` and scientific `task_status`
are separate; collect once a TaskReport exists. A local process that ends
without a report is collected as a failed TaskReport.

Status, collection and resource reads never submit work, and collection can be
repeated. `submit_task` always starts a new calculation and is never retried
automatically; if a transport fails before returning a handle, check the
executor or scheduler before submitting again. There is no job listing or
reconciliation for single tasks.

## Studies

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

To change a calculation, call `review_study` with a displayed action ID and
case IDs, then `submit_study` when `can_run` is true. The decision is saved in
the report and survives a restart; the client never sends a plan back. Cost
approval (`approve_cost_estimate`) and MPS/path continuations use the same
flow. Approved subsets keep the Study and Task IDs and get new Runs only for the
selected Tasks.

`study-invocation.json` and `.study-invocation.lock` record and serialize the
background calls across MCP processes and the workbench. TaskReports,
`study-state.json` and execution receipts remain the evidence. If a submission
is `submission_unknown`, check the executor evidence; reconciliation is
available only through the [Python API](python-api.md#retry-and-collection).

`analyze_study(study_id)` saves path diagnostics, state tracking and follow-up
proposals; `postprocess=true` also writes plots and plot data. The language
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
