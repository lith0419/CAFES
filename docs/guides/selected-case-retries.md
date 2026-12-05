# Retrying Selected Cases

A retry changes the numerical settings of selected cases in a saved Study. It
keeps the Study, its full plan and report, and the other cases; tables and plots
always use the complete Study.

## In the Study Planner

Open a saved Study, choose **Retry this point** on a result row, set a parameter
and value, and select **Preview Retry**. The preview shows the cases that will
run, the parameter changes, dependent cases and the resource estimate.
**Confirm Retry** submits exactly that action, including cost approval when
needed; hard resource limits cannot be approved.

Dependent cases that use the new result are included only when selected. Fixed
artifact references stay pinned to their original Run, and a failed parent
blocks its dependents with a reason.

In the saved-Study chat, a request such as `retry case-0003 with
max_iterations 100` produces the same preview. The LLM may suggest parameters,
but the cases come from explicit IDs, the client's selection or the saved
failed/unconverged statuses; an ambiguous request asks for clarification and
never starts a full scan.

## API

`StudyApplicationService.retry_context(study_id, work_dir=...)` returns the
current revision; pass it to `prepare_retry`:

```json
{
  "schema": "pyscf-agent.retry-action.v1",
  "study_id": "saved-study-id",
  "case_ids": ["case-0003"],
  "case_overrides": {
    "case-0003": {"solver.options.max_iterations": 100}
  },
  "reason": "Increase DMET outer iteration limit",
  "include_dependents": false,
  "base_study_fingerprint": "revision returned by retry_context"
}
```

`prepare_retry` validates the request against the saved plan and returns a
saved preview (`action_id`, `execution_case_ids`, `contexts`, `changes`,
`cost_estimate`); `start_retry(study_id, action_id, ...)` runs it. The HTTP
endpoints are `/api/study-retry-context`, `/api/study-retry-prepare` and
`/api/study-retry-start`.

Overrides may change only `runtime`, `solver`, `method`, `xc`, `active_space` and
`post_cas`, not the base task, sweep, geometry, Hamiltonian or case identity.
The DMET, SCF and FCI recovery buttons use the same path.

## Guarantees

- Empty, duplicate or unknown case IDs, and overrides for unselected cases, are
  rejected.
- The plan and checkpoint revisions are checked again at launch; a stale
  preview is rejected with the changed fields.
- Execution never goes beyond the previewed cases and selected dependents.
- A ledger in `retry-actions/` prevents duplicate submissions. An uncertain
  launch is not replayed: inspect or collect first, then prepare a new action.
- A failed retry leaves the other cases and earlier Runs intact.

Tests: `test_retry_actions`, `test_retry_action_ui`, `test_retry_collection`,
`test_study_task_runs`, `test_saved_study_ui` and `test_study_background` in
`tests/computational_study_agent`.
