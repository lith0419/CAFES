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

Pass the selection to `StudyApplicationService.prepare_retry`:

```json
{
  "schema": "pyscf-agent.retry-action.v1",
  "study_id": "saved-study-id",
  "case_ids": ["case-0003"],
  "case_overrides": {
    "case-0003": {"solver.options.max_iterations": 100}
  },
  "reason": "Increase DMET outer iteration limit",
  "include_dependents": false
}
```

`prepare_retry` validates the request against the saved plan and returns a
saved preview (`action_id`, `execution_case_ids`, `contexts`, `changes`,
`cost_estimate`); `start_retry(study_id, action_id, ...)` runs it. The HTTP
endpoints are `/api/study-retry-prepare` and `/api/study-retry-start`.

Use `runtime`, `solver`, `method`, `xc`, `active_space` or `post_cas` for
overrides. A dotted path edits one setting and preserves its siblings.
[CAS solver spellings](study-workbench.md#comparing-methods-and-solvers)
follow the same rules as the original plan. The preview lists removals
as well as additions. Later retries keep those removals. If the workflow
overrides an edit, change the workflow setting before retrying.
The DMET, SCF and FCI recovery buttons use the same path.

Older clients can still request a Study revision through `retry_context`
or `/api/study-retry-context`. If supplied, `base_study_fingerprint` must
match when the preview is created. Prepare a fresh preview after upgrading
if the previous preview lacks a result revision. A legacy continuation
approval token must match the saved decision it refers to.

## Guarantees

- Empty, duplicate or unknown case IDs, and overrides for unselected cases, are
  rejected.
- Launch checks the selected requests and their reviewed Runs. A new Run
  invalidates a second preview for that case even when its inputs are
  unchanged. Unrelated case results can change without requiring a new preview.
- Execution never goes beyond the previewed cases and selected dependents.
- A ledger in `retry-actions/` prevents duplicate submissions. An uncertain
  launch is not replayed: inspect or collect first, then prepare a new action.
- A failed retry leaves the other cases and earlier Runs intact.

Tests: `test_retry_actions`, `test_retry_action_ui`, `test_retry_collection`,
`test_study_task_runs`, `test_saved_study_ui` and `test_study_background` in
`tests/computational_study_agent`.
