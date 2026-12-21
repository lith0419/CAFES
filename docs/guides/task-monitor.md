# Task Monitor

`show_task(handle)` shows the status of a standalone Task, or of a Study child
Run whose JobHandle is known, as a compact projection with an MCP Apps resource
for hosts that render inline components. `open_task_monitor(handle)` opens the
same monitor in the local browser workbench. Opening or refreshing never
submits, retries, collects, analyzes or cancels work.

The browser URL keeps the handle and execution target in its fragment, so
reloading reconnects to the same Run. The target must be the one that owns the
handle.

## What is shown

- Execution state and scientific task status, separately: a finished worker
  can still have a failed or unconverged TaskReport.
- Elapsed time, report availability, the saved method and energy, and failure
  messages. The monitor prefers the final energy and method after a correction.
- Task and solver convergence, spin assessment, runtime integrity and post-CAS
  correction status when recorded.
- For Block2, the last observed sweep index, bond dimension, energy change and
  discarded weight, read from the text log.
- Recent excerpts of text logs with their modification times.

The view refreshes every 15 seconds while visible, stops at a terminal status,
can be paused, and backs off to at most 60 seconds after errors. Closing it stops
polling but never stops the calculation. Refreshes do not call an LLM.

## Sources and limits

`CalculationApplicationService.inspect_task` asks the executor: local and direct
Slurm executors read their own records, and SSH-to-Slurm makes one
`inspect-task` RPC (an older remote runtime returns an explicit error).
Executors without inspection support return only the status.

Each refresh reads at most eight log tails of 64 KiB (30 lines or 6,000
characters each) from the Run directory and two levels below, ignoring binary
checkpoints and external symlinks. Reports up to 16 MiB are summarized;
larger ones need the full collection interface. No arrays or full logs are
sent.

Solver fields are the last observed values, not the current phase: a solver may
buffer output or move on to RDM evaluation, and sweep indices restart for each
call. The monitor does not estimate progress or remaining time. Only Block2
sweep output is parsed; other methods show status, saved results and log
excerpts.

The resource is `ui://pyscf-agent/task-v1.html`; the browser and MCP views use
the same files. Inline rendering in Codex depends on the host. After updating
the plugin, start a new Codex task to discover `show_task`,
`refresh_task_view` (app-only) and `open_task_monitor`.
