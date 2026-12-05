# 2026-09-06 Study, Task, And Run Organization

Status: promoted to sources on 2026-09-06
Merge targets:

- `agent_knowledge/sources/architecture-study-orchestration-and-report-authority.md`
- `agent_knowledge/sources/architecture-public-data-contracts.md`

## Rule

A Study owns tasks (cases), and each task identifies its current execution run.
An approved retry subset keeps the original Study ID and task IDs. Retry creates
new runs, not new child Study identities. Batch handles and execution receipts
record grouped submission without adding another scientific ownership level.

Run and Collect return the complete Study report from the current task
checkpoint. Preserve unselected task results, historical run directories, and
scientific report extensions. Collection cannot submit calculations.

## Rationale

The preceding local child-reference change gave retry subsets independent
Study IDs to reuse the executor without overwriting a full report. That added
parent registration, cross-checkpoint references, and a second integration API.
The user rejected this extra layer. Keep the complete saved Study plan/report
while executing only selected tasks through the existing executor.
