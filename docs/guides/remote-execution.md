# Remote and Slurm Execution

Calculations run locally by default. Scheduler and SSH settings are kept out of
the scientific `TaskSpec`.

## Direct Slurm

On a cluster login node, create the private server configuration and run:

```bash
pyscf-agent-configure init-config server-slurm
pyscf-agent "run H2 with HF/STO-3G" \
  --executor slurm \
  --slurm-config ~/.pyscf-agent/server-slurm.ini \
  --slurm-profile mycluster
```

`pyscf-computational-study` accepts the same options. In the configuration,
`partition` (empty: cluster default) and `extra_sbatch_args` (for example
`--nodelist`) apply to every resource profile unless a profile overrides them.
A Study that names a Slurm resource profile can also run locally. The profile is
not used there, and the report records it as `unused_resource_profile`.

## SSH to Slurm

Any Slurm server that you can reach over SSH works. `mycluster` is a name you
choose for it; use the same name in `remote.ini` and in the server's
`server-slurm.ini`.

1. Put your **public** key on the server, for example with
   `ssh-copy-id username@server`, and log in once with `ssh` to confirm that it
   works without a password and to record the host key.
2. Install CAFES on the server and create `server-slurm.ini` there, as described
   under [Direct Slurm](#direct-slurm).
3. On your computer, write `~/.pyscf-agent/remote.ini`. The **private** key stays
   on your computer; the file only holds its path:

   ```ini
   [remote:mycluster]
   host = 192.0.2.10
   username = your_username
   private_key = ~/.ssh/id_ed25519
   remote_python = /home/your_username/cafes/bin/python
   remote_slurm_config = /home/your_username/.pyscf-agent/server-slurm.ini
   ```

   `host` is the IP address or the name of the server. For a file with every
   option, run `pyscf-agent-configure init-config remote`.
4. Check the connection:

   ```bash
   pyscf-agent --executor remote --remote mycluster \
     --remote-config ~/.pyscf-agent/remote.ini --check-executor
   ```

The CLI, the Study runner and the Web UI use the same profile:

```bash
pyscf-agent "run H2 with HF/STO-3G" --executor remote --remote mycluster \
  --remote-config ~/.pyscf-agent/remote.ini
pyscf-computational-study study.json --executor remote --remote mycluster \
  --remote-config ~/.pyscf-agent/remote.ini
pyscf-agent-web --executor remote --remote mycluster \
  --remote-config ~/.pyscf-agent/remote.ini --port 8000
```

Each request runs `pyscf-agent-rpc` over SSH, submits or queries Slurm, returns
versioned JSON and exits; no daemon or open port is needed. Independent Study
cases are submitted as job arrays, refinement tasks one at a time. A
`[remote:<name>]` profile selects a `[server:<name>]` section of the server's
Slurm configuration, and resources are named `[profile:<server>:<name>]`.
Private keys stay in `~/.ssh` and are never sent.

## Submitted jobs

Submission writes a job handle and an execution receipt before polling:

```bash
pyscf-agent "run H2 with HF/STO-3G" --submit --work-dir runs --pretty > submitted-job.json
pyscf-agent --job-action status --job-handle submitted-job.json --pretty
pyscf-agent --job-action fetch --job-handle submitted-job.json --pretty
```

For a remote handle, repeat the remote options for `status`, `fetch`, `logs`,
`artifacts` or `cancel`. The scheduler status and the scientific status of the
`TaskReport` are separate: a Slurm `COMPLETED` job without a TaskReport is
still being collected, and only failed or cancelled scheduler jobs produce a
scheduler failure report.

`cancel` asks Slurm to stop the job. The job counts as cancelled only when the
scheduler reports it, and a job that finishes first keeps its result.

A run ID is 1–120 letters, digits, dots, underscores or hyphens. It belongs to
one submission: a second one with the same ID in the same work directory is
refused, and a refused submission frees the ID again.

Collecting a Study never starts a calculation. A later Run retries the
selected cases with new run IDs and keeps the earlier artifacts.

If the scheduler accepts only part of a Study, for example because of a job
limit, the accepted jobs are kept and the message says how many cases were not
submitted. Run the Study again to collect the first and submit the rest.

The Study coordinator records its submission intent before contacting the
executor. If the acknowledgement is lost, the status is `submission_unknown`:
reconcile the existing job before retrying, because a repeated Run cannot tell
whether a job was submitted. The server writes `submission.json` beside each
submission's `cases/` directory; find it under `remote-submissions/` and
reconcile with the original saved plan:

```bash
pyscf-computational-study --saved-plan runs/study-id/study-plan.json --work-dir runs \
  --executor remote --remote mycluster \
  --reconcile-submission /scratch/user/agent/remote-submissions/remote-.../submission.json
pyscf-computational-study --saved-plan runs/study-id/study-plan.json --work-dir runs \
  --executor remote --remote mycluster --collect-only
```

Pass `--execution-receipt` for a nested retry or sequential receipt.
Reconciliation checks the server evidence against the local intent; it does not
resubmit automatically. Corrupt checkpoints or receipts are reported as errors.

## Local process limits

When a saved Study switches from Slurm to local execution, CAFES checks
costs against local limits before launch. Explicit Study limits still
apply. Memory limits from the previous Slurm profile apply only to Slurm.

Local Web jobs keep their supervisor, calculation identity, cancellation
request and status in the run directory, so a server restart keeps control of
them. Set a per-task limit with `--local-wall-time-seconds 600` or
`PYSCF_AGENT_LOCAL_WALL_TIME_SECONDS=600`; the same flag enables supervised
execution for local CLI and Study runs. Supervision uses POSIX process groups
and `ps`; processes that start a new session, and machine reboots, are outside
its control.

## Matched remote releases

From a source checkout, deploy the current source as an immutable server
release bound to this worktree:

```bash
python -m pyscf_agent.configure deploy-remote \
  --environment-id research-md \
  --profile mycluster \
  --remote-config ~/.pyscf-agent/remote.ini \
  --target-remote-config .pyscf-agent/remote.ini \
  --target-profile mycluster
```

The source profile and its server Python and Slurm environment must already
exist; no scientific dependencies are installed. The generated profile sets
`require_runtime_match`, so submission is blocked when the environment, release
ID or Git revision recorded on the server differs from the local record. Local
edits made after a deployment are not detected: deploy again to use them. The packaged Wiki is part of
the source; regenerate it before deploying documentation changes. Execution
nodes do not need Git.

## Verification

Check protocol compatibility, then optionally run single and batch smoke
calculations:

```bash
pyscf-agent-configure verify-remote --profile mycluster \
  --remote-config ~/.pyscf-agent/remote.ini
pyscf-agent-configure verify-remote --profile mycluster \
  --remote-config ~/.pyscf-agent/remote.ini --submit-smoke
pyscf-agent-configure verify-remote --profile mycluster \
  --remote-config ~/.pyscf-agent/remote.ini --submit-batch-smoke
```

Planner requests such as `check remote status` and `collect remote results`
use the stored receipt and do not resubmit completed cases.
