# Runtime Reliability

## JSON output

`pyscf_agent.serialization.json_default` writes NumPy booleans, integers,
floats and arrays as plain JSON; `Path` and dates become strings. Complex
numbers, bytes, sets and unknown objects raise `TypeError`, and NaN or infinity
is rejected in inputs, contracts and fingerprints.

In result artifacts and the final TaskReport, NaN and ±infinity are written as
`null` with a `nonfinite_result` warning that names the value and gives a JSON
Pointer (`path`, plus `artifact_path` for artifacts). A missing diagnostic
therefore does not prevent a finished energy from being saved. In-memory
results, NPY/NPZ arrays and convergence decisions are unchanged.

Artifact writes are atomic by default; a failed write leaves the old file in
place. Study, receipt and retry fingerprints use canonical JSON, so existing
inputs keep their hashes.

## Remote commands and HTTP errors

Limits are defined in `pyscf_agent.executors.commands`: 60 s for scheduler and
SSH control commands, 300 s for deployment, 1,800 s for dataset generation and
SFTP downloads. SSH/SFTP send keepalives every 15 s and give up after three
missed replies. These are command limits, not Slurm wall times.

A timeout leaves the remote outcome unknown: the status is marked temporarily
unreadable and the handles are kept for later collection. The job is not
declared failed and is not resubmitted; after a submission timeout, inspect and
recover before submitting again. Custom command runners must enforce their own
deadline.

The Web APIs return 400 for invalid requests, 404 for missing resources, 409
for Study ownership conflicts and 503 for timeouts; unexpected errors are
logged with a traceback and return 500. A rejected FCI attribute fails with the
field and value instead of being ignored.

## Study locking

Foreground runs, adaptive runs and background workers share
`.study-invocation.lock` (`fcntl.flock`). The lock is reentrant within a thread
and exclusive across threads and processes; a background launch hands it to
its worker. A second Run fails immediately, Collect waits up to 30 s, and
status checks take a short shared lock (at most 5 s). The locks are advisory
and work only on a shared filesystem with working `flock`; never delete an
active lock file.

## LLM structured output

`PYSCF_AGENT_LLM_STRUCTURED_OUTPUT` is `auto` (default), `true` or `false`. Use
`false` for a provider known not to support structured output; `true` requires
it. In `auto` mode CAFES caches support per base URL and model and falls back
only when the provider reports the feature as unsupported (HTTP 400/422).
Network, internal and schema-validation errors are passed through. The Study
Planner and the request builder share this policy.

## Dependencies

Supported ranges: SciPy `>=1.11,<1.19`, ASE `>=3.22,<3.30`, PySCF
`>=2.13,<2.14` (tested with SciPy 1.18.1, ASE 3.29.0, PySCF 2.13.1). SciPy 1.18
returns NaN instead of raising for constant regression inputs; the libDMET
adapter rejects non-finite chemical-potential shifts before updating the DMET
iteration. Legacy libDMET is installed from source and is not pinned.

The artifact repository and `default_registry()` are cached and resolved at
call time. Tests that replace these factories must clear the caches before and
after.
