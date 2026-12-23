# Verification and Distribution

## Tests and installation checks

Use `python3 -B -m unittest tests.core` for a short regression run from the
checkout with `.[dev,mcp]` and Node.js 22 installed. The suite reuses existing
cases for scientific inputs, retry and recovery, approvals, Web and MCP.
When you rename a selected test, update its name in `tests/core.py`.
Use full discovery for CI and release checks. Optional solver tests still
require the corresponding runtimes.

```bash
python3 -B -m unittest discover -s tests -t . -p 'test*.py'
python -m pyscf_agent.configure verify-install --output reports/verification/clean-wheel.json
pyscf-agent-configure verify-install --output reports/verification/installed-package.json
```

From a source checkout, `python -m pyscf_agent.configure verify-install` builds a
wheel, installs it in a temporary environment and imports it outside the source
tree. It needs the development tools (`python -m pip install -e '.[dev]'`) and
reuses the current interpreter's scientific dependencies unless
`--wheelhouse PATH` is given. From an installed wheel,
`pyscf-agent-configure verify-install` checks that installation in place and
does not accept `--wheelhouse`. Both modes check the installed files, schemas,
CLI entry points, Web assets, templates, the curated Wiki, benchmark data and
small scientific smoke calculations; failed smoke results are kept in the
report. Standard output is the JSON report; progress goes to standard error.

## Scientific benchmarks

```bash
pyscf-agent-benchmark \
  --work-dir /tmp/pyscf-agent-benchmarks \
  --output reports/benchmarks/formal-benchmark.json --pretty
```

Medium-scale Block2 runs are enabled with `--include-scaling`. The silicon
G0W0@PBE benchmark (fcDMFT `examples/Si/si_gw.py`, 4×4×4 k mesh) is a large
periodic calculation and runs only when requested:

```bash
PYSCF_AGENT_RUN_FCDMFT_BENCHMARKS=1 \
  pyscf-agent-benchmark fcdmft-si-g0w0 \
  --work-dir /scratch/$USER/pyscf-agent-benchmarks \
  --output reports/benchmarks/fcdmft-si-g0w0.json --pretty
```

It checks the execution contract, the example settings, the GW total-energy
definition and the self-energy artifacts; its silicon band gap is a sanity
range until a server reference is archived. Reports record references, units,
tolerances, environment and metrics; cases whose optional provider is missing
are marked as skipped.

## Releases and snapshots

The [distribution guide](../../distribution/README.md) covers release builds,
source snapshots, offline bundles, lock regeneration, and pre-release payload
checks.

## Cleanup

```bash
./clean.sh                  # caches and build intermediates
./clean.sh --check          # audit only
./clean.sh --yes --release  # before a release; requires a clean Git tree
```

Further scopes must be requested explicitly: `--all` (local environments and
Node dependencies), `--dist`, `--wiki` (generated pages and curation state),
`--scratch` (`block2-scratch/`) and `--runs` (refused if a Git `.bundle`
backup is under `runs/`). Private `.pyscf-agent/` configuration and `llm.env`
are always kept.
