# Architecture Maintenance

See [architecture](../architecture.md) for package ownership and
[runtime reliability](runtime-reliability.md) for serialization, timeouts and
locking.

## Local checks

The same commands run in GitHub Actions (Python 3.12, Node 22):

```sh
python -m pip install -e '.[dev]'
ruff check .
mypy
python -m unittest discover -s tests -t . -p 'test*.py'
python -m pyscf_agent.configure verify-install --output /tmp/pyscf-agent-wheel-check.json
```

Ruff checks correctness, unused imports (F401) and misplaced imports (E402); it
does not enforce formatting. Mypy runs in strict mode only on the files listed
in `pyproject.toml`. Architecture tests also scan imports inside functions.
Browser-state tests need Node; process-control and HTTP tests need permission
to inspect processes and open loopback ports. Optional providers are skipped
when absent.

## Run directories

New calculations go to the first of:

1. the work directory passed by the caller;
2. `PYSCF_AGENT_RUNS_DIR`;
3. `$XDG_DATA_HOME/pyscf-agent/runs` (default `~/.local/share/pyscf-agent/runs`).

With the default root, the saved-Study list also searches `./runs` in the
current checkout, and an old Study continues in the directory where it was
found. An explicit directory restricts the search to that root. Pass
`--work-dir /old/root` when the same ID exists in several roots. Nothing is
migrated automatically, and lookups do not create directories.

## Entry points

| Area | Module or command |
| --- | --- |
| Calculation CLI | `pyscf_agent.cli` / `pyscf-agent` |
| Web server | `pyscf_agent.web.server` / `pyscf-agent-web` |
| Web API and UI | `pyscf_agent.web.api`, `pyscf_agent.web.ui` |
| Hamiltonian datasets | `computational_study_agent.datasets.hamiltonian.{contracts,planner,finalize,postprocessing}` |
| Configuration | `python -m pyscf_agent.configure` / `pyscf-agent-configure` |

Old forwarding modules and the duplicate Web command have been removed.
`__main__`, CLI, configuration, verification and workbench modules are the
remaining composition-root exceptions in the import-boundary test.

## Data

Scientific baselines and report evidence are versioned in the repository.
QM9 selection tools live in `tools/datasets/qm9`; the selected geometries and
their provenance are archived outside the repository. Source archives, caches and new
calculations belong in configured external locations; report-specific scripts
stay with their reports.

Static asset URLs carry content hashes. The cache is invalidated by file
identity, size and modification time, so editable installations pick up
changes.

## Planned refactors

Each should be a separate, independently tested change:

1. Replace the shared-`self` use-case functions of `StudyApplicationService`
   with classes that receive only the storage, execution, planning and analysis
   interfaces they need.
2. Extract a browser session coordinator with page-specific snapshot and
   restore callbacks, keeping the stale-response protections.
3. Replace remaining schema string literals in production code.
4. Move cross-package composition roots to an apps layer and remove the
   boundary-test exceptions.
5. Convert static registry declarations to validated data files, comparing the
   full catalog output before and after.

None of these changes CAS or DMET algorithms or solver parameters.
