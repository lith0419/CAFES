# Report Examples

Four saved Studies that can be opened in the Study Planner to inspect results,
plots and provenance. They are result snapshots, not complete rerun inputs; for
version-pinned reruns see [reproduction/](../reproduction/README.md).

| Study ID | Content |
| --- | --- |
| `example-lutein-gs` | State-specific DMRG-CASSCF ground state, 23 geometries |
| `example-lutein-sa4` | Four-state-averaged (SA4) DMRG-CASSCF, 23 geometries |
| `example-honeycomb-afm` | AFM-initialized DMET scan on a 4×4 (32-site) lattice, 239 points |
| `example-honeycomb-cdw` | CDW-initialized DMET scan on a 4×4 (32-site) lattice, 84 points |

The honeycomb examples are the earlier 32-site scans; the 16×16 scans are in
[reproduction/honeycomb](../reproduction/honeycomb/README.md).

## Opening an example

The examples are part of the source repository, not the wheel. With CAFES
installed from a checkout ([installation guide](../docs/guides/installation.md)):

```sh
pyscf-agent-web
```

Open `http://127.0.0.1:8000/computational-study/`, expand
**Open a saved Study or example**, select an example under **Report examples**
and choose **Open**. The Study is copied into the local work directory and its
figures are regenerated from the bundled numerical results with the current
plot settings; existing imports keep user annotations. No calculation is
submitted. Alternatively, `python examples/open_planner.py` prepares all four
examples and starts the Planner on port 8767, and
`python examples/open_planner.py --verify-sources` checks the bundled sources.

Default figure sizes: line and scatter plots use a 20.5 × 17 cm canvas with a
16 × 12.8 cm axes frame; heatmaps use 20.5 × 20.5 cm with a 16 × 16 cm frame
and the colorbar outside. An explicit `figure_size` (inches) scales this layout.

## Content and limits

All `sources[].path` entries in `manifest.json` point to bundled JSON files under
`examples/`, verified by their `sha256`. Workspace and cluster paths are replaced
by `source://` identifiers, which name the archived sources but are not
downloadable; each `original_archive` records the original path and hash. All
four Studies are marked `execution_inputs_complete=false`.

- **Lutein:** CAS(20e,20o), M=2000. The ground-state curve freezes 42 core
  orbitals and the SA4 curve none, so their difference is not only a
  state-averaging effect. SA4 roots are ordered by energy without character
  tracking. The calculation settings are kept, but the restart files are
  external.
- **Honeycomb:** The reports keep the archived refinement cells (147 AFM, 48
  CDW) and plot each cell with its computed center value, or the mean of its
  corners. The CDW Study contains only the 84-point second-round cohort.
  Per-result solver settings and continuation data are incomplete, and the
  saved plan is a projection of the known model and solver. These scans do not
  establish a phase diagram.

## Storage format

Repeated case data are stored as `*.template.json` files: one `row_template`
plus per-case `changes`, so shared data such as the lattice appear once. The
Web importer expands them into standard `study-plan.json` and
`study-report.json` files and checks their `expanded_sha256`. The reader is
`computational_study_agent/example_storage.py`.

Nothing in the Planner depends on these Study IDs: geometry, active space,
solver settings, scan axes, tables and plots all come from the Study files, and
the example list comes from `manifest.json`. Publishing the examples requires
the Web catalog and import code (`application/example_studies.py`,
`example_storage.py`), the Planner frontend and the tests
`test_example_studies.py` and `test_saved_report_rendering.py`.
