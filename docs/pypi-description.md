# CAFES: A Correlation-Aware Agentic Framework for Electronic Structure

CAFES is a PySCF-based workflow platform for strongly correlated electronic
structure in molecules, periodic systems, and model Hamiltonians. It uses
correlation diagnostics to guide method selection and records calculation
inputs, decisions, and results. This package, `pyscf-agent`, installs the
`pyscf_agent` and `computational_study_agent` Python packages and the CAFES
command-line tools.

Source, documentation and releases: <https://github.com/lith0419/CAFES>

## Install

CAFES requires Python 3.10 or newer on Linux or macOS (Windows through WSL2).

```bash
python -m pip install pyscf-agent
pyscf-agent-configure check
```

Optional runtimes are installed separately: `pip install "pyscf-agent[block2]"`
for Block2 DMRG, and a user-built libDMET2 wheel for DMET (see the
[libDMET2 guide](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/docs/guides/libdmet2.md)).
The [installation guide](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/docs/guides/installation.md)
covers Conda environments and offline Linux bundles.

## Run

```bash
pyscf-agent-web --port 8000            # Web application at http://127.0.0.1:8000/
pyscf-agent --help                     # single calculations
pyscf-computational-study --help       # multi-case Studies
pyscf-agent-mcp --help                 # MCP server for external agents
```

The Web server provides the Calculation Assistant (`/`), the Model Hamiltonian
Builder (`/model-hamiltonian-builder/`) and the Study Planner
(`/computational-study/`). Calculations run as local processes by default, or
through Slurm, directly or over SSH. Each calculation writes its normalized
input, generated PySCF script, logs, structured report and plot data under
`${XDG_DATA_HOME:-~/.local/share}/pyscf-agent/runs/`, or under
`PYSCF_AGENT_RUNS_DIR`.

## Capabilities

- **Correlation-aware method selection.** Probe diagnostics guide the choice of
  coupled-cluster or multireference treatments. Optional LLM proposals go
  through registry validation and approval gates.
- **Molecules, periodic systems, and model Hamiltonians.** Molecular CASSCF and
  NEVPT2 with optional Block2 DMRG, periodic HF/DFT, and Hubbard models with
  optional libDMET2 DMET.
- **Adaptive studies.** Geometry and parameter scans with grid refinement,
  mean-field lattice-size checks, and convergence retries. Reports retain run
  provenance and plot data.

## Learn more

- [Workshop](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/workshop/README.md):
  two-hour JupyterLab introduction to strong correlation with CAFES
- [Documentation index](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/docs/README.md)
- [Platform status](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/docs/platform-status.md):
  supported methods and their limits
- [Report examples](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/examples/README.md)
  and [reproduction inputs](https://github.com/lith0419/CAFES/blob/v0.3.1rc5/reproduction/README.md)

## Citation

Tenghui Li and Chong Sun. *Automated Many-Body Simulations of Strongly Correlated
Systems Using a Correlation-Aware Agentic Framework* (2026).
[arXiv:2610.00943](https://arxiv.org/abs/2610.00943).
Software DOI: [10.5281/zenodo.24870924](https://doi.org/10.5281/zenodo.24870924).

## License

Apache License 2.0. Tenghui Li and Chong Sun, Rutgers University.
