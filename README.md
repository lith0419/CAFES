# CAFES: A Correlation-Aware Agentic Framework for Electronic Structure

CAFES is a PySCF-based workflow platform for strongly correlated electronic
structure in molecules, periodic systems, and model Hamiltonians. It uses
correlation diagnostics to guide method selection and records calculation
inputs, decisions, and results. The Python package is `pyscf-agent`.

CAFES uses English for its interface, prompts, and generated explanations.
API clients can omit the `locale` field or set it to `en`. Scientific symbols,
file paths, and user data retain their original Unicode characters.

## Quick Start

### Install

CAFES requires Python 3.10 or newer on Linux or macOS (Windows: WSL2). Install
it with pip into a virtual environment:

```bash
python3 -m venv ~/.venvs/pyscf-agent
source ~/.venvs/pyscf-agent/bin/activate
python -m pip install pyscf-agent
pyscf-agent-configure check
```

For development, install a source checkout with `python -m pip install -e '.[dev]'`.
The [installation guide](docs/guides/installation.md) covers source checkouts,
locked Linux dependencies, Conda, offline bundles, and separate installation of
the optional libDMET2 runtime.

### Run

Start the Web application:

```bash
pyscf-agent-web --port 8000
```

On a shared machine, add `--require-token` and `--port 0`: the server then picks a
free port and admits only browsers that open the address it prints. Inside
JupyterHub the token is on by default, and the page opens through
[`jupyter-server-proxy`](https://github.com/jupyterhub/jupyter-server-proxy).

Inspect the command-line interfaces:

```bash
pyscf-agent --help
pyscf-computational-study --help
pyscf-agent-benchmark --help
```

Run a structured study (from a source checkout):

```bash
pyscf-computational-study \
  computational_study_agent/examples/model_u_sweep.json \
  --postprocess
```

Calculations run locally by default; the
[remote execution guide](docs/guides/remote-execution.md) covers Slurm and
remote profiles. Each calculation writes its normalized input, generated PySCF
script, logs, structured report, numerical arrays, and plotting data under
`${XDG_DATA_HOME:-~/.local/share}/pyscf-agent/runs/`, or under the directory
given by `--work-dir` or `PYSCF_AGENT_RUNS_DIR`.

Each replay of a generated script uses a fresh run ID so its logs, scratch files
and results stay separate from the original calculation. Set `PYSCF_AGENT_RUNS_DIR`
before running the script to choose the output root.

## Interfaces

One Web server provides three connected interfaces:

| Path | Interface | Purpose |
| --- | --- | --- |
| `/` | Calculation Assistant | Prepare, approve, run, and analyze one calculation. |
| `/model-hamiltonian-builder/` | Model Hamiltonian Builder | Define finite lattices, sites, bonds, and interactions. |
| `/computational-study/` | Study Planner | Run static or adaptive multi-case calculations. |

The same services are available through the command line, the Python API, and
an [MCP interface](docs/guides/mcp.md) for external agents. A local
[Codex plugin](plugins/pyscf-agent/README.md) packages the MCP tools, and the
[saved Study workbench](docs/guides/study-workbench.md) and
[Task monitor](docs/guides/task-monitor.md) give browser access to running and
completed calculations. Calculations run as local processes, through direct
Slurm, or through SSH to a remote Slurm cluster.

## Core Capabilities

- **Correlation-aware method selection.** Probe diagnostics guide the choice of
  coupled-cluster or multireference treatments. Optional LLM proposals go
  through registry validation and approval gates.
- **Molecules, periodic systems, and model Hamiltonians.** Representative
  workflows include molecular CASSCF and optional Block2 DMRG, periodic HF/DFT,
  and Hubbard models with optional [libDMET2 DMET](docs/guides/libdmet2.md).
- **Adaptive studies.** Run geometry and parameter scans with grid refinement,
  mean-field lattice-size checks, and convergence retries. Reports retain run
  provenance and plot data.

See the [platform status report](docs/platform-status.md)
for supported methods and their limits.

## Examples and reproducibility

- [Report examples](examples/README.md): saved Studies with results, plots,
  and provenance (lutein, and earlier 32-site honeycomb scans). They come with
  the source, not with `pip install`: start `pyscf-agent-web` in a
  [clone or source archive](https://github.com/lith0419/CAFES), expand
  **Open a saved Study or example**, select an example and choose **Open**.
- [reproduction/](reproduction/README.md): version-pinned inputs, commands, and
  checks against archived results for the lutein DMRG-CASSCF study and the
  extended honeycomb Hubbard model (lattice-size test and adaptive DMET scans).
  The study guides list the requirements for full reproduction.

## Documentation

- [Documentation index](docs/README.md)
- [Architecture and ownership](docs/architecture.md)
- [Installation](docs/guides/installation.md)
- [Remote and Slurm execution](docs/guides/remote-execution.md)
- [Optional LLM configuration](docs/guides/llm-configuration.md)
- [Python API boundaries](docs/guides/python-api.md)
- [MCP interface](docs/guides/mcp.md)
- [Verification and distribution](docs/guides/verification-and-distribution.md)
- [Configuration layout](config/README.md)
- [Distribution layout](distribution/README.md)
- [LLM Wiki maintenance](agent_knowledge/README.md)
- [Wiki browsing, candidate review and editing](docs/guides/wiki-review.md)

## Verify

Run the short regression suite during development.

```bash
python3 -B -m unittest tests.core
```

Run full discovery before release or after changing scientific behavior.

```bash
python3 -B -m unittest discover -s tests -t . -p 'test*.py'
```

Scientific benchmarks and clean-wheel checks are described in the
[verification guide](docs/guides/verification-and-distribution.md).

## Citation

If you use CAFES in your research, please cite:

Tenghui Li and Chong Sun. *Automated Many-Body Simulations of Strongly Correlated
Systems Using a Correlation-Aware Agentic Framework* (2026).
[arXiv:2610.00943](https://arxiv.org/abs/2610.00943).

```bibtex
@misc{li2026cafes,
  title={Automated Many-Body Simulations of Strongly Correlated Systems Using a Correlation-Aware Agentic Framework},
  author={Tenghui Li and Chong Sun},
  year={2026},
  eprint={2610.00943},
  archivePrefix={arXiv},
  primaryClass={physics.comp-ph},
  url={https://arxiv.org/abs/2610.00943},
}
```

## License

CAFES is released under the Apache License 2.0; see [LICENSE](LICENSE).

## Authors

Tenghui Li and Chong Sun, Rutgers University. Contact: tenghui.li@rutgers.edu
