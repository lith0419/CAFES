# CAFES: A Correlation-Aware Agentic Framework for Electronic Structure

CAFES is a PySCF-based workflow platform for strongly correlated electronic
structure in molecules, periodic systems, and model Hamiltonians.

`cafes` and [`pyscf-agent`](https://pypi.org/project/pyscf-agent/) install the
same software. This package contains no code: it installs the `pyscf-agent`
release with the same version number.

```bash
python -m pip install cafes
pyscf-agent-configure check
```

The commands (`pyscf-agent-web`, `pyscf-agent`, `pyscf-computational-study`,
`pyscf-agent-mcp`) and the Python packages (`pyscf_agent`,
`computational_study_agent`) have the same names with either installation. To
remove CAFES, run `python -m pip uninstall cafes pyscf-agent`.

CAFES requires Python 3.10 or newer on Linux or macOS (Windows through WSL2).
Source, documentation and releases: <https://github.com/lith0419/CAFES>
