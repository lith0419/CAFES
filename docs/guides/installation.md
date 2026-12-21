# Installation

CAFES requires Python 3.10 or newer. PySCF and the other runtime dependencies
are declared in `pyproject.toml`.

## Conda (recommended)

```bash
export CONDA_SOLVER=classic
conda env create --file config/environments/conda.yml
conda activate pyscf-agent
python -m pyscf_agent.configure install
pyscf-agent-configure check
```

`configure install` installs the checkout in editable mode and skips compiled
dependencies already provided by Conda. Missing compiled dependencies are
installed one at a time; `--batch` requests a single solve, and `--dry-run`
prints the commands. Check a host for a specific role with:

```bash
pyscf-agent-configure check --role local
pyscf-agent-configure check --role server
pyscf-agent-configure check --slurm
```

After a successful Linux installation, an explicit lock avoids later solves:

```bash
conda list --explicit > conda-linux-64.lock
conda create --yes --name pyscf-agent --file conda-linux-64.lock
```

## Other installations

From a wheel or a source checkout (no Git checkout is needed for the
configuration commands):

```bash
python -m pip install dist/pyscf_agent-0.3.1rc1-py3-none-any.whl   # or: python -m pip install .
pyscf-agent-configure check
pyscf-agent-configure verify-install
```

In a plain virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

On Linux x86_64 with PyPI access, the committed locks give a complete
dependency set (`py310` to `py314`; glibc ≥ 2.17, or ≥ 2.28 for Python 3.14):

```bash
python3.12 -m venv ~/.venvs/pyscf-agent
source ~/.venvs/pyscf-agent/bin/activate
python -m pip install --no-deps \
  -r distribution/offline/requirements-linux-x86_64-py312.lock
python -m pip install --no-deps dist/pyscf_agent-0.3.1rc1-py3-none-any.whl
python -m pip check
```

## Optional providers

Install optional providers on every execution host:

```bash
python -m pip install -e '.[block2]'              # Block2 DMRG
python -m pip install -e '.[embedding-runtime]'   # bridge dependencies for DMET
python -m pip install -e '.[dmft-runtime]'        # bridge dependencies for DMFT
python -m pip install 'libdmet @ git+https://github.com/gkclab/libdmet_preview.git@main'   # legacy libDMET
```

The `embedding-runtime` and `dmft-runtime` extras install only bridge
dependencies, not libDMET, libDMET2 or fcDMFT.

- **libDMET2** is a separate runtime. Follow the
  [libDMET2 installation steps](libdmet2.md#installation).
- **fcDMFT** has no package metadata. Add the directory that contains the
  `fcdmft/` package to `PYTHONPATH` on every execution host:

  ```bash
  export PYTHONPATH=/path/to/fcdmft/source-root:${PYTHONPATH:-}
  python -c "from pyscf_agent.providers.fcdmft import fcdmft_availability; print(fcdmft_availability())"
  ```

  The MPI-enabled solver is imported only during numerical execution.

## Offline Linux bundles

Use the [distribution guide](../../distribution/README.md#offline-bundles) to
build a bundle for the target Python version. Unpack and install it on the
target host without PyPI access or a Conda solve.

```bash
tar -xzf pyscf-agent-*-linux-x86_64-py310-*.tar.gz
cd pyscf-agent-*-linux-x86_64-py310-*
./install_offline.sh --prefix "$HOME/.venvs/pyscf-agent" --role server
source "$HOME/.venvs/pyscf-agent/bin/activate"
hash -r
pyscf-agent-configure check --role server
```

Use `./install_offline.sh --current --check-slurm` to install into an active
Conda environment with the same Python minor version. The installer verifies
the wheel checksums and the platform, installs only bundled wheels, runs
`pip check` and import checks, and optionally checks the Slurm commands.

If a running shell still reports `command not found`, run `hash -r` or call the
installed command directly:

```bash
"$(python -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/pyscf-agent-configure" check
```
