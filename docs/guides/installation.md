# Installation

CAFES requires Python 3.10 or newer on Linux or macOS; on Windows use WSL2.
PySCF and the other runtime dependencies are declared in `pyproject.toml` and
are installed by pip as prebuilt wheels, so nothing is compiled.

## pip (recommended)

```bash
python3 -m venv ~/.venvs/pyscf-agent
source ~/.venvs/pyscf-agent/bin/activate
python -m pip install -U pip
python -m pip install pyscf-agent
pyscf-agent-configure check
pyscf-agent-configure verify-install
```

To install a downloaded wheel instead of the PyPI release:

```bash
python -m pip install dist/pyscf_agent-0.3.1rc6-py3-none-any.whl
```

`python3 --version` must report 3.10 or newer. The `python3` of the macOS
command-line tools is 3.9; install a newer Python from python.org, Homebrew or
Miniforge (`conda create -n py312 python=3.12`) and create the virtual
environment with it. Conda then only provides Python; CAFES is still installed
with pip.

Check a host for a specific role with:

```bash
pyscf-agent-configure check --role local
pyscf-agent-configure check --role server
pyscf-agent-configure check --slurm
```

## Source checkout (development)

```bash
git clone https://github.com/lith0419/CAFES.git
cd CAFES
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
python -B -m unittest discover -s tests -t . -p 'test*.py'
```

The `dev` extra adds Ruff, mypy and the build tools (`build`, `wheel`,
`setuptools>=77`) used by `python -m build`, `pyscf-agent-configure
verify-install` and installs with `--no-build-isolation`.

## Locked dependencies on Linux

On Linux x86_64 with PyPI access, the committed locks give a complete
dependency set (`py310` to `py314`; glibc ≥ 2.17, or ≥ 2.28 for Python 3.14):

```bash
python3.12 -m venv ~/.venvs/pyscf-agent
source ~/.venvs/pyscf-agent/bin/activate
python -m pip install --no-deps \
  -r distribution/offline/requirements-linux-x86_64-py312.lock
python -m pip install --no-deps dist/pyscf_agent-0.3.1rc6-py3-none-any.whl
python -m pip check
```

## Conda (optional)

Conda can provide the compiled dependencies from conda-forge instead of PyPI
wheels. From a source checkout:

```bash
conda env create --file config/environments/conda.yml
conda activate pyscf-agent
python -m pyscf_agent.configure install
pyscf-agent-configure check
```

`configure install` installs the checkout in editable mode and skips compiled
dependencies already provided by Conda. Missing compiled dependencies are
installed one at a time; `--batch` requests a single solve, and `--dry-run`
prints the commands. If the default solver fails on an old Conda, retry with
`CONDA_SOLVER=classic`, which is slower.

## Optional providers

Install optional providers on every execution host (in a source checkout,
use `-e '.[block2]'` and so on instead of the package name):

```bash
python -m pip install 'pyscf-agent[block2]'              # Block2 DMRG
python -m pip install 'pyscf-agent[embedding-runtime]'   # bridge dependencies for DMET
python -m pip install 'pyscf-agent[dmft-runtime]'        # bridge dependencies for DMFT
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
sha256sum --check pyscf-agent-*-linux-x86_64-py310-*.tar.gz.sha256
tar -xzf pyscf-agent-*-linux-x86_64-py310-*.tar.gz
cd pyscf-agent-*-linux-x86_64-py310-*/    # the final slash selects the directory
./install_offline.sh --prefix "$HOME/.venvs/pyscf-agent" --role server
source "$HOME/.venvs/pyscf-agent/bin/activate"
hash -r
pyscf-agent-configure check --role server
```

Use `./install_offline.sh --current --check-slurm` to install into an active
virtual or Conda environment with the same Python minor version. The installer verifies
the wheel checksums and the platform, installs only bundled wheels, runs
`pip check` and import checks, and optionally checks the Slurm commands.

If a running shell still reports `command not found`, run `hash -r` or call the
installed command directly:

```bash
"$(python -c 'import sysconfig; print(sysconfig.get_path("scripts"))')/pyscf-agent-configure" check
```
