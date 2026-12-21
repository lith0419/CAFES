# CAFES workshop (2 hours, JupyterLab)

Hands-on introduction to strong correlation and CAFES for graduate students in
computational chemistry. No prior experience with multireference methods is
assumed. All calculations run on one CPU core in seconds to about a minute.

## Contents

| Notebook | Topic | Teaching time | Compute time* |
| --- | --- | --- | --- |
| `00_setup.ipynb` | Environment check, where results go, CAFES entry points | 10 min | 2 s |
| `01_why_strong_correlation.ipynb` | H₂ and N₂ bond breaking with plain PySCF: RHF/UHF/FCI, CCSD(T) failure, natural occupations | 20 min | 10 s |
| `02_cafes_adaptive_scan.ipynb` | Single CAFES calculation and its records; adaptive N₂ Study: diagnostics → routing → active-space review → CASSCF + NEVPT2; spot check against PySCF | 25 min | 45 s |
| `03_pes_correlation_map.ipynb` | 5 × 5 H₂O double-dissociation surface: correlation-risk map and routed methods | 15 min | 85 s |
| `04_bonus_avoided_crossing_lif.ipynb` | *(bonus / homework)* LiF ionic–covalent avoided crossing with SA-CASSCF | 10 min | 2 s |
| `05_model_hamiltonians.ipynb` | Hubbard dimer vs exact result; 6-site extended Hubbard ring U–V scan with grid refinement; saved honeycomb DMET example; Web UI | 20 min | 70 s |

\* Measured on one core (`OMP_NUM_THREADS=1`) of a laptop. Allow about twice as
long on a busy shared node.

Suggested schedule: 0–10 introduction (slides), 10–20 notebook 00, 20–40
notebook 01, 40–65 notebook 02, 65–70 break, 70–85 notebook 03, 85–105
notebook 05 with the Web UI demo, 105–115 notebook 04 if time allows (else
homework), 115–120 questions.

`cafes_workshop.py` holds small helpers the notebooks import (waiting for a
background Study, stripping units, printing tables). `check_env.py` is the
environment check that notebook 00 runs. `executed/` contains copies of all
notebooks with their outputs, as a fallback if a calculation fails or runs too
slowly during the session.

## Preparing a shared JupyterHub (instructors)

Per student: 1–2 cores and 4 GB of memory. For 40 students this is 40–80 cores
and about 160 GB, i.e. one or two ordinary compute nodes.

1. **Shared environment.** Create the environment once in a shared, read-only
   location. `environment.yml` installs CAFES 0.3.1rc1 from PyPI, so no source
   build is needed:

   ```bash
   export CONDA_SOLVER=classic
   conda env create --prefix /shared/envs/cafes-workshop --file workshop/environment.yml
   conda activate /shared/envs/cafes-workshop
   pyscf-agent-configure check
   ```

2. **Kernel with thread limits.** Register a kernel that limits BLAS/OpenMP
   threads, otherwise every student's PySCF uses all cores of the node:

   ```bash
   python -m ipykernel install --name cafes-workshop --display-name "CAFES workshop" \
     --env OMP_NUM_THREADS 1 --env OPENBLAS_NUM_THREADS 1 --env MKL_NUM_THREADS 1
   ```

   Use `--prefix` or a system-wide kernel directory so that all students see it.

3. **Reservation.** Ask the cluster administrators for a Slurm reservation for
   the workshop hours, and preset the Jupyter launch form (partition,
   1–2 cores, 4 GB, 3 hours), so that 40 sessions do not queue at the start.

4. **Student copy.** Each student copies this `workshop/` folder into their
   own home or scratch directory and opens it in JupyterLab. Results go to
   `runs/` inside that folder, or to `$PYSCF_AGENT_RUNS_DIR` if set. Notebook
   05 shows a figure from `../examples/`; copy `examples/studies/example-honeycomb-afm/`
   along with the folder or the cell prints a note instead.

5. **Dry run.** Log in as a test user the day before, select the
   "CAFES workshop" kernel and run every notebook from top to bottom.

### The Web UI inside JupyterHub

Notebook 05 ends with `pyscf-agent-web`. On a laptop, open
`http://127.0.0.1:8000/`. On JupyterHub each student's server needs to be
reachable through the hub; with
[`jupyter-server-proxy`](https://github.com/jupyterhub/jupyter-server-proxy)
installed in the environment, a student opens `<their-lab-url>/proxy/8000/`.
If the proxy cannot be installed, show the Web UI from the instructor's
screen; the notebooks do not depend on it.

## Running locally (students on their own laptops)

Get the workshop folder together with the examples it uses:

```bash
git clone --branch v0.3.1rc1 --depth 1 https://github.com/lith0419/CAFES.git
cd CAFES
```

(or download and unpack the source snapshot of the 0.3.1rc1 release). Then
install CAFES and JupyterLab with either Conda:

```bash
export CONDA_SOLVER=classic
conda env create --file workshop/environment.yml
conda activate cafes-workshop
```

or plain pip in a virtual environment (Python 3.10 or newer):

```bash
python3 -m venv cafes-workshop
source cafes-workshop/bin/activate
python -m pip install "pyscf-agent==0.3.1rc1" jupyterlab
```

Then check the environment and start JupyterLab:

```bash
cd workshop
OMP_NUM_THREADS=1 python check_env.py
OMP_NUM_THREADS=1 jupyter lab
```

PySCF does not run natively on Windows; Windows users need WSL2.

## Known issues (CAFES 0.3.1)

* **N₂ beyond 2.2 Å (fixed in 0.3.1).** CAFES 0.3.0 and earlier projected
  continued CASSCF orbitals in real space between geometries, which made the
  2.4 Å point converge to a wrong local solution. In 0.3.1, CAS energies of
  the adaptive N₂ Study match cold-start PySCF CASSCF up to 2.6 Å. Do not
  extend the grid beyond 2.2 Å with CAFES 0.3.0.
* **Mirror-equivalent H₂O points.** In notebook 03, geometries related by
  r₁ ↔ r₂ should have identical energies; the CASSCF energies differ by up to
  about 1 mHa (about 3 mHa after NEVPT2), so the two sides converged to
  different local solutions. This is invisible on the 0.3 Ha scale of the plot.

## Regenerating the executed copies

The notebooks in this folder are kept without outputs. After editing one,
refresh its executed copy from this folder:

```bash
OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute 02_cafes_adaptive_scan.ipynb --output-dir executed
```
