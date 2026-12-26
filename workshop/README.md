# CAFES workshop (2 hours, JupyterLab)

Hands-on introduction to strong correlation and CAFES for graduate students in
computational chemistry. No prior experience with multireference methods is
assumed. All calculations run on one CPU core in seconds to about two minutes.

## Contents

| Notebook | Topic | Time slot | Compute time* |
| --- | --- | --- | --- |
| `00_setup.ipynb` | Environment check, where results go, CAFES entry points | 10 min | 2 s |
| `01_why_strong_correlation.ipynb` | H₂ and N₂ bond breaking with plain PySCF: RHF/UHF/FCI, CCSD(T) failure, natural occupations | 20 min | 10 s |
| `02_cafes_adaptive_scan.ipynb` | Single CAFES calculation and its records; adaptive N₂ Study: diagnostics → routing → active-space review → CASSCF + NEVPT2; spot check against PySCF | 25 min | 35 s |
| `03_pes_correlation_map.ipynb` | The core case: 5 × 5 H₂O double-dissociation surface, checked by symmetry, against FCI reference energies (mean error, largest error, nonparallelity error) and at held-out geometries (interpolation error) | 30 min | 80 s |
| `04_bonus_avoided_crossing_lif.ipynb` | *(homework)* LiF ionic–covalent avoided crossing with SA-CASSCF; estimate of the electronic coupling | homework | 4 s |
| `05_model_hamiltonians.ipynb` | Hubbard dimer vs exact result; 6-site extended Hubbard ring U–V scan with automatic grid refinement; saved honeycomb DMET example; Web UI | 20 min | 90–140 s |

\* Measured on one core (`OMP_NUM_THREADS=1`) of a laptop. Older laptops may need
about twice as long.

Suggested schedule:

| Minutes | Activity | What students decide or check |
| --- | --- | --- |
| 0–10 | Introduction, notebook 00 | Can I reproduce a known result here? |
| 10–30 | Notebook 01 | Which part of the CCSD(T) curve is unreliable, and how do I notice? |
| 30–55 | Notebook 02 | Would I approve these active spaces? (Write one sentence; notebook 03 returns to it.) |
| 55–60 | Break (leave the kernels running) | |
| 60–90 | Notebook 03 | Vote: smaller average error or more consistent error? Where would one more calculation help most? |
| 90–110 | Notebook 05 with the Web interface | Where did the refinement spend its points, and what is still unresolved? |
| 110–120 | Closing discussion | see below |

**Closing question.** A calculation can converge, pass every automated check, and still
give the wrong answer. What evidence would make you trust it?

To save time in notebook 05, run the cells up to the scan and discuss the Hubbard dimer
while the scan runs. The saved DMET example can be left for later.

Notebook 04 is homework.

`cafes_workshop.py` holds small helpers the notebooks import (waiting for a
background Study, stripping units, printing tables, starting the Web interface).
`check_env.py` is the environment check that notebook 00 runs,
`execute_notebooks.py` refreshes the executed copies, and `requirements.txt` lists what pip installs.
`data/` holds the FCI reference energies of H₂O for notebook 03 and the script that calculated them.
`executed/` contains copies of all notebooks with their outputs, as a fallback if a
calculation fails or runs too slowly during the session.

## Setup

Everything runs on the student's own laptop; no cluster or server account is
needed. Install before the session: the download is about 150 MB (installed size
about 450 MB), which is slow when a whole room downloads at once.

1. Get the workshop folder together with the examples it uses:

   ```bash
   git clone --branch v0.3.1rc9 --depth 1 https://github.com/lith0419/CAFES.git
   cd CAFES
   ```

   (or download and unpack the source snapshot of the 0.3.1rc9 release).

2. Install CAFES and JupyterLab with pip into a virtual environment:

   ```bash
   python3 -m venv cafes-workshop
   source cafes-workshop/bin/activate
   python -m pip install -r workshop/requirements.txt
   ```

3. Check the environment and start JupyterLab:

   ```bash
   cd workshop
   OMP_NUM_THREADS=1 python check_env.py
   OMP_NUM_THREADS=1 jupyter lab
   ```

   Send the `SUMMARY` line of `check_env.py` to the instructors before the
   session.

Results go to `runs/` inside `workshop/`, or to `$PYSCF_AGENT_RUNS_DIR` if set.
Keep `examples/` next to `workshop/`: notebook 05 shows a figure from it, and the
Web interface lists its saved Studies.

**Web interface.** The last code cell of notebook 05 (`start_web_ui()`) starts
the CAFES Web interface on the student's laptop and shows a link that opens it.
It stops together with the notebook kernel.

**Python version.** CAFES needs Python 3.10 or newer, and 3.12 works on every
platform (Intel Macs have no prebuilt packages for 3.14 yet); `python3 --version`
shows yours. The `python3` that comes with macOS (Xcode command-line tools) is
3.9 and too old. Install a newer one from [python.org](https://www.python.org/downloads/),
with Homebrew (`brew install python@3.12`), or with
[Miniforge](https://github.com/conda-forge/miniforge)
(`conda create -n py312 python=3.12`, then `conda activate py312`), and run
step 2 with that Python. Conda is used here only to provide Python; CAFES
itself is still installed with pip.

PySCF does not run natively on Windows; Windows users need WSL2.

## After the workshop: your own server

The workshop needs no server. CAFES can also send calculations to any Slurm
server that you can reach over SSH: put your public key on the server and fill in
its address, your username and the CAFES installation there. The steps are in the
repository under
[Remote and Slurm execution](https://github.com/lith0419/CAFES/blob/main/docs/guides/remote-execution.md#ssh-to-slurm).

## Known issues

* **N₂ beyond 2.2 Å (only CAFES 0.3.0 and earlier).** These versions projected
  continued CASSCF orbitals in real space between geometries, which made the
  2.4 Å point converge to a wrong local solution. Do not extend the grid beyond
  2.2 Å with them. In later versions, CAS energies of the adaptive N₂ Study
  match cold-start PySCF CASSCF up to 2.6 Å.
* **Mirror-equivalent H₂O points.** In notebook 03, geometries related by
  r₁ ↔ r₂ should have identical energies, but in one or two of the ten pairs the CASSCF
  energies differ by up to about 1.4 mHa (about 2.5 mHa after NEVPT2). The fifth
  active orbital is O 2s on one side and the O 2pₓ lone pair on the other; both
  calculations converge. Part 3 of the notebook lets students find this
  themselves. Which pairs differ depends on the
  computer: 1.9/2.4 Å in our macOS runs, also 1.5/1.9 Å in a Linux run.

## Regenerating the executed copies

The notebooks in this folder are kept without outputs. After editing one,
refresh its executed copy from this folder:

```bash
OMP_NUM_THREADS=1 python execute_notebooks.py 02_cafes_adaptive_scan.ipynb
```

The script removes the personal link of the Web interface from the copy. Do not
publish a copy saved from JupyterLab, which still contains it.
