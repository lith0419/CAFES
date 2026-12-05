# Lutein DMRG-CASSCF

State-specific and four-state-averaged (SA4) DMRG-CASSCF calculations of
lutein along its bond-length-alternation (BLA) coordinate. The study shows how
CAFES selects and reviews a large active space and reuses converged orbitals
and MPSs between neighboring geometries. The archived results correspond to
Figure 4 of the CAFES paper.

Run commands from the repository root after setting up the environment in
[../README.md](../README.md).

## Inputs

- Geometries: 23 [XYZ files](../../examples/studies/example-lutein-sa4/geometries).
- [Geometry and continuation inventory](geometry-continuation.csv): BLA of each
  point (from the Giannì et al. input) and its orbital source.
- Plans behind the archived results:
  [state-specific](../../examples/studies/example-lutein-gs/study-plan.template.json)
  and [SA4](../../examples/studies/example-lutein-sa4/study-plan.template.json).
  The GS sources are the original M=2000 scan and its representative endpoints;
  the SA4 sources combine the control, endpoint, and cross-geometry transport
  Studies of the `lutein-four-paths-20260921` campaign.

The conjugated chain motivates a 20-electron, 20-orbital π space. The point-12
selection audit recorded a broad valence candidate of 228e/190o and a UNO
candidate of 20e/20o at the occupation window 0.02–1.98. Production used the
manually approved columns 146–165 of the aligned restart orbitals of each
geometry. The archived point-12 audit has SHA-256
`429e221758b88cae625c7b9a2cb4d4b001d333dd1bfa43f917d0b96d85f45bb2`.

## Settings

| Setting | State-specific | SA4 |
| --- | --- | --- |
| Basis and reference | def2-SVPD, restricted HF, 200 SCF iterations, 1e-8 Ha | Same |
| Density fitting | def2-svp-jkfit for SCF and CASSCF | Same |
| Active space | CAS(20e,20o), (10,10) active spin populations, manually approved columns 146–165 in the aligned 0-based restart basis | Same partition |
| Frozen core | 42 C/O 1s orbitals, 0-based columns 0–41, with the optimizer preserving the target SCF core | None |
| Roots | One SU(2) singlet | Four SU(2) singlets, each with weight 0.25 |
| Orbital initialization | Projected SCF density and active/external orbitals, Pipek–Mezey active localization, Fiedler order and a fresh MPS | Points 03, 17, 23: same-geometry state-specific orbitals, Pipek–Mezey localization, fresh four-root MPSs. Other 20 points: the recorded SA4 donor's orbitals and MPS. Minimum active-overlap threshold 0.90. |
| CASSCF | 200 macroiterations, 4 microiterations per macroiteration, 1e-7 Ha energy, 3.1623e-4 orbital gradient, 9.4868e-4 density change, 1e-12 augmented-Hessian tolerance | Same |
| DMRG | M=2000, 30 sweeps per call, energy tolerance 1e-8 Ha, discarded-weight tolerance 1e-6, conventional MPO, integral cutoff 1e-12, truncation cutoff 1e-20, random seed 1234 | Same; the energy criterion uses the largest change among the four roots |
| DMRG noise / Davidson thresholds | Sweeps 1–4 1e-4 / 1e-8, 5–7 1e-5 / 1e-9, 8–30 zero / 1e-9 | Same |
| Resources | 16 Block2 threads, one BLAS thread, 16 GiB Block2 stack plus memory for CASSCF integrals | Same solver settings; 16 CPUs, 192 GiB and a 48-hour limit per Slurm task |

## Full calculation

The full calculation reuses the original orbital and MPS donors, so it needs
the production archive with the projected SCF densities and the orbital/MPS
checkpoint trees. These binaries are not part of the repository; the committed
examples contain the plans, coordinates and reported results.
[prepare.py](prepare.py) reads the archive (read-only) and keeps the donors'
orbital and MPS identity fixed.

Order of the stages: the GS stage, then the SA4 anchors 03, 17 and 23, then the
SA4 continuation stages in the generated order. The same-geometry
state-specific controls at 03 and 17 are separate from the 42-frozen-orbital
GS curve, and the archived point-23 donor is the state-specific endpoint. A
preempted point-12 attempt was replaced by the saved calculation initialized
from point 14.

Mount or extract the archive on a filesystem accessible to the executor and
keep the directory following `source://cluster/` under `ARCHIVE`.
`--inventory-only` exports the complete StudySpecs and their checkpoint
inventory without the binaries; without the flag, the referenced binaries are
validated and local-path manifests are written next to the generated specs.

```sh
python reproduction/lutein/prepare.py --archive-root "$ARCHIVE" \
  --output runs/reproduction/lutein-inputs --inventory-only
python reproduction/lutein/prepare.py --archive-root "$ARCHIVE" \
  --output runs/reproduction/lutein-inputs
export PYSCF_CONFIG_FILE="$PWD/reproduction/lutein/pyscf_settings.py"
while IFS= read -r spec; do
  pyscf-computational-study "$spec" --executor local \
    --work-dir runs/reproduction/lutein || exit
done < runs/reproduction/lutein-inputs/study-specs.txt
```

On Slurm, run the same loop on the login host with `--executor slurm
--slurm-config "$SLURM_CONFIG" --slurm-profile "$LUTEIN_PROFILE"`, configure the
same `PYSCF_CONFIG_FILE` on the workers, and allocate the resources in the
table. The [Slurm guide](../../docs/guides/remote-execution.md) describes the
worker environment, scratch and recovery. To collect after an interruption,
use the original work directory, executor arguments and saved plan:

```sh
pyscf-computational-study --executor slurm --slurm-config "$SLURM_CONFIG" \
  --slurm-profile "$LUTEIN_PROFILE" --work-dir runs/reproduction/lutein \
  --saved-plan "$STAGE/study-plan.json" --collect-only
python reproduction/lutein/plot.py runs/reproduction/lutein/*/study-report.json \
  --output runs/reproduction/lutein-figure
```

The plot uses the SA4 S₀ energy at point 16 (BLA = 0.096 Å) as its common
reference. To test the plotter without the cluster, pass the archived
[GS report](../../examples/studies/example-lutein-gs/study-report.template.json)
and [SA4 report](../../examples/studies/example-lutein-sa4/study-report.template.json).

## One-geometry check

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python reproduction/check.py lutein --work-dir runs/reproduction-check
```

Runs point 03 with the [reduced StudySpec](point03-smoke.study-spec.json):
STO-3G, fixed-orbital CASCI(4e,4o) and M=16. The Block2 energy must agree with
the [FCI reference](point03-reference.json), −1676.1065861561608 Ha, within
5e-6 Ha, and both the workflow and the solver must converge. The check
exercises the Block2 active-space solver on the original molecule; the
production run additionally optimizes the CAS(20e,20o) orbitals and uses the
saved continuations.
