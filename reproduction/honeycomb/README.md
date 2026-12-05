# Extended honeycomb Hubbard model

DMET scans of the half-filled extended Hubbard model on the honeycomb lattice,
preceded by a mean-field test of the lattice size. The study shows the
lattice-size check for periodic model Hamiltonians and the adaptive
refinement of a two-parameter scan started from competing antiferromagnetic
(AFM) and charge-density-wave (CDW) densities. The archived results
correspond to Figure 5 and Figure S5 of the CAFES paper.

Run commands from the repository root after setting up the environment in
[../README.md](../README.md).

## Mean-field lattice-size check

The [lattice-size StudySpec](tdl.study-spec.json) runs collinear periodic KUHF
at half filling on the two-site honeycomb primitive cell, with Fermi smearing at
β = 1000 and per-cell SCF energy and gradient thresholds of 1e-10 and 1e-8. It
covers four parameter points, (U/t, V/t) = (1, 1), (8, 1), (2, 6) and (6, 2), and
both AFM and CDW seeds: 136
calculations giving two nine-point series per point and seed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  pyscf-computational-study reproduction/honeycomb/tdl.study-spec.json \
  --executor local --work-dir runs/reproduction/honeycomb-tdl
```

Set `STUDY` to the `work_dir` printed by the command.

```sh
python reproduction/check.py honeycomb-tdl --report "$STUDY/study-report.json"
```

The report records the errors plotted in Figure S5 (16×L relative to 16×64 and L×64
relative to 64×64) and the size decision. Square meshes are compared with
64×64; a mesh qualifies when both SCFs converge to the same order and the
errors stay below the tolerances: 1e-3 for mean double occupancy, absolute
charge imbalance and staggered magnetization, and 5e-4 per site for the
energy. The energy tolerance is a researcher override of the Registry default
of 1e-4 and is recorded in the report. The largest 16×16 energy error is
4.33e-4 per site, so 16×16 qualifies for all eight branches and is selected;
with the default tolerance, five branches qualify and 64×64 is selected. Add
square meshes to `candidate_sizes` to evaluate other choices.

`check.py` compares the report with the
[archived reference](tdl-reference.json). In the locked Python 3.10.20
environment, all 136 calculations converged and reproduced the archived final
states; the largest energy difference was 2.1e-13 per site.

## DMET interaction scans

The [AFM](afm.study-spec.json) and [CDW](cdw.study-spec.json) StudySpecs carry
the lattice graph and all solver settings. The archived scans contain 366 AFM and
253 CDW points through the third local round (nominal cap 300 points per seed;
the AFM cap was extended to 1000).

| Setting | Both seeds |
| --- | --- |
| Lattice | 16×16 primitive cells, periodic boundaries, 512 sites, 768 nearest-neighbor bonds, 256 electrons per spin, t = 1 |
| Embedding | Noninteracting bath in translational libDMET2; 128 four-site 1×2-cell impurities, one representative solve per iteration; four SVD bath orbitals per spin, eight embedding orbitals |
| Reference and impurity solver | Unrestricted mean field, β = 1000, AFM or CDW density bias 0.2, zero initial correlation potential, ground-state FCI |
| Outer convergence | Change in energy per four-site cell below 1e-6, maximum change in the mean-field density below 1e-4, required provider checks pass |
| Other numerical controls | Density-fitting tolerance 1e-4, FCI tolerance 1e-10 and at most 200 cycles, mixing 0.2, outer DIIS from iteration 4 with four vectors, preliminary impurity SCF DIIS |
| Retry | At most 200 outer iterations; an unconverged point is restarted from the same initial density with at most 400 iterations, the first step of the ordered retry sequence that CAFES now provides. An unresolved point stops refinement. |
| Initial grid | U/t ∈ {1, 2, 4, 8}, V/t ∈ {0, 1, 2, 4}, 16 points per seed |
| Refinement | Interpolation tolerances 0.05 for energy per site and 0.01 for mean double occupancy; `max_local_round=3` keeps the round-three edge probes and excludes round-four centers |
| Slurm resources | 4 CPUs and 32 GiB per point, up to 3 simultaneous jobs per seed, 64 GiB per controller |

```sh
for seed in afm cdw; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    pyscf-computational-study "reproduction/honeycomb/$seed.study-spec.json" \
    --executor local --work-dir "runs/reproduction/honeycomb/$seed" --postprocess
done
```

Set `AFM_STUDY` and `CDW_STUDY` to the `work_dir` values printed for the two runs.

```sh
python reproduction/honeycomb/plot.py \
  "$AFM_STUDY/study-report.json" "$CDW_STUDY/study-report.json" \
  --output runs/reproduction/honeycomb/voronoi.png
```

On Slurm, replace `--executor local` with `--executor slurm --slurm-config
"$SLURM_CONFIG" --slurm-profile "$HONEYCOMB_PROFILE"`.

To collect an interrupted run, set `STUDY` to the generated subdirectory for that
run and use its saved plan with the original executor settings and `--work-dir`.
For a local run, use the following command.

```sh
pyscf-computational-study --saved-plan "$STUDY/study-plan.json" --collect-only \
  --executor local --work-dir "$(dirname "$STUDY")"
```

## Initial-grid check

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python reproduction/check.py honeycomb --work-dir runs/reproduction-check
```

Runs the 16-point initial grids of the [AFM](afm-round0.study-spec.json) and
[CDW](cdw-round0.study-spec.json) scans without adaptive points (32 points on
the full 512-site lattice). It verifies the seed, provider, fixed bath and
quality checks, then compares the energy per site and mean double occupancy
with the [archived reference](round0-reference.json) within 5e-4 each; this
comparison tolerance is independent of the solver's tighter stopping criteria.

Use an x86-64 Linux worker for a direct comparison with the archived Amarel
numbers (NumPy and SciPy with OpenBLAS 0.3.29 and 0.3.28). On Amarel all 32
points passed. With the same pinned versions on macOS arm64 and Accelerate,
all 32 points converged but four exceeded the comparison tolerance (AFM at
(U, V) = (2, 2), (2, 4) and (4, 4), CDW at (4, 4)); the check reports these
differences as failures.
