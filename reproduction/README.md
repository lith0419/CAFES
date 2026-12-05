# Reproducible studies

This directory contains complete, version-pinned inputs for three CAFES
studies, together with the commands to run them and checks against archived
results. They are the studies reported in the CAFES paper (see
[CITATION.cff](../CITATION.cff)), and they also serve as worked examples of
three CAFES workflows that can be adapted to other systems.

| Study | Workflow it demonstrates | Instructions | Quick check |
| --- | --- | --- | --- |
| Lutein, DMRG-CASSCF along a bond-length-alternation coordinate | Active-space selection and orbital/MPS continuation between geometries | [lutein/](lutein/README.md) | One geometry with a reduced active space |
| Extended honeycomb Hubbard model, mean-field lattice-size test | Lattice-size convergence check before periodic embedding calculations | [honeycomb/](honeycomb/README.md#mean-field-lattice-size-check) | Full test (136 KUHF calculations) |
| Extended honeycomb Hubbard model, DMET scans | Adaptive refinement of a two-parameter scan with competing initial densities | [honeycomb/](honeycomb/README.md#dmet-interaction-scans) | 16-point initial grids |

Run all commands from the repository root.

## Environment

[environment.yml](environment.yml) pins the versions used for the archived
results (Python 3.10.20, NumPy 2.2.6, SciPy 1.15.3, PySCF 2.13.1, Block2 0.5.3).
Other versions supported by CAFES can be used to run the workflows, but
numerical agreement with the archived results is checked only for this
environment.

```sh
conda env create --file reproduction/environment.yml
conda activate cafes-reproduction
python -m pip install -e .
```

For the DMET studies, [build the libDMET2 wheel](../docs/guides/libdmet2.md#installation)
and install the same wheel in the pinned environment on every worker.
[providers.json](providers.json) records the source and wheel SHA-256 values for
the archived results. Check libDMET2 availability before running a study.

```sh
python -c 'from pyscf_agent.providers.libdmet2.availability import libdmet2_availability; print(libdmet2_availability())'
```

## Quick checks

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python reproduction/check.py lutein --work-dir runs/reproduction-check
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python reproduction/check.py honeycomb --work-dir runs/reproduction-check
```

Each check runs a reduced calculation, compares it with an archived reference,
and reports any difference beyond its tolerance as a failure. Use them to
verify an installation before running a full study. The tolerances and
references are listed in the study READMEs.

## Adapting a study

Every study is defined by StudySpec files that can be run with
`pyscf-computational-study` or opened in the Study Planner. To apply a workflow
to another system, copy the StudySpec and change the system and parameter
fields; the settings tables in the study READMEs explain each choice. The
lattice-size test, for example, takes its parameter points, seeds, mesh sizes
and tolerances from the `lattice_size_convergence` block, and tolerances that
differ from the Registry defaults are recorded in the report.

## Notes

- The full lutein calculation reuses the original orbital and MPS
  checkpoints, which are not part of the repository; see
  [lutein/README.md](lutein/README.md#full-calculation).
- For a direct comparison with the archived numbers, use an x86-64 Linux
  worker; other BLAS libraries can give small differences (see
  [honeycomb/README.md](honeycomb/README.md#initial-grid-check)).
- Slurm execution is described in the
  [remote execution guide](../docs/guides/remote-execution.md).
