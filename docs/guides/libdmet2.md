# libDMET2 DMET

The `libdmet2` provider runs DMET through a separately installed libDMET2
library. Select it with `embedding.provider="libdmet2"`; the task type picks the
contract:

| Task | Route | Impurity solvers |
| --- | --- | --- |
| `model_hamiltonian` | Single-band Hubbard models, native RDMET/UDMET, translated cells or finite graphs | FCI, CCSD, optional Block2 |
| `periodic` | Restricted HF, reviewed complete IAO+PAO subspace, native RDMET | FCI, CCSD |

Model requests without an explicit provider still use the legacy `libdmet`
provider. Accepting a parameter set does not mean that it converges.

## Installation

libDMET2 is GPL-3.0 and is not distributed with CAFES: the wheel, source
distribution, release snapshots and offline bundles contain only the adapter.
Build and install it yourself on every execution host.

1. Install the bridge dependencies: `python -m pip install -e '.[embedding-runtime]'`.
2. Check out a fixed revision of [zhcui/libdmet2](https://github.com/zhcui/libdmet2).
   The upstream package is also called `libdmet` and has no install metadata, so
   CAFES provides a builder that renames it to `libdmet2`. Run it from a CAFES
   source checkout:

   ```bash
   libdmet2_wheel=$(python tools/package_libdmet2_namespace.py \
     --source-root /path/to/libdmet2-source --output dist/libdmet2)
   python -m pip install --no-deps "$libdmet2_wheel"
   python -c 'from pyscf_agent.providers.libdmet2.availability import libdmet2_availability; print(libdmet2_availability())'
   ```

The builder rewrites imports in a copy, keeps the upstream license text and
per-file notices, records the source provenance and declares
`License-Expression: GPL-3.0-only`. The resulting `cafes-libdmet2` wheel is a
separate distribution; keep it out of CAFES archives and wheelhouses.

`libdmet` (legacy) and `libdmet2` can then be imported side by side. The
availability check reports the `libdmet2` installation, version and namespace
manifest, and rejects a legacy API or mixed installations under `libdmet2`. The
periodic provider never falls back to `libdmet`. Do not put the original
libDMET2 checkout on `PYTHONPATH`: its unrenamed package would shadow legacy
libDMET.

Do not install the upstream `requirements.txt` as is: it pins PySCF 2.5.0 and
NumPy 1.26.4, whereas CAFES requires PySCF 2.13.x. The benchmarks below pass
with PySCF 2.13.1 and unmodified upstream sources. MPI, Block2, Wannier90 and
the executables in upstream `settings.py` are not needed for FCI/CCSD.

## Model Hamiltonians

Both model providers share the `model_hamiltonian.solver.dmet` contract and
validation. Set `{"embedding": {"provider": "libdmet2"}}` on a task, or
`base_task.embedding.provider` on a Study; cases, retries, refinement and
exported scripts keep it. The host must report `model_dmet_available=true`, and
Block2 impurities need Block2. In the Web UI choose **Model Hamiltonian → DMET**
and the provider; the Study Planner has the same control.

| Feature | Supported |
| --- | --- |
| Hamiltonian | Single-band Hubbard with site-dependent U and onsite energies, hopping and intersite V from the Builder graph |
| Translated routes | Periodic chains, rings and square lattices, or translation-checked Builder cells (including multi-site cells) |
| Finite graphs | Open boundaries, translation-breaking parameters, complete disjoint partitions, unequal fragments |
| Fragments | Primitive cell, `impurity_shape`/`impurity_size`, explicit `fragments[].site_ids`, `honeycomb_hexagon` partitions |
| References | Restricted and unrestricted; variable filling; fixed nonzero `Nalpha-Nbeta` only for translated representative fragments |
| Baths | Interacting by default; noninteracting on request; `bath_spin_dimension_policy="max"` only with a noninteracting bath |
| Initialization | Zero correlation potential, PM/AF/FM/CDW seeds, or a qualified density-only warm start |
| Controls | Outer iterations, energy/density tolerances, mixing, DIIS, trace fixing, solver memory/cycles/tolerance |

The [honeycomb example](../../examples/libdmet2_honeycomb_uv.json) uses an
eight-site lattice with a `[1, 2]` impurity (four sites); the same impurity
shape works on the 16×16 lattice. `[1, 2]` is one representative impurity cell.

**Execution mode.** An explicit `execution_mode` is kept. Otherwise U-only
periodic models may use `translational`, and models with V use `finite_graph`.
Translated U+V requires translation-equivalent Builder metadata and
`interacting_bath=false`. Do not change the graph, spin, bath or solver to make
an input fit.

**Temperature.** FCI runs at zero temperature unless
`impurity_solver_options.beta` is set; CCSD defaults to beta = 1000, and
`smearing=false` turns this off. Beta affects mean-field occupations and
fitting only; the impurity solves are ground-state. Block2 keeps its own
schedules, convergence checks and MPS continuation.

**Energies.** With a noninteracting bath, interactions are kept only on the
impurity, and the energy uses the full Hamiltonian with democratic weights and
a frozen-environment correction. With an interacting bath, the full
interaction is projected into the embedding basis. Finite-graph fragment
energies sum to the total; translated results report a representative-cell
energy and a lattice estimate. Both report `energy_per_site`.

**Convergence.** `energy_tolerance` applies to the change of the graph total
(`finite_graph`) or of the representative-cell energy (translated routes),
without rescaling: for a four-site cell, 1e-6 per cell is 2.5e-7 per site.
Saved runs keep their `convergence_contract.energy_measure`. Success requires
energy and mean-field density convergence, converged impurity solves, particle
conservation, valid embedding bases and a consistent energy reconstruction.
Density-fit residuals and correlation-potential changes are diagnostics.

**Continuation.** Warm starts use `reference_density_source` with a checksum or
a Study source case and Run; a change of beta needs `allow_beta_change=true`.
Automatic donor selection stays within one provider; an explicit compatible
density can cross providers, with provenance recorded. Unconverged results
cannot be donors. Native HDF5/JSON files are kept as diagnostics
(`restart_supported=false`).

Not supported: native checkpoint restart, excited-state DMET, phonons, 3D models
rejected by the validator, and nonzero-spin finite-graph partitions.

## Periodic ab initio DMET

The contract covers a 3D closed-shell RHF cell with GDF, `exxdiv="none"` and a
zero-shift Γ-centered k mesh; the HF has no smearing. The correlated subspace is
the complete IAO+PAO space. Set `embedding.provider="libdmet2"`,
`embedding.localization_method="iao_pao"`, `embedding.include_pao=true` and
`solver.name="dmet"`.

**Fragments.** Without `embedding.fragments` (or with `[]`), one fragment covers
the whole cell. Explicit fragments have a unique `fragment_id`, an optional
`label` and `orbital_indices`: zero-based positions in the localized unit-cell
basis listed in the orbital audit, not atom indices. Fragments must be
disjoint, cover every orbital (including PAOs) and contain at least one valence
IAO. Weights, multiplicities, per-fragment solvers and partial coverage are not
supported. Several fragments each get their own correlation potential; only a
single whole-cell fragment at Γ has no bath.

| Option | Default | Meaning |
| --- | --- | --- |
| `impurity_solver` | `"fci"` | `"fci"` or `"ccsd"` |
| `max_iterations` | `50` | Outer DMET iterations |
| `energy_tolerance` | `1e-6` | Hartree per cell |
| `mean_field_density_tolerance` | `1e-4` | Mean-field density change |
| `fit_max_iterations` | `200` | Correlation-potential fitting iterations |
| `beta` | `1000.0` | Inverse temperature of the DMET loop |
| `solver_tolerance` | `1e-8` | Impurity solver tolerance |
| `solver_max_cycle` | `200` | Impurity solver iterations |
| `solver_max_memory_mb` | `4000` | Impurity solver memory |

Frozen cores, active-space truncation, custom interactions, UHF/GDMET, DFT
references, molecular DMET and restarts are outside this contract, even where
upstream supports them.

**Review.** The first run computes HF and writes the orbital audit with
`approval.status="requires_user_review"`. After review, apply the returned
`approval.task_spec_patch`, set `embedding.approved=true`, keep the four
artifact references and checksums, and resubmit. Any change to the structure,
localization, source, or fragment membership, IDs or order needs a new
preparation. Approvals made before the move to the `libdmet2` namespace must be
redone. Examples: [periodic H2](../../examples/libdmet2_periodic_h2.json)
(GTH-SZV, 1×1×3 k mesh) and [H4 with two fragments](../../examples/libdmet2_periodic_h4_fragments.json)
(indices `[0, 1]` and `[2, 3]`).

**Results.** The energy is in Hartree per unit cell (not summed over k points;
the impurity solver energy is not the DMET energy). `periodic_dmet.fragment_results`
records each fragment's orbitals, impurity/bath counts and basis audit;
`impurity_solver_details` records the solver calls. Impurity populations may be
fractional and must sum to the cell electron count; `energy_decomposition` must
reconstruct the cell energy. With several fragments, the native
`density_fit_error` refers to the last fragment only and is a diagnostic.

Each embedding basis is checked before the impurity SCF. Too many embedding
columns, a rank deficiency or lost orthonormality fails the run with no DMET
energy; bath orbitals are never dropped silently. An approved partition can
still fail this check.

## Working files and concurrency

Upstream libDMET2 writes fixed file names (`fdmet.h5`, `diis_dmet.h5`,
`ham_imp_0.h5`, `fcc.h5`, `mu_history.json`) and obeys a `STOP` file, so every
attempt runs in a fresh directory. The working directory, output capture,
logger settings and native state are process-wide: serialize runs in one
process, or use separate worker processes and scratch directories. Upstream
checkpoint files are kept as evidence but cannot be used to continue a run.

## Verification

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m unittest discover -s tests/pyscf_agent -t . -p 'test_libdmet2*.py'
python -m unittest tests.pyscf_agent.test_distribution_scripts \
  tests.pyscf_agent.test_distribution_payload_policy
python -m unittest tests.computational_study_agent.test_wiki_retriever \
  tests.computational_study_agent.test_llm_wiki \
  tests.computational_study_agent.test_wiki_curation
```

Native tests skip when the runtime is missing; check the skips before claiming
coverage. The model tests include [contract parity](../../tests/pyscf_agent/test_libdmet2_model_contract_parity.py)
with the legacy provider and [workflow tests](../../tests/pyscf_agent/test_libdmet2_model_workflow.py).
The Block2 bridge is covered only with a mock runner.

[`tools/verify_libdmet2.py`](../../tools/verify_libdmet2.py) runs native
benchmarks, each in a fresh subprocess and scratch directory:

```bash
python -B tools/verify_libdmet2.py \
  --source-root "$(python -c 'import pathlib, libdmet2; print(pathlib.Path(libdmet2.__file__).parent.parent)')" \
  --namespace libdmet2 --output /path/to/new-report \
  --case adapter_gamma_h2_fci --case workflow_h2_fci --timeout 600
```

| Cases | Check |
| --- | --- |
| `hubbard_1d_rhf`, `periodic_h2_rhf` (default) | Upstream reference energies |
| `adapter_gamma_h2_fci`, `adapter_gamma_h2_ccsd` | Whole-cell energy against independent PySCF FCI |
| `workflow_h2_fci`, `workflow_h2_ccsd` | Preparation, approval, execution and quality checks |
| `workflow_multifragment_h4_*` | Γ and 3-k-point FCI/CCSD, reversed order, PAOs, unequal partitions, expected rank rejection |
| `coexistence_legacy_first`, `coexistence_libdmet2_first` | Sequential legacy/new/legacy runs in one interpreter |

Only the upstream cases accept `--namespace libdmet` with an original checkout.
The output directory must not contain `summary.json`; `--keep-work-dir` keeps the
scratch files and `--help` lists all cases. Threads are pinned to 1, and a
timeout or scientific failure gives a nonzero exit code.

## Code

| Responsibility | Source |
| --- | --- |
| Runtime discovery | [availability.py](../../pyscf_agent/providers/libdmet2/availability.py) |
| Execution lock, working directory, error evidence | [runtime.py](../../pyscf_agent/providers/libdmet2/runtime.py) |
| Shared checks | [evidence.py](../../pyscf_agent/providers/libdmet2/evidence.py) |
| Model contract and results | [model_contracts.py](../../pyscf_agent/providers/libdmet2/model_contracts.py), [model.py](../../pyscf_agent/providers/libdmet2/model.py) |
| Model numerical routes | [model_adapter.py](../../pyscf_agent/providers/libdmet2/model_adapter.py), [model_finite_graph.py](../../pyscf_agent/providers/libdmet2/model_finite_graph.py) |
| Periodic approval and route | [preparation.py](../../pyscf_agent/providers/libdmet2/preparation.py), [module.py](../../pyscf_agent/providers/libdmet2/module.py), [adapter.py](../../pyscf_agent/providers/libdmet2/adapter.py) |
| Wheel builder and release exclusion | [package_libdmet2_namespace.py](../../tools/package_libdmet2_namespace.py), [distribution](../../distribution/README.md) |

The model request parser, density continuation and Block2 support share
helpers with the legacy provider but do not import the legacy library.

## Open work

- Real Block2 DMRG impurities (FCI comparison, MPS continuation).
- FCI/CCSD cost estimates; a sparse interaction tensor for finite graphs.
- Availability checks files and source identity, not a successful solve; run a
  smoke test on the host after changing the runtime.
- Restricted 2RDMs give double occupancy only; cross-fragment two-body
  observables and restarts need new contracts.

## Recorded benchmarks (2026-10-22)

macOS arm64, Python 3.12.14, PySCF 2.13.1, NumPy 2.5.3, SciPy 1.18.1, h5py 3.16.0,
no MPI. The reports under `reports/verification/libdmet2-2026-10-22/` are local
and not in the repository; rerun the harness to reproduce them.

<details>
<summary>Energies</summary>

Upstream source SHA-256 (153 files):
`30c6f14350f46092748d59b26a22f7082f3140074c15c8a1442f1fe741b5e9b2`.

| Case | Energy | Check |
| --- | --- | --- |
| 1D Hubbard, 18 sites, 2-site impurity, U/t = 4, CCSD | −1.191162485626002 t per cell | Upstream reference, error 1.64e-7 |
| Periodic H2, 3-21G, 1×1×3, CCSD | −0.8605060378464138 Ha/cell | Upstream reference, error 3.40e-7 |
| Γ H2/3-21G, FCI | −0.8724959441562177 | Independent FCI, error 4.44e-16 |
| Γ H2/3-21G, CCSD | −0.8724959441562166 | Independent FCI, error 6.66e-16 |
| H2/GTH-SZV, 1×1×3, FCI workflow | −0.8605296161062965 | Review, approval and quality checks |
| H2/GTH-SZV, 1×1×3, CCSD workflow | −0.8610518666181312 | Review, approval and quality checks |
| H4 Γ, GTH-SZV, 2+2, FCI | −1.8306316363220179 | Independent FCI, error 2.66e-15 |
| H4 Γ, GTH-SZV, 2+2, CCSD | −1.8306104561538408 | PySCF CCSD, difference 1.59e-10 |
| H4 1×1×3, GTH-SZV, 2+2, FCI | −1.9930182008432678 | Native RDMET, difference 3.95e-8 |
| H4 1×1×3, GTH-SZV, 2+2, CCSD | −1.993001220110769 | Native RDMET, difference 5.26e-7 |
| H4 Γ, GTH-DZV with PAOs, 4+4, FCI | −1.874391831610415 | Native RDMET, difference 8.70e-12 |
| H4 Γ, GTH-SZV, 1+3, FCI | −1.828627894799415 | Native RDMET, difference 1.48e-11 |

Periodic energies are in Ha/cell. Reversing the two H4 fragments changed the
energy by zero. The H4 Γ GTH-DZV 2+6 partition was rejected as expected, with no
DMET energy. The renamed wheel reproduced all energies exactly, and both
coexistence orders left the legacy Hubbard energy unchanged.

</details>
