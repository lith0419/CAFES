# Platform Status

What CAFES can run today, the main limits of each route, the maintained
benchmarks and the open work. The registry (`get_capabilities`, or
`pyscf_agent.default_registry()`) is the authoritative list of options; this
page summarizes it.

## Supported calculations

| Domain | Runs | Limits |
| --- | --- | --- |
| Molecules | HF, DFT, MP2, CCSD, CCSD(T), FCI, CASCI, CASSCF (targeted roots, state averaging), SC-NEVPT2 | Post-HF methods need a converged reference; state averaging within one spin/symmetry sector; NEVPT2 for spin-adapted CAS and root 0 only |
| Molecular extras | SCF density fitting, restricted/ROHF DF-CASSCF (FCI or Block2), Boys/Pipek–Mezey localization, UNO and UHF-density starts, frozen orbitals | No unrestricted DF-CASSCF; Block2 CASCI uses conventional active integrals |
| Block2 DMRG (optional) | DMRG-CASCI, single-state and state-averaged DMRG-CASSCF, finite-model DMRG; orbital ordering, RDMs, entanglement, root tracking, MPS continuation | No different-spin averaging, unrestricted DMRG-CASSCF or transition-RDM tracking |
| Model Hamiltonians | Finite Hubbard-type models with MP2, CCSD, CCSD(T), FCI, Block2; Bloch tight-binding bands, DOS and filling; lattice-size check for KUHF energies | Bloch analysis ignores U/V; Hubbard–Holstein is not in the Builder |
| Model DMET | Self-consistent single-band Hubbard DMET with libDMET or [libDMET2](guides/libdmet2.md): translated cells or finite graphs, FCI/CCSD/Block2 impurities | No native restarts, excited states or phonons |
| Periodic | 3D POSCAR/CIF HF/DFT at Γ or on a k mesh, band paths; libDMET2 RHF-based DMET; fcDMFT G0W0, HF+DMFT and GW+DMFT single tasks | Correlated periodic routes need subspace approval and are not available in Study scans; no correlated total energy is reported for GW/DMFT |
| Molecular datasets | B3LYP/def2-SVP NVE trajectories, QH9-format Fock/overlap matrices, sampling, splits and rejection records | Only the relaxed-SCF QH9 profile; no complete 100 × 10 campaign archived |

## Studies

| Feature | Status |
| --- | --- |
| Static scans | Molecular and model; one- and two-axis grid refinement |
| Adaptive molecular scans | Initial scan, correlation diagnostics, risk-based method routing, active-space review, refinement, recovery |
| Retries | Selected-case retries under the same Study; ordered automatic convergence retries for grid scans |
| Execution | Local supervised processes, direct Slurm, SSH to Slurm (arrays for independent cases), source-matched remote releases, reconciliation of unknown submissions |
| Results | Full reports across retries, plots with data files, path diagnostics, state tracking, LLM interpretation (optional) |
| Interfaces | Web UI, Study workbench, CLI, Python API, MCP server, Codex plugin |

Workflow modules and quality gates (input, resource, approval, execution
quality, artifact integrity, continuation, path consistency) are compiled and
recorded with each run. Gate and routing thresholds live in the
registry.

## Benchmarks

`pyscf-agent-benchmark` runs the maintained definitions:

| ID | Check |
| --- | --- |
| `n2-dissociation-sto3g` | Archived 37-point adaptive N2 curve against Weaving et al. (2025) |
| `hubbard-dimer-ed` | Analytic two-site Hubbard energies and double occupancy (1e-10) |
| `periodic-he-gamma-rhf` | Frozen PySCF 2.13 He Γ-point baseline (1e-8 Ha) |
| `block2-h4-casci`, `block2-h2-casscf` | Block2 against PySCF FCI and FCI-CASSCF (1e-8 Ha) |
| `block2-hubbard-ring` | Four-site ring energies, RDMs, entanglement and MPS continuation against exact diagonalization |
| `block2-adaptive-workflows` | Joint orbital/MPS continuation, active-space expansion request, bond-dimension escalation |
| `block2-hydrogen-chain-scaling`, `block2-hubbard-ring-scaling` | Opt-in scaling runs (H6–H20 chains, 8–16-site rings) |
| `fcdmft-si-g0w0` | fcDMFT Si G0W0 example; runs only on explicit opt-in |

The routing benchmarks and reproductions used in the CAFES paper are in
[reproduction/](../reproduction/README.md).

## Open work

- **Scientific validation:** converged GW/DMFT references; DMET convergence and
  finite-graph benchmarks; real Block2 impurities in libDMET2; calibration of
  diagnostic and gate thresholds on larger benchmark sets.
- **Cost and resources:** calibrated FCI/CAS/DMRG cost and memory estimates and
  wall-time defaults for local and Slurm hardware.
- **Active spaces and paths:** cross-geometry orbital mapping, better
  active-space candidates, wavefunction-overlap state tracking.
- **Periodic Studies:** periodic scans in the Planner once k-mesh, band and
  resource handling have Study-level tests.
- **Datasets:** a complete archived MD campaign with energy-drift checks.
- **Architecture:** typed Study stage adapters and validation of runtime port
  values ([maintenance plan](guides/architecture-maintenance.md#planned-refactors)).
