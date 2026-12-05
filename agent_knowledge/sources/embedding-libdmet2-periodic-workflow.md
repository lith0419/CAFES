# LibDMET2 Periodic DMET Workflow

Prepare and review restricted periodic HF IAO+PAO subspaces before native libdmet2 RDMET.

## Preparation And Approval

Periodic solver.name=dmet with embedding.enabled=true, embedding.provider=libdmet2 and localization_method=iao_pao supports three-dimensional single_point jobs with an unsmeared restricted spin-zero HF reference. Prepare and review the complete IAO+PAO subspace before native RDMET. Require GDF, exxdiv=none, an unshifted gamma-centered k mesh, and FCI or CCSD. Report Hartree per unit cell.

Fragments must be disjoint and cover the complete IAO+PAO unit-cell space; each contains a valence IAO and uses global localized-orbital indices. Missing fragments or [] selects one complete-cell fragment. Accept only fragment_id, label and orbital_indices; reject malformed indices, overlap, partial coverage, weights, atom/site selectors and per-fragment solver overrides.

Bind normalized fragment membership, IDs and list order to the approved audit, source identity and artifact checksums. Changes require fresh preparation and review. Approval is never inferred from a provider selection or local JSON edits.

## Numerical Evidence

Single-fragment execution uses full-lattice correlation-potential fitting; multiple fragments use native embedding fitting and shared solver options. Gamma multiple-fragment calculations retain environment baths; only Gamma single-full-cell execution has zero environment bath orbitals.

fragment_results records membership, valence/PAO indices, embedding/bath dimensions, basis-rank evidence, impurity populations, solver details and DMET energy contributions. Check impurity population conservation and constant-plus-fragment energy reconstruction. Full embedding electron counts include bath orbitals and must not be summed as fragment populations.

Native multi-fragment density_fit_error is the last fragment diagnostic, not a global residual or convergence gate. Reject rank-deficient or nonorthonormal baths before impurity SCF, retain failure evidence and publish no DMET final energy. Never silently remove bath orbitals.

## Installation And Unsupported Requests

From a CAFES source checkout, build the optional user runtime with python tools/package_libdmet2_namespace.py --source-root PATH --output DIR against a separately obtained pinned upstream checkout. Install the returned cafes-libdmet2 wheel separately with pip install --no-deps on each execution host. CAFES release/offline payloads exclude upstream libDMET/libDMET2 sources and runtime wheels. The repository builder is not an installed pyscf_agent module.

The wheel records License-Expression: GPL-3.0-only and preserves upstream source provenance, license text and per-file copyright/license notices; namespace rewriting does not change upstream licensing. The true libdmet2 namespace coexists with legacy libdmet without aliases or source modification. Never fall back to libdmet.

Serialize numerical execution in one interpreter and isolate scratch directories; use separate workers for concurrency. Namespace migration changes installed source identity, so earlier subspace audits and approvals require fresh preparation and review.

Reject frozen cores, active-space truncation, orbital processing, custom interactions, UHF/DFT references, DMRG impurities, molecular DMET and automatic restart. Native checkpoint artifacts are diagnostic only. Model density-continuation settings and model solver options do not apply to this periodic route; periodic beta does not authorize reference-HF smearing.

## Web Review Boundary

The Calculation Assistant exposes periodic DMET controls and ordered fragments. Subspace approval retains the reviewed artifact identities and checksums. Editing the HF reference, localization or fragment partition invalidates approval and requires fresh preparation/review. Form selection never approves a subspace. Periodic Planner scans remain unsupported.

## Related Pages

- [[Model Hamiltonian Solver Support]]
- [[Installation And Remote Verification]]
