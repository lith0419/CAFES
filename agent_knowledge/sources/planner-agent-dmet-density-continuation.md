# DMET Density Continuation And Branch Analysis

## Fixed Honeycomb DMET Retry Order (Updated 2026-10-23)

Fixed honeycomb DMET retry order: cycles 200 -> 400; same-branch neighbor density
at mixing 0.2; lower mixing 0.2 -> 0.1 -> 0.05; outer DIIS off; only last switch
AFM/CDW initial guess and record branch provenance. Beta stays at 1000 throughout;
the user removed beta annealing from the retry strategy on 2026-10-23.

For the honeycomb 16x16 translational U/V scan with 1x2 impurity and separate
AFM/CDW starts, use this fixed retry ladder. The initial calculation has 200
outer cycles, mixing 0.2, beta 1000 and outer DIIS enabled. Subsequent retries
default to at most 400 outer cycles; an explicitly approved cycle extension may
raise that cap.

1. Increase cycles from 200 to 400, keeping the original initial guess and mixing 0.2.
2. Restart from a qualified same-branch neighbor density, keeping mixing 0.2.
3. Lower mixing at beta 1000: 0.2 -> 0.1 -> 0.05, as separate attempts.
4. Disable outer-loop DIIS at beta 1000 and mixing 0.05. Keep impurity SCF DIIS unchanged.
5. Only last, switch the AFM/CDW analytic initial guess and record its source and the final physical branch. Remove the density-source override so the opposite analytic seed actually takes effect. Such results do not count as convergence of the original-seed scan.

Stop the ladder when a Run converges and passes required quality checks.
Subsequent ladder stages are separate retries with a qualified, explicitly
pinned initialization. Hold that initialization fixed across mixing/DIIS
comparisons and record actual settings. Keep all candidate Runs and their
Case/Run IDs; a failed retry must not erase earlier qualified results.

Classify the neighbor by its final correlated order parameters, not its seed
label. Pin the selected qualified donor's Run, artifact path and SHA-256.
If no compatible same-branch donor is available, record the unavailable stage;
do not silently substitute an opposite-branch or unconverged donor. As approved
on 2026-10-23, this scan requires absolute energy change per four-site impurity
cell < 1e-6 and maximum consecutive mean-field 1RDM change < 1e-4, plus all
required native quality checks. Density-fit residual remains diagnostic only.

Here mixing means `correlation_potential_mixing`: after optional outer DIIS,
`u_next = u_current + mixing * (u_candidate - u_current)`. It damps the outer
correlation-potential update, not U/V or an explicit density interpolation.
Density-only warm starts rebuild the target baseline and start auxiliary u at
zero; increasing the cycle cap does not itself resume an outer-loop checkpoint.

This is the agreed campaign policy, not a claim that the generic continuation
API or every deployed controller automatically implements all five stages.
New grids can configure this sequence through native
`grid_refinement.convergence_retries`; the sequence is opt-in and already
deployed campaigns retain their saved policy. The four CDW annealing tests
submitted on CS on 2026-10-22 were cancelled at the user's request; do not
resume that chain. Explicit finite-beta transfer remains available but is not
part of this campaign's retry strategy. Documentation updates do not change
running jobs or launch additional work.

## Compare Saved States

- `analyze_dmet_branches(study_id, policy=None)` analyzes saved candidates without
  submitting calculations. Use final correlated sublattice charge and magnetic
  order, never the analytic seed name, to classify each converged state.
- Default order thresholds are 0.001 on absolute sublattice half-differences.
  A 20% threshold band is ambiguous; both orders give `mixed`, neither gives
  `near_unordered`, and unavailable observations give `unknown`. Record the
  configured policy with the analysis.
- Energy comparison requires successful execution, explicit convergence,
  passed required quality checks, and finite energy per site. Missing legacy
  quality evidence is unqualified; the optional density-fit residual is not a
  veto. Compare all indexed `candidate_runs`, including historical successful
  Runs after a failed retry. Current task rows and candidate minima differ.
- Energy ties default to 1e-6 per site. Order-magnitude differences above
  `state_tolerance=0.01` mark possible hysteresis; a sign reversal alone does not.
  AFM/CDW crossings require both branches at adjacent sampled V values. Do not
  bridge missing points or label numerical failure as a physical spinodal.

## Prepare And Start A Bounded Sweep

- `prepare_dmet_continuation` saves a preview and cost estimate;
  `start_dmet_continuation` starts that saved action through the existing Study
  retry lifecycle. Preserve cost-review requirements and the saved Study revision.
- Default `mode=bidirectional` follows AFM toward increasing V and CDW toward
  decreasing V at fixed U. `mode=nearest` uses scaled U/V distance and also
  supports mixed and near-unordered branches. Automatic selection requires
  uniform U/V, inline model specs, and compatible DMET cases in the same
  finite-graph or translational execution mode.
- Select the nearest qualified compatible donor again before each step,
  including newly completed and historical Runs. Each selected physical point
  and branch receives at most one new Run per action; equivalent seed cases are
  deduplicated. Missing donors cause a recorded skip, not an analytic fallback.
- Defaults are mixing 0.2, 200 outer iterations, outer DIIS off, bath policy
  `max`, and initial auxiliary correction zero. Repeated starts of one action
  do not resubmit. After interruption, collect existing Runs before preparing
  another action. A new action can revisit points while retaining candidates.
- FCI/CCSD DMET work/memory estimates are currently unavailable; missing
  estimates are not resource upper bounds.

## Density Transfer Contract

- `solver.options.reference_density_source` names a saved `source_case_id`,
  optionally an exact `source_run_id`, or a fixed absolute artifact path and
  SHA-256. The resolved donor is pinned to its Run and `dmet_mean_field_state`.
- Transfer the full final spin-resolved mean-field 1RDM, including off-diagonal
  entries. The target rebuilds its baseline with its own Hamiltonian and starts
  auxiliary u at zero. Correlation potential, chemical potential, DIIS history,
  and impurity wavefunction are not resumed.
- Check hash, source convergence/required quality, site basis, graph, fragments,
  spin/reference, bath and impurity settings. By default only U/V may differ. Require real,
  finite Hermitian density of shape `(2,nsite,nsite)`, correct spin traces, and
  occupations in [0,1] within validation tolerance; never rescale the density.
- A pinned source may explicitly set `allow_beta_change: true` for finite-beta
  annealing. Both source and target must enable Fermi smearing with positive
  finite beta and the same FCI/CCSD solver; all other compatibility checks stay
  strict. Record source and target beta in initialization provenance. Transfer
  only density, not u, chemical potential, DIIS history or impurity wavefunction.
  The correlated solver still computes a ground state. Automatic donor-family
  selection remains beta-strict; this option does not make families equivalent.
- Translated sources also require the same backend/lattice/impurity-supercell
  layout and a translation-symmetric density. The full site density is mapped
  to relative-cell blocks; target J/K is computed before taking the R=0 block
  for the existing cell-local baseline. Auxiliary u starts at zero. This is a
  fresh loop with a density-derived starting field, not an exact checkpoint.
- Old Runs without the final-density artifact cannot substitute initial seeds
  or correlated embedding densities. SSH stages local artifacts with checksum
  verification; cross-server paths must already be accessible to the receiver.

## Related Pages

- [[Model Hamiltonian Solver Support]]
- [[Model Grid Convergence Barriers]]
- [[Correlation Diagnostic Interpretation]]
