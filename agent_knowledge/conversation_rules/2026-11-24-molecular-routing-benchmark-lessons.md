# 2026-11-24 Molecular Routing Lessons From The N2 And H2O cc-pVDZ Benchmarks

Status: promoted to sources on 2026-11-24 (H2O lessons merged the same day)
Merge targets:

- `agent_knowledge/sources/pyscf-reference-correlation-diagnostic-interpretation.md`
- `agent_knowledge/sources/strong-correlation-roadmap-rules.md`
- `agent_knowledge/curated_structure.json` (`pageGuidance` for Strong Correlation Roadmap Rules)
- `agent_knowledge/sources/planner-agent-scan-path-continuity.md`
- `agent_knowledge/sources/pyscf-roadmap-multireference-active-space.md`

## Rules

- In bond-dissociation scans the strong route is set by occupation evidence,
  not by the weighted total. Broken-symmetry UHF with UNO occupation score
  >= 0.50 and correlated natural-occupation score >= 0.80 each route a point to
  CAS directly. The combined score Q only separates weak from moderate points.
- A combined Q below 0.67 is not evidence against multireference character.
  Components that stay near zero along a dissociation (UHF HOMO-LUMO gap after
  symmetry breaking, SCF stability after instability following) dilute both
  weighted averages.
- The broken-symmetry UNO rule applies whenever either the physics level or the
  overall level is below strong. A physics score that is already strong must not
  skip it while the combined score still routes the point to a single-reference
  method.
- Solver nonconvergence normally routes through a CCSD check before CAS. When the
  failed post-HF calculation is itself coupled cluster, that check has already
  failed and the point is not demoted back to CCSD.
- Routed CAS points carry SC-NEVPT2 by default (`molecular_method_policy.
  strong_post_cas = 'sc_nevpt2'`; `'none'` keeps bare CASSCF; block2 DMRG routes
  run without it because DMRG-SC-NEVPT2 is not implemented).
- The adaptive molecular probe follows internal UHF instabilities before scoring.
  Its stability search includes spin-antisymmetric trial vectors, because a
  spin-symmetric Davidson guess can miss the triplet instability of a
  spin-restricted UHF solution. A probe UHF that fails with DIIS continues with
  second-order SCF from its current density at the same threshold.
- Routed CASSCF points of a one-dimensional scan start from the converged
  orbitals of the preceding point with the same active space; the first point of
  each segment keeps its reviewed orbitals. One (ncas, nelecas) can have several
  CASSCF minima that differ in which nearly inactive orbital is active.
- Scan-path diagnostics flag a same-method point whose leave-one-out residual
  against the cubic through two neighbours on each side is at least 1 kcal/mol,
  opposite in sign to both neighbouring residuals and the largest of the three.
  Smooth curves give locally same-signed residuals even at large curvature, so an
  absolute residual alone is not a jump criterion. The remedy is orbital
  continuation, not a method change.

## Rationale

All-electron N2/cc-pVDZ scan, 0.6-3.0 R_e in 0.1 steps (0.6-0.7 added later;
both compressed points routed to CCSD(T), errors 0.36 and 0.54 mEh), against DMRG at
M = 2000 (variational energies; within 0.11 mEh of a discarded-weight
extrapolation, which is not used as the reference because its error estimate
depends on the fit range). Observed on this one system:

- Q never exceeded 0.59, even at 3.0 R_e. CAS routing at 1.4-1.6 R_e came from
  the broken-symmetry UNO rule and from 1.7 R_e onward from correlated natural
  occupations. Removing either UHF indicator moved 1.4-1.6 R_e back to CCSD.
- Routing was stable under 200 joint +-20 % weight perturbations (only the
  1.2 R_e weak/moderate boundary changed, in 35 samples).
- Bare CASSCF(6,6) lay 160 mEh above CCSD at the CC -> CAS switch; the routed
  curve had NPE 200 mEh. With SC-NEVPT2 on CAS points NPE fell to 33 mEh
  (uniform CCSD(T): 623 mEh; uniform CASSCF(6,6)+SC-NEVPT2: 2.4 mEh).
- The two rule defects above were found by replaying the routing with one
  indicator removed; regression tests are in
  `tests/pyscf_agent/test_pyscf_backend_strong_correlation.py::RoutingRuleRegressionTests`.

Held-out H2O/cc-pVDZ symmetric stretch (0.8-3.0 R_e, both O-H bonds, against
DMRG at M = 2000), run without changing any threshold or weight:

- Routing: CCSD(T) at 0.8-1.6 R_e, CASSCF(6e,5o)+SC-NEVPT2 at 1.7-3.0 R_e (UNO
  rule from 1.7, correlated occupations from 2.3); no CCSD region. Q reached at
  most 0.66.
- The first probe run missed the triplet instability at 1.5 R_e and did not
  converge at 2.2 R_e; both probe fixes above came from this.
- CAS(6e,5o) has two C2v minima (1b1 lone pair or O 2s active) 0.1-0.8 mEh apart
  in CASSCF and about 4 mEh apart after SC-NEVPT2. Independent per-point guesses
  put 5 of 14 points on the higher one (NPE 19.6 mEh, one point unconverged).
  With neighbour continuation all 23 points converged on one solution: errors
  0.4-1.7 mEh (CCSD(T)) and 15.0-16.0 mEh (CAS+PT), NPE 15.6 mEh, against 153
  (uniform CCSD(T)) and 92.7 (uniform CCSD); uniform CAS(4e,4o)+SC-NEVPT2 has
  NPE 2.9 mEh. Most of the NPE is the CC -> CAS step, as in N2.
- Sensitivity: no weight perturbation changed any assignment; threshold shifts of
  +-0.1 moved only the 1.6/1.7 R_e boundary; removing either UHF indicator moved
  1.7-2.2 R_e to CCSD. The UNO rule sets the CC/CAS boundary in both systems.
- The jump criterion gave no flag on the N2 and H2O DMRG curves or on any
  uniform CAS baseline at 0.1, 0.2 and 0.3 grid spacings; it flags the old H2O
  CAS+PT curve and the non-physical oscillation of uniform CC in the stretched
  region. Regression tests: `tests/pyscf_agent/test_casscf_orbital_continuation.py`,
  `tests/computational_study_agent/test_cas_continuation.py`.

Two systems still do not establish a general calibration; treat the numbers as
observations on these scans.

## Follow-up

- Evidence: `reports/revision-20261123/` (design notes, data, scripts, figures).
