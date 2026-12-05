# LibDMET2 Model DMET Workflow

Select the independent libdmet2 model provider without changing the registered Hubbard physics, solver options or Study provenance.

## Provider Selection

Model libdmet2 requests share the full registered libdmet Hubbard request contract: restricted/unrestricted references, FCI/CCSD/optional block2, and translational or finite_graph execution. Select task_type=model_hamiltonian, solver.name=dmet and embedding.provider=libdmet2; omission retains legacy libdmet. Reject unknown providers instead of falling back.

Set base_task.embedding.provider in Studies and retain it through case expansion, retries, refinement and generated scripts. Selecting the provider does not enable molecular or periodic embedding approval rules for model tasks.

## Hamiltonian And Fragment Boundaries

Explicit execution_mode=translational supports translation-equivalent Builder U+V graphs with interacting_bath=false, after primitive-cell, supported_intersite_interaction and graph-equivalence validation. Preserve explicit mode and bath choices; reject invalid requests. Omitted mode retains finite_graph for nonzero V.

Use finite_graph for arbitrary supported, open or inhomogeneous Builder graphs and complete, nonoverlapping, possibly unequal fragment partitions. Interacting-bath V and translation-breaking graphs require finite_graph. Preserve site IDs, ordering, on-site U, intersite V, site energies and hopping.

Uniform periodic chain/ring/square and audited Builder translated cells use one representative fragment. Support primitive-cell, shape, site-count, explicit and compatible honeycomb-hexagon selectors; validate complete tiling and selector exclusivity.

## References And Impurity Solvers

Support restricted and unrestricted references and variable filling. Fixed nonzero spin is supported only for validated translated representative fragments; finite_graph requires nalpha=nbeta. Model references default to unrestricted. PM/AF/FM/CDW select the initial density; the initial auxiliary potential remains zero.

Keep the top-level solver dmet; impurity_solver selects FCI, CCSD or optional block2. FCI smearing is opt-in through a positive finite impurity_solver_options.beta. Omitted FCI beta retains the zero-temperature lattice/preliminary solver policy and fitting beta 1000. CCSD defaults beta=1000 shared across lattice, fitting and preliminary impurity SCF; correlated FCI/CCSD retain integer particle sectors. Preserve explicit impurity_solver_options.smearing=false: beta alone does not override that choice.

Use registered mixing, DIIS, iteration and bath defaults. The optional max spin-bath policy requires a noninteracting bath. Keep custom block2 schedules and options; block2 requires its separate optional runtime. The native libdmet2 solver factory executes FCI/CCSD or the agent-managed block2 bridge without a native legacy libdmet fallback.

## Convergence And Evidence

Before a periodic model DMET scan, consider a separate `kuhf` Study with the
predefined `lattice_size_convergence` policy on representative U,V points and
AFM and CDW seeds. The report checks finite k-mesh convergence at fixed Fermi
smearing. See [[Model Hamiltonian Solver Support]].

Require both energy change and consecutive mean-field 1RDM change for outer convergence. The stopping energy is the finite-graph total, translated U+V lattice total, or translated U-only representative-cell energy. Density-fit residual and auxiliary-potential change remain diagnostics, not extra convergence gates.

Evaluate physical U+V energy without the auxiliary correlation potential. Check particle conservation, bath orthogonality, native RDM conventions, energy reconstruction and the selected impurity solver convergence evidence. CCSD requires converged preliminary SCF and amplitudes/lambda; do not infer all intermediate HF calls converged from an FCI result.

Persist per-fragment membership, embedding dimensions, iteration history, numerical arrays, native logs and diagnostic checkpoint evidence. Preserve requested fragment/site order in local observables and array metadata. Failure or nonconvergence remains ineligible even if a finite candidate energy exists.

## Continuation And Runtime

reference_density_source transfers only a compatible converged mean-field density, with donor Run and checksum provenance; target auxiliary u starts at zero. Preserve the shared compatibility and optional beta-change rules. Keep providers separate in automatic branch comparisons and retain source provenance for explicit density transfer.

Install the optional user-built cafes-libdmet2 wheel separately on each execution host; CAFES release/offline payloads exclude the upstream runtime. Build it from a CAFES source checkout with python tools/package_libdmet2_namespace.py. import libdmet and import libdmet2 may coexist; serialize numerical execution and isolate scratch directories, using separate workers for concurrency. Source identity is recorded. Native checkpoint files are diagnostic only.

Reject full checkpoint restart, excited-state DMET and nonzero-spin finite_graph. Periodic ab initio DMET has a separate reviewed IAO+PAO contract; its solver options and approval artifacts do not apply to model tasks. See [[LibDMET2 Periodic DMET Workflow]].

## Web And Study Inputs

The Calculation Assistant and Study Planner expose provider selection with Registry defaults and preserve loaded settings during edits. Switching away from DMET removes its provider binding.

The model form accepts an inline ModelSpec or an input-file path; an explicit file takes precedence. Blank fragment controls mean automatic selection, not an explicit empty partition. Keep nonempty implicit selectors when no fragment_definition was supplied, and reject malformed or conflicting selectors instead of silently replacing the Hamiltonian.

## Related Pages

- [[Model Hamiltonian Solver Support]]
- [[Installation And Remote Verification]]
