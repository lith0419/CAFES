# Builder Agent Interface

## Scope

This document defines how the Model Hamiltonian builder communicates with the
single-calculation agent and planner agent.

## Current Design

The builder can be opened from either the single-calculation page or the planner
page. It receives a target identifier and work directory. When the user saves
the input, the builder writes a local file and posts a message back to the target
page.

## Rules

- The builder must not rely on browser downloads for the primary workflow.
- The builder should save input files into the active work directory.
- The builder should include the target page in the postMessage payload.
- The target page should ignore messages intended for another target.
- Returning to the target page should not refresh and lose state.
- The builder should expose navigation back to both Agent and Planner pages.

## Expected Message

The builder should send a message with:

```json
{
  "type": "pyscf-agent:model-hamiltonian-input-saved",
  "target": "agent or study",
  "path": "/path/to/pyscf_model_hamiltonian_input.py",
  "work_dir": "/path/to/run/dir",
  "run_id": "..."
}
```

## Rationale

The builder is a separate editing surface. Explicit messages avoid hidden global
browser state and make the interface testable.

## Failure Cases

- Back button refreshes the agent page and loses state.
- Builder saves to a path the agent cannot identify.
- Planner receives a builder message intended for the single-calculation agent.

## Static lattice-size scans in Planner

The **Lattice Size Scan** controls accept `Lx` and `Ly` lists in primitive-cell
units. Use one value to fix an axis and multiple values to scan the other, for
example `Lx: 2` and `Ly: 2, 4, 6, 8`. Apply updates the draft; Build validates it;
Run remains a separate action. Automatic parameter refinement must be off.
Both lists produce a Cartesian product, not a paired diagonal scan.

The same reserved variables work in ordinary `sweep` or in grid/explicit
`case_design` variables. No `set_global_parameter` operation is needed for
sizes. Coefficient operations run after rebuilding the lattice, so existing
representative U/V cases and solver settings are preserved.

Supported inputs are translation-equivalent 2D periodic finite Builder lattices
with complete primitive-cell metadata and explicit Cartesian offsets for
periodic bonds. Each size is an integer from 2 through 64. Resizing rebuilds
sites, bonds, supercell vectors and graph metadata and preserves spin-resolved
electron density; fractional electron counts or aliased bonds are rejected.
Cell-dependent defects, geometry-coupled coefficients and phonons are not
supported. Fixed DMET cell-block impurity shapes must divide the lattice size
exactly; partial fragments are rejected. For honeycomb, `impurity_shape: [1, 2]`
means four sites per impurity, and `Ly` must be even.
