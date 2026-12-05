# Architecture

This page gives the overview. The detailed description is maintained once, in
the [architecture source note](../agent_knowledge/sources/architecture-current-agent-architecture.md),
which also feeds the agent's wiki; update that note when the implementation
changes.

```text
Web / MCP / CLI adapters
        |
        +--> CalculationApplicationService --> task workflow --> solver/provider
        |
        +--> StudyApplicationService --> task executor --> task workflow
                    |
                    +--> saved plans, review decisions, result integration

ArtifactRepository --> persisted reports, checkpoints, numerical artifacts
Browser             --> a view of those records, not execution authority
```

## Packages and boundaries

Both packages ship in one distribution. `pyscf_agent` holds the task
infrastructure (contracts, registry, executors, providers) and the
cross-application entry points; `computational_study_agent` holds Studies.
Imports go one way: adapters → Study → task infrastructure, and adapters may
call task services directly. Contracts and storage must not import Study or
presentation code; the registry describes Study contracts declaratively without
importing the Study package. Architecture tests enforce these rules.

Main locations:

- Web: `pyscf_agent.web`
- Study grids: `computational_study_agent.grid`
- Hamiltonian datasets: `computational_study_agent.datasets.hamiltonian`

`StudyApplicationService` composes use-case functions for preparation, saved
Studies, execution, datasets, postprocessing, analysis, path recovery and MPS
continuation; they share one execution and report state. Both browser pages use
the shared `AgentUI` helpers for escaping, IDs, sessions and tables, while each
page keeps its own scientific and review state. Static asset URLs carry content
hashes.

## Further reading

- [Public contracts](../agent_knowledge/sources/architecture-public-data-contracts.md)
- [Study orchestration and report authority](../agent_knowledge/sources/architecture-study-orchestration-and-report-authority.md)
- [Python API](guides/python-api.md)
- [Verification and distribution](guides/verification-and-distribution.md)
- [Configuration paths](../config/README.md)
- [Architecture maintenance](guides/architecture-maintenance.md)
