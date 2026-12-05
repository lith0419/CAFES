# CAFES Documentation

This directory holds the documentation for people who use or maintain CAFES.
Commands use `your_username`, `your_node`, and `cluster.example.edu` as
placeholders; replace them with your own settings.

## Getting started

- [Installation](guides/installation.md)
- [Report examples](../examples/README.md): saved lutein and honeycomb Studies
- [Reproducible studies](../reproduction/README.md): version-pinned inputs and checks

## User guides

Running calculations:

- [Remote and Slurm execution](guides/remote-execution.md)
- [Optional LLM configuration](guides/llm-configuration.md)
- [Python API](guides/python-api.md)
- [libDMET2: Hubbard models and periodic DMET](guides/libdmet2.md)

Interfaces:

- [MCP interface](guides/mcp.md) and [MCP Apps Study card](guides/mcp-study-card.md)
- [Codex plugin](../plugins/pyscf-agent/README.md)
- [Saved Study workbench](guides/study-workbench.md)
- [Selected-case retries](guides/selected-case-retries.md)
- [Task monitor](guides/task-monitor.md)
- [Wiki browsing and review](guides/wiki-review.md)

Verification:

- [Verification and distribution](guides/verification-and-distribution.md)

## Architecture and status

- [Architecture and ownership](architecture.md)
- [Architecture maintenance](guides/architecture-maintenance.md)
- [Platform status](platform-status.md): supported
  methods, scientific boundaries, and limitations
- [PySCF example baselines](pyscf_example_baselines.md)

## Directory boundaries

- `docs/`: documentation for people.
- Benchmark and verification commands write evidence to user-selected output
  directories.
- `agent_knowledge/`: knowledge sources and the compiled wiki used by the
  LLM-assisted runtime.
- Component `README.md` files stay beside the component they describe.

Figures for papers or presentations are kept with their source documents, not
copied here.
