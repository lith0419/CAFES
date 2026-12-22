# CAFES for Codex

This local plugin bundles one workflow skill, the CAFES MCP tools, browser
launchers, and read-only Study and Task cards. Calculations, scientific review,
Studies, retries and analysis stay in the CAFES application services; the chat
and the Web workbench use the same agent.

- `list_tasks()` finds standalone calculations and their saved JobHandles.
  Use `get_task_status` with a returned handle for live state.
- `list_studies()` finds existing Studies in the configured work directory.
  Use `get_study_status` to check progress after reconnecting.
- `cancel_study` stops a local Study and its workers. Pass the current
  `agent.started_at` as `expected_started_at` to protect a later restart.
- `open_workbench(study_id)` opens the full [Study workbench](../../docs/guides/study-workbench.md)
  in Codex's browser.
- `show_study(study_id)` returns a read-only
  [MCP Apps card](../../docs/guides/mcp-study-card.md) for hosts that render it
  (inline rendering in Codex still depends on the host).
- `show_task(handle)` and `open_task_monitor(handle)` show an independent
  calculation in the [Task monitor](../../docs/guides/task-monitor.md).

## Configure the runtime

Use Python 3.10 or newer with CAFES and its MCP extra installed, then write the
launch configuration:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[mcp]'
.venv/bin/python plugins/pyscf-agent/scripts/configure.py \
  --executor local --work-dir "$HOME/pyscf-agent-runs"
```

For a remote cluster, use an existing client profile:

```sh
.venv/bin/python plugins/pyscf-agent/scripts/configure.py \
  --executor remote --remote mycluster \
  --remote-config /absolute/path/to/remote.ini \
  --work-dir "$HOME/pyscf-agent-runs" --force
```

Direct Slurm uses `--executor slurm`, `--slurm-config` and `--slurm-profile`.
The interpreter that runs the script becomes the runtime interpreter. The
script validates the executor configuration and writes a launch command to
`~/.config/pyscf-agent/codex-mcp.sh` (or under `$XDG_CONFIG_HOME`); it submits
nothing, contacts no host and installs no numerical dependencies. Replacing an
existing configuration requires `--force`.

The launch command contains machine-specific paths and stays on your machine;
the plugin cache holds only portable files. `PYSCF_AGENT_CODEX_CONFIG` selects
another configuration file. Changes take effect on the next MCP connection; to
recover an existing Study, use its original target and work directory. No
additional LLM API key is needed, and scientific providers such as PySCF and
Block2 are managed in the calculation environment.

## Install in Codex

```text
pyscf-agent/
  .codex-plugin/plugin.json
  .mcp.json
  scripts/configure.py
  scripts/start-mcp.sh
  skills/pyscf-agent/SKILL.md
```

Add this folder to a local personal marketplace with Codex's plugin creator and
install `pyscf-agent@<marketplace-name>`. Codex installs a cached copy, so
reinstall after editing the source, and start a new Codex task to load the
skill and tools.

Try: “Use CAFES to prepare a two-case H2 basis-comparison Study.” The agent
returns a Study ID for status, collection, analysis, review and retries. A
missing configuration gives a startup error instead of writing into the plugin
cache.

Ask “Open this Study in the PySCF workbench” to start or reuse the Web server
on a free loopback port; see the [workbench guide](../../docs/guides/study-workbench.md)
for its behavior and limits. The [MCP guide](../../docs/guides/mcp.md) lists all
tools and resources. External references:
[plugin packaging](https://developers.openai.com/plugins/build/plugins) and
[Codex MCP](https://learn.chatgpt.com/docs/extend/mcp).

## Verification

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYSCF_AGENT_TEST_MCP_NUMERICAL=1 \
python -B -m unittest tests.pyscf_agent.test_codex_plugin -v
```

The test installs a copy of the plugin, starts its launcher, runs a two-case H2
Study, reconnects, reviews and reruns one case, and checks that the Task
identities stay fixed over three Runs. Discovery and installation in Codex
itself are verified separately.
