# OneStep

A local-first personal memory hub. Switch AI agents in one step: your memory, persona and
connected apps live in a hub you own, and every agent connects to it over MCP.

Status: **Phase 1 (foundations)**. Keyword search and an MCP server exist. Ingestion, vector
retrieval, persona and connectors come in later phases; see `CLAUDE.md`.

## Quick start

**Requires Python 3.12 or newer** (pinned in `.python-version`). The macOS system Python
(3.9) is too old. [uv](https://docs.astral.sh/uv/) installs 3.12 for you:

```bash
uv python install 3.12
```

```bash
uv sync
uv run onestep add "I prefer answers as short bullet lists."
uv run onestep search "how should you format answers"
uv run onestep eval synthetic  # smoke set; longmemeval/locomo need data in eval/data/
uv run onestep serve           # MCP server over stdio
```

Data lives in `~/.onestep/memory.db` (SQLite). Override with `ONESTEP_HOME=/some/dir`.

## Connect an MCP client

Point the client at the stdio command, for example in Claude Code:

```bash
claude mcp add onestep -- uv --directory /path/to/OneStep run onestep serve
```

## Development

```bash
uv run pytest
uv run ruff check src tests
```

## License

Apache-2.0. See `LICENSE`.
