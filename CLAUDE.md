# OneStep: working notes for Claude

Local-first personal memory hub. The goal is that a user switches AI agents in one step: memory,
persona and connectors are available in the new agent immediately, because they live in a hub the
user owns and every agent connects to it over MCP. Positioning: "switch agents in one step"
(migration + persona + connectors). Not "portable memory", which is already crowded.

The full design brief is `Project_Brief.md` one level above this repo (v2). Keep it in sync if the
decisions below change.

## Non-negotiable rules

- No source file over 1000 lines; no blob over 1 MB. Split modules before they get close.
- Never add `Co-authored-by` trailers to git commits. Ever.
- Do not add safeguards (extra validation, protective layers, guard code) without asking the user
  first. Propose the approach and wait for a yes. Fixing a real bug, such as the SQLite thread
  issue, is not a safeguard.
- Do not download datasets (LongMemEval, LoCoMo, exports) without asking. Downloads need the user's
  explicit permission, including the file name, source and size.
- Do not commit or push unless the user asks. Do not run `claude mcp add` or edit client configs
  without asking; they are persistent configuration.
- Use official exports, never scraping, for personal history. Never copy OAuth tokens between
  vendors.

## Architecture (target)

```
Extractors (plugin per agent) -> ingestion (batched, incremental, dedupe)
  -> memory engine: our own, single SQLite file (WAL)
       episodic: raw, immutable messages; FTS5 + sqlite-vec
       semantic: entities and facts, bi-temporal (valid_from/valid_to, recorded_at)
       supersession: new facts invalidate old ones, never delete
       retrieval: BM25 + vectors + graph hops -> RRF -> optional rerank
  -> MCP hub (FastMCP): search_memory, add_memory, update_memory, get_persona,
     get_context_pack, + connector servers mounted via FastMCP proxy
  -> connector gateway: OAuth once, tokens in OS keychain via `keyring`
```

- All engine access goes through the `MemoryStore` interface (`src/onestep/memory/store.py`).
  Graphiti and mem0 are optional adapters behind it, never the core dependency.
- Portable Memory (MacPaw, MIT) is the import/export format only (`.mem` bundles), added in
  Phase 7. It is not the working store.
- Episodes are immutable, keyed by content-derived ids, so re-imports are idempotent.
- Keep raw history always searchable. The graph augments raw retrieval; it never replaces it.
- Retrieval answers under a token budget: a compact context pack, not raw dumps.
- Local models by default (Ollama for LLM and embeddings). API models are optional.
- Record the embedding model and dimension in the DB so models can be swapped with a re-index.

## Build order and status

1. **Foundations** (current): repo, `MemoryStore`, SQLite episodes + FTS5, eval harness with
   baseline, FastMCP server with `add_memory` and `search_memory`. Status: done in code, tests pass.
2. Extractors for ChatGPT and Claude exports, ingestion pipeline, fact extraction, supersession,
   `update_memory`. Import the user's real history and evaluate.
3. Graph retrieval, sqlite-vec vectors, RRF fusion, `get_context_pack`; tune against the eval set.
4. Persona distiller, `get_persona`, blind A/B between two agents.
5. Connector gateway: Google Calendar and Notion via FastMCP proxy, keyring tokens.
6. Fallbacks: browser extension (JavaScript, the one non-Python part) and import-text export.
   Optional adapters (Graphiti, mem0).
7. Hardening: `.mem` export/import, one-command install, contributor guide for extractors.

## Evaluation (measure before optimising)

- The eval harness comes first. Every optimisation needs a before/after number.
- Metrics: recall@k, hit@k, MRR@k, answer accuracy, supersession correctness (returns the CURRENT
  fact), ingestion cost (tokens and seconds per 1k messages), search latency, DB size.
- Public benchmarks: LongMemEval and LoCoMo, plus a private set from the user's own history.
  Not yet loaded; needs the user's permission to download.
- Benchmarks (retrieval only, no LLM): LongMemEval s-cleaned (500 questions, session-level gold)
  and LoCoMo locomo10 (1,982 scored queries, turn-level gold). Data lives in `eval/data/`, which
  is git-ignored. Each haystack gets its own store.
- Baseline (FTS5 keyword, k=5):
  - LongMemEval: recall@5 0.878, hit@5 0.952, MRR@5 0.893.
  - LoCoMo: recall@5 0.446, hit@5 0.482, MRR@5 0.346. Gold sets are multi-turn, so hit@5 is easier
    to compare.
- Offline smoke set: `eval/datasets/synthetic_v0.json` (24 episodes). Only for quick checks, never
  as a baseline.
- Results: summary metrics go to `eval/results/` (committable). Per-query details go to
  `eval/results/details/` (git-ignored). Runs over the user's own history must use `--private`,
  which writes to `eval/results/private/` (git-ignored).
- Answer accuracy (LLM-judged) is not built yet. When it is, it must use a local Ollama model,
  never an API model. Ollama is not installed yet.

## Commands

```bash
uv sync                          # install
uv run pytest                    # tests
uv run ruff check src tests      # lint
uv run ruff format src tests     # format
uv run onestep add "text"        # store a memory
uv run onestep search "query"    # keyword search
uv run onestep eval synthetic            # smoke set
uv run onestep eval longmemeval          # needs eval/data/longmemeval (git-ignored)
uv run onestep eval locomo               # needs eval/data/locomo (git-ignored)
uv run onestep serve             # MCP server over stdio
```

Data lives in `~/.onestep/memory.db`. Set `ONESTEP_HOME` to use another directory, for example in
tests or evals. Never write real user data into the repo.

## Stack

| Part | Choice |
|---|---|
| Language | Python 3.12+, managed with uv |
| MCP | FastMCP (`fastmcp>=4.2.10,<5`; confirm the proxy API before Phase 5) |
| Engine | SQLite (WAL, thread-local connections) + FTS5; sqlite-vec from Phase 3 |
| Secrets | OS keychain via `keyring` (Phase 5) |
| Models | Ollama by default |
| Format | MacPaw Portable Memory, import/export only |
| License | Apache-2.0 |

## Code conventions

- The MCP tool functions are thin: they call the `MemoryStore` and shape the output.
- Use `datetime.now(UTC)`, not naive datetimes. Store timestamps as ISO 8601 strings.
- Build FTS queries with `fts_query()` (terms quoted), never with raw user text.
- SQLite runs in WAL mode with one connection per thread. Reads take no lock. Writes go through
  the store's single write lock. Do not share one connection across threads.
- Logs and diagnostics go to stderr. stdout is reserved for the MCP stdio transport.

## Open decisions (ask before building)

- Who runs connector OAuth: the hub's own PKCE loopback flow, passing tokens to connector servers
  as local subprocesses (current proposal), or each connector's own auth.
- Encryption at rest for the SQLite file: SQLCipher, or rely on FileVault. Not decided.
- Write-tool confirmation for `update_memory` and connector writes. Not built.
- Agent-to-hub auth for any future HTTP transport (stdio needs none).
- Local hardware (GPU/RAM) for Ollama, which sets the default model.
- Which "other" agent (beyond ChatGPT and Claude) the user meant, and whether it has an export.
- Whether the browser extension counts as a second language in the repo (it must be JavaScript).
