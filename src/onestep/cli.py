"""`onestep` command line: add, search, serve (MCP over stdio), eval."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from onestep import __version__
from onestep.config import load_settings
from onestep.evaluation.dataset import Dataset, load_dataset
from onestep.evaluation.locomo import load_locomo
from onestep.evaluation.longmemeval import load_longmemeval
from onestep.evaluation.runner import QueryResult, format_report, run_eval
from onestep.memory.sqlite_store import SQLiteMemoryStore
from onestep.memory.types import Episode

RESULTS_DIR = Path("eval/results")
PRIVATE_RESULTS_DIR = RESULTS_DIR / "private"
DATA_DIR = Path("eval/data")
SYNTHETIC_PATH = Path("eval/datasets/synthetic_v0.json")
ENGINE = "fts5-keyword"


def _cmd_add(args: argparse.Namespace) -> int:
    store = SQLiteMemoryStore(load_settings().db_path)
    try:
        episode = Episode(
            source=args.source,
            role="user",
            text=args.text,
            created_at=datetime.now(UTC),
        )
        inserted = store.add_episodes([episode])
    finally:
        store.close()
    print(f"{'stored' if inserted else 'already present'}: {episode.id}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    store = SQLiteMemoryStore(load_settings().db_path)
    try:
        hits = store.search(args.query, limit=args.k)
    finally:
        store.close()
    if not hits:
        print("no matches")
        return 0
    for hit in hits:
        print(f"{hit.score:7.3f}  [{hit.source}] {hit.created_at[:10]}  {hit.text}")
    return 0


def _cmd_serve(_: argparse.Namespace) -> int:
    from onestep.mcp.server import build_server

    store = SQLiteMemoryStore(load_settings().db_path)
    build_server(store).run()  # stdio transport by default
    return 0


def _load_benchmark(name: str, limit: int | None) -> tuple[list[Dataset], Path]:
    if name == "synthetic":
        return [load_dataset(SYNTHETIC_PATH)], SYNTHETIC_PATH
    if name in ("longmemeval", "longmemeval-turn"):
        path = DATA_DIR / "longmemeval" / "longmemeval_s_cleaned.json"
        granularity = "turn" if name == "longmemeval-turn" else "session"
        return load_longmemeval(path, granularity=granularity, limit=limit), path
    if name == "locomo":
        path = DATA_DIR / "locomo" / "locomo10.json"
        return load_locomo(path, limit=limit), path
    raise SystemExit(f"unknown benchmark: {name}")


def _cmd_eval(args: argparse.Namespace) -> int:
    datasets, _ = _load_benchmark(args.benchmark, args.limit)
    summary, results = run_eval(
        datasets, engine=ENGINE, make_store=SQLiteMemoryStore, k=args.k, benchmark=args.benchmark
    )
    out_dir = PRIVATE_RESULTS_DIR if args.private else RESULTS_DIR
    _write_outputs(out_dir, args.benchmark, summary, results)
    print(format_report(summary))
    print(f"\nSummary: {out_dir / f'{args.benchmark}_{ENGINE}_k{args.k}.json'}")
    return 0


def _write_outputs(
    out_dir: Path, benchmark: str, summary: dict, results: list[QueryResult]
) -> None:
    """Summary metrics go in eval/results/. Per-query details (query text, top ids) go in a
    git-ignored details/ folder, since benchmark questions and personal history must not be
    committed."""
    stem = f"{benchmark}_{ENGINE}_k{summary['k']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    details_dir = out_dir / "details"
    details_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "dataset": r.dataset,
            "query_id": r.query_id,
            "category": r.category,
            "query": r.query,
            "recall": r.recall,
            "top_groups": list(r.top_groups),
        }
        for r in results
    ]
    (details_dir / f"{stem}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="onestep", description="Personal memory hub.")
    parser.add_argument("--version", action="version", version=f"onestep {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="store a memory")
    add.add_argument("text")
    add.add_argument("--source", default="manual")
    add.set_defaults(func=_cmd_add)

    search = sub.add_parser("search", help="keyword search over stored memories")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.set_defaults(func=_cmd_search)

    serve = sub.add_parser("serve", help="run the MCP server over stdio")
    serve.set_defaults(func=_cmd_serve)

    ev = sub.add_parser("eval", help="run retrieval eval on a benchmark")
    ev.add_argument("benchmark", choices=["synthetic", "longmemeval", "longmemeval-turn", "locomo"])
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--limit", type=int, default=None, help="first N haystacks (quick runs)")
    ev.add_argument(
        "--private",
        action="store_true",
        help="write outputs to eval/results/private/ (never committed)",
    )
    ev.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
