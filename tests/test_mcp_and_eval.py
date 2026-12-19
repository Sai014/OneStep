import asyncio
from pathlib import Path

from fastmcp import Client

from onestep.evaluation.dataset import load_dataset
from onestep.evaluation.locomo import load_locomo
from onestep.evaluation.metrics import hit_at_k, recall_at_k, reciprocal_rank_at_k
from onestep.evaluation.runner import run_eval
from onestep.mcp.server import build_server
from onestep.memory.sqlite_store import SQLiteMemoryStore

DATASET = Path(__file__).resolve().parents[1] / "eval" / "datasets" / "synthetic_v0.json"


def test_mcp_tools_round_trip(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "m.db")
    server = build_server(store)

    async def scenario() -> None:
        async with Client(server) as client:
            names = {t.name for t in await client.list_tools()}
            assert names == {"add_memory", "search_memory"}

            added = (await client.call_tool("add_memory", {"content": "Sleep by 23:00"})).data
            assert added["inserted"] is True

            hits = (await client.call_tool("search_memory", {"query": "sleep"})).data
            assert hits and hits[0]["text"] == "Sleep by 23:00"

    asyncio.run(scenario())
    store.close()


def test_metrics_on_known_ranking():
    ranked = ["a", "x", "b"]
    gold = {"a", "b"}
    assert recall_at_k(ranked, gold, 2) == 0.5
    assert recall_at_k(ranked, gold, 3) == 1.0
    assert hit_at_k(ranked, gold, 1) == 1.0
    assert reciprocal_rank_at_k(ranked, {"b"}, 3) == 1 / 3
    assert reciprocal_rank_at_k(ranked, {"z"}, 3) == 0.0


def test_eval_runs_on_synthetic_dataset():
    dataset = load_dataset(DATASET)
    summary, results = run_eval(
        [dataset], engine="fts5-keyword", make_store=SQLiteMemoryStore, k=5, benchmark="synthetic"
    )
    assert summary["episodes"] == len(dataset.episodes)
    assert summary["queries_scored"] == len(dataset.queries) == len(results)
    assert 0.0 <= summary["metrics"]["recall@5"] <= 1.0


def test_locomo_loader_skips_queries_without_evidence():
    locomo = Path(__file__).resolve().parents[1] / "eval" / "data" / "locomo" / "locomo10.json"
    if not locomo.exists():
        import pytest

        pytest.skip("LoCoMo data not downloaded (eval/data is git-ignored)")
    datasets = load_locomo(locomo)
    assert len(datasets) == 10
    assert sum(d.skipped_queries for d in datasets) == 4
    assert all(q.gold for d in datasets for q in d.queries)
