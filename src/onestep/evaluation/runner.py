"""Run a retrieval engine over one or more haystacks and report retrieval metrics.

Each dataset is ingested into its own temporary store, so haystacks never leak into each other.
Metrics are computed per query on de-duplicated groups, then averaged over all queries.
"""

from __future__ import annotations

import statistics
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from onestep.evaluation.dataset import Dataset
from onestep.evaluation.metrics import hit_at_k, recall_at_k, reciprocal_rank_at_k
from onestep.memory.store import MemoryStore
from onestep.memory.types import Episode

StoreFactory = Callable[[Path], MemoryStore]

# Ask the engine for more turns than k, because several turns can belong to one group.
SEARCH_DEPTH = 100


@dataclass(frozen=True)
class QueryResult:
    dataset: str
    query_id: str
    category: str
    query: str
    recall: float
    hit: float
    rr: float
    top_groups: tuple[str, ...]
    latency_ms: float


def _ranked_groups(store_hits: Iterable[str], group_of: dict[str, str], k: int) -> list[str]:
    seen: list[str] = []
    for store_id in store_hits:
        group = group_of.get(store_id, store_id)
        if group not in seen:
            seen.append(group)
            if len(seen) == k:
                break
    return seen


def _evaluate_one(
    dataset: Dataset, make_store: StoreFactory, k: int, tmp: Path
) -> tuple[list[QueryResult], float, int, int]:
    store = make_store(tmp / "eval.db")
    episodes = [
        Episode(
            source=e.source,
            role=e.role,
            text=e.text,
            created_at=e.created_at,
            conversation_id=e.conversation_id,
        )
        for e in dataset.episodes
    ]
    dataset_by_store_id = {ep.id: de for ep, de in zip(episodes, dataset.episodes, strict=True)}
    group_of = {sid: de.group for sid, de in dataset_by_store_id.items()}

    started = time.perf_counter()
    store.add_episodes(episodes)
    ingest_seconds = time.perf_counter() - started

    results: list[QueryResult] = []
    for query in dataset.queries:
        started = time.perf_counter()
        hits = store.search(query.query, limit=SEARCH_DEPTH)
        latency_ms = (time.perf_counter() - started) * 1000
        ranked = _ranked_groups((h.id for h in hits), group_of, k)
        gold = set(query.gold)
        results.append(
            QueryResult(
                dataset=dataset.name,
                query_id=query.id,
                category=query.category,
                query=query.query,
                recall=recall_at_k(ranked, gold, k),
                hit=hit_at_k(ranked, gold, k),
                rr=reciprocal_rank_at_k(ranked, gold, k),
                top_groups=tuple(ranked),
                latency_ms=latency_ms,
            )
        )
    stored = store.count()
    store.close()
    size = sum(p.stat().st_size for p in tmp.glob("eval.db*") if p.is_file())
    return results, ingest_seconds, stored, size


def _percentile(values: list[float], pct: int) -> float:
    if len(values) == 1:
        return values[0]
    cuts = statistics.quantiles(sorted(values), n=100, method="inclusive")
    return cuts[pct - 1]


def run_eval(
    datasets: list[Dataset],
    engine: str,
    make_store: StoreFactory,
    k: int = 5,
    benchmark: str = "",
) -> tuple[dict, list[QueryResult]]:
    all_results: list[QueryResult] = []
    ingest_total = 0.0
    episodes_total = 0
    size_total = 0
    queries_skipped = 0
    for dataset in datasets:
        with tempfile.TemporaryDirectory() as tmp:
            results, ingest_s, stored, size = _evaluate_one(dataset, make_store, k, Path(tmp))
        all_results.extend(results)
        ingest_total += ingest_s
        episodes_total += stored
        size_total += size
        queries_skipped += dataset.skipped_queries

    recalls = [r.recall for r in all_results]
    latencies = [r.latency_ms for r in all_results]
    by_category: dict[str, dict[str, float]] = {}
    for category in sorted({r.category for r in all_results}):
        subset = [r for r in all_results if r.category == category]
        by_category[category] = {
            "queries": len(subset),
            f"recall@{k}": round(statistics.fmean(r.recall for r in subset), 4),
        }

    summary = {
        "benchmark": benchmark or (datasets[0].name if datasets else ""),
        "engine": engine,
        "k": k,
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "haystacks": len(datasets),
        "episodes": episodes_total,
        "queries_scored": len(all_results),
        "queries_skipped_no_gold": queries_skipped,
        "metrics": {
            f"recall@{k}": round(statistics.fmean(recalls), 4) if recalls else 0.0,
            f"hit@{k}": round(statistics.fmean(r.hit for r in all_results), 4) if recalls else 0.0,
            f"mrr@{k}": round(statistics.fmean(r.rr for r in all_results), 4) if recalls else 0.0,
            "ingest_seconds_per_1k": round(ingest_total / max(episodes_total, 1) * 1000, 4),
            "search_p50_ms": round(_percentile(latencies, 50), 3) if latencies else 0.0,
            "search_p95_ms": round(_percentile(latencies, 95), 3) if latencies else 0.0,
            "db_size_mb_total": round(size_total / 1024 / 1024, 2),
        },
        "by_category": by_category,
    }
    return summary, all_results


def format_report(summary: dict) -> str:
    k = summary["k"]
    m = summary["metrics"]
    lines = [
        f"## {summary['benchmark']} / {summary['engine']}",
        "",
        (
            f"Haystacks: {summary['haystacks']} · Episodes: {summary['episodes']} · "
            f"Queries scored: {summary['queries_scored']} "
            f"(skipped, no gold: {summary['queries_skipped_no_gold']}) · k={k}"
        ),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| recall@{k} | {m[f'recall@{k}']:.3f} |",
        f"| hit@{k} | {m[f'hit@{k}']:.3f} |",
        f"| MRR@{k} | {m[f'mrr@{k}']:.3f} |",
        f"| ingest s / 1k episodes | {m['ingest_seconds_per_1k']:.4f} |",
        f"| search p50 / p95 (ms) | {m['search_p50_ms']:.3f} / {m['search_p95_ms']:.3f} |",
        f"| DB size, all haystacks (MB) | {m['db_size_mb_total']:.2f} |",
    ]
    if summary["by_category"]:
        lines += ["", "| Category | Queries | recall@" + str(k) + " |", "|---|---|---|"]
        lines += [
            f"| {cat} | {v['queries']} | {v[f'recall@{k}']:.3f} |"
            for cat, v in summary["by_category"].items()
        ]
    return "\n".join(lines)
