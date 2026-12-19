"""Eval dataset format: haystacks of episodes plus queries with gold ids.

A dataset is one isolated haystack: its own episodes, its own store, and the queries that run
against it. Benchmarks with one haystack per question (LongMemEval) produce many datasets.

Episode ``group`` is the unit that retrieval is scored on. Results are de-duplicated by group,
so a LongMemEval session counts once no matter how many of its turns match. For LoCoMo each
turn is its own group.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class DatasetEpisode:
    id: str
    source: str
    role: str
    text: str
    created_at: datetime
    conversation_id: str | None
    group: str


@dataclass(frozen=True)
class DatasetQuery:
    id: str
    query: str
    gold: frozenset[str]
    category: str = ""
    # Gold group with the latest date, when the benchmark defines an update (knowledge-update).
    newest_gold: str | None = None


@dataclass(frozen=True)
class Dataset:
    name: str
    description: str
    episodes: list[DatasetEpisode]
    queries: list[DatasetQuery] = field(default_factory=list)
    skipped_queries: int = 0  # queries the loader dropped because they have no gold ids


def load_dataset(path: Path) -> Dataset:
    """Load the project's own JSON format (used by the synthetic smoke set)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    episodes = [
        DatasetEpisode(
            id=e["id"],
            source=e["source"],
            role=e.get("role", "user"),
            text=e["text"],
            created_at=datetime.fromisoformat(e["created_at"]),
            conversation_id=e.get("conversation_id"),
            group=e["id"],
        )
        for e in raw["episodes"]
    ]
    queries = [
        DatasetQuery(id=q["id"], query=q["query"], gold=frozenset(q["gold"]))
        for q in raw["queries"]
    ]
    return Dataset(
        name=raw["name"],
        description=raw.get("description", ""),
        episodes=episodes,
        queries=queries,
    )
