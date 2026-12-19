"""LoCoMo loader (locomo10.json). One haystack per conversation, many QA queries each.

Source: github.com/snap-research/locomo (data/locomo10.json).
Gold is turn-level: evidence ids such as "D1:3" name the turns that answer the question.
Queries with no evidence are skipped and counted, since they cannot be scored for retrieval.
Data is treated as untrusted input: it is parsed as JSON and read field by field, never executed.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from onestep.evaluation.dataset import Dataset, DatasetEpisode, DatasetQuery

DATE_FORMAT = "%I:%M %p on %d %B, %Y"
EVIDENCE_PATTERN = re.compile(r"D\d+:\d+")
SESSION_PATTERN = re.compile(r"session_(\d+)$")


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value.strip(), DATE_FORMAT).replace(tzinfo=UTC)


def _parse_evidence(values: list[str]) -> frozenset[str]:
    found: set[str] = set()
    for value in values:
        found.update(EVIDENCE_PATTERN.findall(str(value)))
    return frozenset(found)


def load_locomo(path: Path, limit: int | None = None) -> list[Dataset]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    datasets: list[Dataset] = []
    for sample in raw[:limit]:
        conversation = sample["conversation"]
        sample_id = str(sample["sample_id"])
        episodes: list[DatasetEpisode] = []
        session_numbers = sorted(
            int(m.group(1)) for key in conversation if (m := SESSION_PATTERN.match(key))
        )
        for number in session_numbers:
            start = _parse_date(conversation[f"session_{number}_date_time"])
            for turn_index, turn in enumerate(conversation[f"session_{number}"]):
                dia_id = str(turn["dia_id"])
                episodes.append(
                    DatasetEpisode(
                        id=dia_id,
                        source="locomo",
                        role=str(turn["speaker"]),
                        text=str(turn["text"]),
                        created_at=start + timedelta(seconds=turn_index),
                        conversation_id=f"{sample_id}:session_{number}",
                        group=dia_id,
                    )
                )
        queries: list[DatasetQuery] = []
        skipped = 0
        for index, qa in enumerate(sample["qa"]):
            gold = _parse_evidence(qa.get("evidence", []))
            if not gold:
                skipped += 1
                continue
            queries.append(
                DatasetQuery(
                    id=f"{sample_id}:q{index}",
                    query=str(qa["question"]),
                    gold=gold,
                    category=str(qa.get("category", "")),
                )
            )
        datasets.append(
            Dataset(
                name=f"locomo:{sample_id}",
                description="LoCoMo conversation",
                episodes=episodes,
                queries=queries,
                skipped_queries=skipped,
            )
        )
    return datasets
