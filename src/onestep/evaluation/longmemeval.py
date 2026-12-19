"""LongMemEval loader (cleaned release). One haystack per question.

Source: huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json).
Gold is session-level: a retrieval hit means the answer session appears in the top-k sessions.
Data is treated as untrusted input: it is parsed as JSON and read field by field, never executed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from onestep.evaluation.dataset import Dataset, DatasetEpisode, DatasetQuery

DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, DATE_FORMAT).replace(tzinfo=UTC)


def load_longmemeval(path: Path, limit: int | None = None) -> list[Dataset]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    datasets: list[Dataset] = []
    for item in raw[:limit]:
        qid = str(item["question_id"])
        episodes: list[DatasetEpisode] = []
        for sid, session, date in zip(
            item["haystack_session_ids"],
            item["haystack_sessions"],
            item["haystack_dates"],
            strict=True,
        ):
            start = _parse_date(date)
            for turn_index, turn in enumerate(session):
                episodes.append(
                    DatasetEpisode(
                        id=f"{sid}:{turn_index}",
                        source="longmemeval",
                        role=str(turn["role"]),
                        text=str(turn["content"]),
                        # Offset each turn by its index so identical texts in one session
                        # still get distinct content-hash ids.
                        created_at=start + timedelta(seconds=turn_index),
                        conversation_id=str(sid),
                        group=str(sid),
                    )
                )
        gold = frozenset(str(s) for s in item["answer_session_ids"])
        query = DatasetQuery(
            id=qid,
            query=str(item["question"]),
            gold=gold,
            category=str(item["question_type"]),
        )
        datasets.append(
            Dataset(name=f"longmemeval_s:{qid}", description="", episodes=episodes, queries=[query])
        )
    return datasets
