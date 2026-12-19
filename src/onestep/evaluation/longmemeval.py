"""LongMemEval loader (cleaned release). One haystack per question.

Source: huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json).

Two granularities over the same data:
- "session": gold is the answer sessions. A hit means an answer session is in the top-k sessions.
- "turn":    gold is the turns flagged has_answer. Each turn is its own group, so this is the
             stricter, LoCoMo-comparable number. Questions with no flagged turn are skipped.

For knowledge-update questions the loader also records the newest answer session by date. That
is the session holding the current fact, so the runner can check whether it outranks the older one.

Data is treated as untrusted input: parsed as JSON and read field by field, never executed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from onestep.evaluation.dataset import Dataset, DatasetEpisode, DatasetQuery

DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"
Granularity = Literal["session", "turn"]


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, DATE_FORMAT).replace(tzinfo=UTC)


def load_longmemeval(
    path: Path, granularity: Granularity = "session", limit: int | None = None
) -> list[Dataset]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    datasets: list[Dataset] = []
    for item in raw[:limit]:
        qid = str(item["question_id"])
        session_dates: dict[str, datetime] = {}
        episodes: list[DatasetEpisode] = []
        flagged_turns: set[str] = set()
        for sid, session, date in zip(
            item["haystack_session_ids"],
            item["haystack_sessions"],
            item["haystack_dates"],
            strict=True,
        ):
            start = _parse_date(date)
            session_dates[str(sid)] = start
            for turn_index, turn in enumerate(session):
                turn_id = f"{sid}:{turn_index}"
                if turn.get("has_answer"):
                    flagged_turns.add(turn_id)
                episodes.append(
                    DatasetEpisode(
                        id=turn_id,
                        source="longmemeval",
                        role=str(turn["role"]),
                        text=str(turn["content"]),
                        # Offset each turn by its index so identical texts in one session
                        # still get distinct content-hash ids.
                        created_at=start + timedelta(seconds=turn_index),
                        conversation_id=str(sid),
                        group=str(sid) if granularity == "session" else turn_id,
                    )
                )

        if granularity == "session":
            gold = frozenset(str(s) for s in item["answer_session_ids"])
        else:
            gold = frozenset(flagged_turns)

        newest: str | None = None
        if item["question_type"] == "knowledge-update" and gold:
            newest = max(
                (str(s) for s in item["answer_session_ids"]), key=lambda s: session_dates[s]
            )

        skipped = 0
        queries: list[DatasetQuery] = []
        if gold:
            queries.append(
                DatasetQuery(
                    id=qid,
                    query=str(item["question"]),
                    gold=gold,
                    category=str(item["question_type"]),
                    newest_gold=newest,
                )
            )
        else:
            skipped = 1
        datasets.append(
            Dataset(
                name=f"longmemeval_s:{qid}",
                description=f"granularity={granularity}",
                episodes=episodes,
                queries=queries,
                skipped_queries=skipped,
            )
        )
    return datasets
