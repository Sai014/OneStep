"""Core memory record types."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Episode:
    """One raw, immutable piece of history (a message, a note, a manual memory).

    ``id`` is content-derived, so re-importing the same export is a no-op.
    """

    source: str
    role: str
    text: str
    created_at: datetime
    conversation_id: str | None = None
    ext: dict | None = None
    id: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.id:
            digest = hashlib.sha256(
                "\x1f".join(
                    [
                        self.source,
                        self.conversation_id or "",
                        self.role,
                        self.created_at.isoformat(),
                        self.text,
                    ]
                ).encode("utf-8")
            ).hexdigest()
            object.__setattr__(self, "id", digest[:32])


@dataclass(frozen=True, slots=True)
class SearchHit:
    id: str
    text: str
    source: str
    created_at: str
    conversation_id: str | None
    score: float
