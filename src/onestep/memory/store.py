"""Storage-agnostic interface. All memory-engine access goes through this seam."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from onestep.memory.types import Episode, SearchHit


class MemoryStore(ABC):
    @abstractmethod
    def add_episodes(self, episodes: Iterable[Episode]) -> int:
        """Insert episodes. Ids already present are skipped. Returns the number inserted."""

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        """Return the best matches for ``query``, highest score first."""

    @abstractmethod
    def count(self) -> int:
        """Number of stored episodes."""

    @abstractmethod
    def close(self) -> None:
        """Release any open resources."""
