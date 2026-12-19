"""MCP hub server (FastMCP). Phase 1 exposes add_memory and search_memory."""

from __future__ import annotations

from datetime import UTC, datetime

from fastmcp import FastMCP

from onestep.memory.store import MemoryStore
from onestep.memory.types import Episode


def build_server(store: MemoryStore) -> FastMCP:
    mcp = FastMCP("onestep")

    @mcp.tool
    def add_memory(content: str, source: str = "manual") -> dict:
        """Store a memory the user wants kept. Returns the stored record's id."""
        episode = Episode(
            source=source,
            role="user",
            text=content,
            created_at=datetime.now(UTC),
        )
        inserted = store.add_episodes([episode])
        return {"id": episode.id, "inserted": bool(inserted)}

    @mcp.tool
    def search_memory(query: str, limit: int = 5) -> list[dict]:
        """Search stored memories by keyword. Returns the best matches, highest score first."""
        return [
            {
                "id": hit.id,
                "text": hit.text,
                "source": hit.source,
                "created_at": hit.created_at,
                "score": round(hit.score, 4),
            }
            for hit in store.search(query, limit=limit)
        ]

    return mcp
