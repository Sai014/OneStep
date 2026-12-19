"""SQLite episode store with FTS5 keyword search (Phase 1 engine)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from onestep.memory.store import MemoryStore
from onestep.memory.types import Episode, SearchHit

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    seq             INTEGER PRIMARY KEY AUTOINCREMENT,
    id              TEXT NOT NULL UNIQUE,
    source          TEXT NOT NULL,
    conversation_id TEXT,
    role            TEXT NOT NULL,
    text            TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    ext             TEXT,
    recorded_at     TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    text, content='episodes', content_rowid='seq', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, text) VALUES (new.seq, new.text);
END;
CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, text) VALUES ('delete', old.seq, old.text);
END;
"""

INSERT_SQL = """
INSERT OR IGNORE INTO episodes
    (id, source, conversation_id, role, text, created_at, ext, recorded_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

SEARCH_SQL = """
SELECT e.id, e.text, e.source, e.created_at, e.conversation_id, bm25(episodes_fts) AS rank
FROM episodes_fts
JOIN episodes e ON e.seq = episodes_fts.rowid
WHERE episodes_fts MATCH ?
ORDER BY rank
LIMIT ?
"""


def fts_query(query: str) -> str:
    """Turn free text into an FTS5 expression. Any term may match; BM25 ranks the results."""
    terms = re.findall(r"\w+", query)
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


BUSY_TIMEOUT_SECONDS = 30.0


class SQLiteMemoryStore(MemoryStore):
    """Concurrency model: WAL mode, one connection per thread, and a single write lock.

    WAL lets readers run in parallel with each other and with the writer, so reads take no
    lock. SQLite allows one writer at a time, so the process-wide write lock keeps writers
    from racing for the database file and hitting SQLITE_BUSY.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._registry_lock = threading.Lock()
        self._write_lock = threading.Lock()
        conn = self._connection()
        conn.execute("PRAGMA journal_mode=WAL")  # persistent: stored in the database file
        conn.executescript(SCHEMA)

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            # Each connection is only used by the thread that created it; check_same_thread=False
            # lets close() release every thread's connection at shutdown.
            conn = sqlite3.connect(
                str(self.path), timeout=BUSY_TIMEOUT_SECONDS, check_same_thread=False
            )
            self._local.conn = conn
            with self._registry_lock:
                self._connections.append(conn)
        return conn

    def add_episodes(self, episodes: Iterable[Episode]) -> int:
        recorded_at = datetime.now(UTC).isoformat()
        inserted = 0
        conn = self._connection()
        with self._write_lock, conn:
            for ep in episodes:
                cur = conn.execute(
                    INSERT_SQL,
                    (
                        ep.id,
                        ep.source,
                        ep.conversation_id,
                        ep.role,
                        ep.text,
                        ep.created_at.isoformat(),
                        json.dumps(ep.ext, sort_keys=True) if ep.ext is not None else None,
                        recorded_at,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        match = fts_query(query)
        if not match:
            return []
        rows = self._connection().execute(SEARCH_SQL, (match, limit)).fetchall()
        # bm25() is lower-is-better and negative; flip the sign so higher scores rank first.
        return [
            SearchHit(
                id=row[0],
                text=row[1],
                source=row[2],
                created_at=row[3],
                conversation_id=row[4],
                score=-float(row[5]),
            )
            for row in rows
        ]

    def count(self) -> int:
        return int(self._connection().execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def close(self) -> None:
        with self._registry_lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()
