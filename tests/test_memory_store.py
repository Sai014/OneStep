from datetime import UTC, datetime
from pathlib import Path

from onestep.memory.sqlite_store import SQLiteMemoryStore, fts_query
from onestep.memory.types import Episode


def _ep(text: str, source: str = "chatgpt") -> Episode:
    return Episode(
        source=source,
        role="user",
        text=text,
        created_at=datetime(2026, 1, 5, 10, 0, tzinfo=UTC),
        conversation_id="c1",
    )


def test_episode_id_is_content_derived():
    assert _ep("hello").id == _ep("hello").id
    assert _ep("hello").id != _ep("hello!").id


def test_add_is_idempotent(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "m.db")
    assert store.add_episodes([_ep("I like tea")]) == 1
    assert store.add_episodes([_ep("I like tea")]) == 0
    assert store.count() == 1
    store.close()


def test_search_ranks_matching_episode_first(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "m.db")
    store.add_episodes(
        [_ep("I planted tomatoes in the garden"), _ep("Passport renewal is in February")]
    )
    hits = store.search("garden tomatoes", limit=5)
    assert hits and hits[0].text.startswith("I planted tomatoes")
    assert hits[0].score > 0
    store.close()


def test_search_survives_punctuation_and_empty_queries(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "m.db")
    store.add_episodes([_ep("Sleep goal: lights out by 23:00")])
    assert store.search('"sleep" AND (') != []
    assert store.search("   ") == []
    assert store.search("!!!") == []
    store.close()


def test_data_persists_across_reopen(tmp_path: Path):
    path = tmp_path / "m.db"
    store = SQLiteMemoryStore(path)
    store.add_episodes([_ep("Coffee order: oat milk flat white")])
    store.close()
    reopened = SQLiteMemoryStore(path)
    assert reopened.count() == 1
    assert reopened.search("coffee")[0].source == "chatgpt"
    reopened.close()


def test_fts_query_quotes_terms():
    assert fts_query('a "b" c') == '"a" OR "b" OR "c"'
    assert fts_query("   ") == ""


def test_concurrent_readers_and_writer(tmp_path: Path):
    import threading

    store = SQLiteMemoryStore(tmp_path / "m.db")
    store.add_episodes([_ep(f"seed note number {i} about tea") for i in range(50)])
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            for _ in range(50):
                assert store.search("tea", limit=5)
        except Exception as exc:  # noqa: BLE001 - collected and asserted on below
            errors.append(exc)

    def writer() -> None:
        try:
            for i in range(50):
                store.add_episodes([_ep(f"live note {i} about coffee", source="manual")])
        except Exception as exc:  # noqa: BLE001 - collected and asserted on below
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    threads.append(threading.Thread(target=writer))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert store.count() == 100
    store.close()
