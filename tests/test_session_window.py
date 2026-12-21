"""Offline checks of the codelab Valkey sliding window (legacy baseline; the memory system no
longer uses it)."""

import json
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import redis
from recall_fixtures import NOW
from test_offline import MemoryValkey

from valkey_buffer import (
    IN_MEMORY_VALKEY_FALLBACK,
    SessionBuffer,
    get_session_context_buffer,
)

TURNS_KEY = "session:{s}:turns"


@pytest.fixture(autouse=True)
def clear_fallback():
    IN_MEMORY_VALKEY_FALLBACK.clear()
    yield
    IN_MEMORY_VALKEY_FALLBACK.clear()


def summarizer(text="summary"):
    return MagicMock(return_value=text)


def test_each_round_gets_one_id_and_timestamp():
    buffer = SessionBuffer(MemoryValkey(), summarizer())
    first = buffer.append("s", "hello", "hi", at=NOW)
    second = buffer.append("s", "next", "ok", at=NOW + timedelta(minutes=1))

    window = buffer.read("s")
    assert window.round_ids == [first, second]
    assert [turn.round_id for turn in window.turns] == [first, first, second, second]
    assert window.turns[2].at == NOW + timedelta(minutes=1)
    assert not window.degraded


def test_compaction_summarizes_old_rounds_then_keeps_the_window():
    generate = summarizer("rolled up")
    buffer = SessionBuffer(MemoryValkey(), generate, trigger_limit=2, window_size=1)
    ids = [buffer.append("s", f"user {n}", f"answer {n}") for n in range(3)]

    prompt = generate.call_args.args[0]
    assert "user 0" in prompt and "answer 1" in prompt and "user 2" not in prompt
    window = buffer.read("s")
    assert window.summary == "rolled up"
    assert window.round_ids == [ids[2]]


def test_trim_removes_only_what_was_summarized():
    """A turn appended while the summary was being written must survive the trim."""
    store = MemoryValkey()

    def generate(prompt):
        store.rpush(TURNS_KEY, json.dumps({"role": "user", "content": "late arrival"}))
        return "summary"

    buffer = SessionBuffer(store, generate, trigger_limit=2, window_size=1)
    for n in range(3):
        buffer.append("s", f"user {n}", f"answer {n}")

    assert [turn.content for turn in buffer.read("s").turns] == [
        "user 2",
        "answer 2",
        "late arrival",
    ]


def test_window_size_zero_trims_everything_after_summarizing():
    buffer = SessionBuffer(MemoryValkey(), summarizer(), trigger_limit=1, window_size=0)
    buffer.append("s", "a", "b")
    buffer.append("s", "c", "d")
    window = buffer.read("s")
    assert window.turns == [] and window.summary == "summary"


def test_failed_summary_keeps_turns_and_does_not_fall_back():
    generate = MagicMock(side_effect=RuntimeError("model down"))
    buffer = SessionBuffer(MemoryValkey(), generate, trigger_limit=1, window_size=0)
    buffer.append("s", "a", "b")
    buffer.append("s", "c", "d")

    window = buffer.read("s")
    assert [turn.content for turn in window.turns] == ["a", "b", "c", "d"]
    assert window.summary == ""
    assert IN_MEMORY_VALKEY_FALLBACK == {}


def test_valkey_outage_uses_the_fallback_with_the_same_compaction():
    store = MagicMock()
    store.rpush.side_effect = redis.exceptions.ConnectionError("offline")
    store.get.side_effect = redis.exceptions.ConnectionError("offline")
    buffer = SessionBuffer(store, summarizer("kept"), trigger_limit=1, window_size=1)
    buffer.append("s", "a", "b")
    last = buffer.append("s", "c", "d")

    window = buffer.read("s")
    assert window.degraded
    assert window.summary == "kept"
    assert window.round_ids == [last]


def test_turns_stored_before_round_ids_still_load():
    store = MemoryValkey()
    store.rpush(TURNS_KEY, json.dumps({"role": "user", "content": "old"}))
    store.rpush(TURNS_KEY, "not json")
    window = SessionBuffer(store).read("s")
    assert [turn.content for turn in window.turns] == ["old"]
    assert window.round_ids == []
    assert get_session_context_buffer(store, "s")["recent_turns"] == [
        {"role": "user", "content": "old"}
    ]
