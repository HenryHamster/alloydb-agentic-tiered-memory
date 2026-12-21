"""Memory service: validation offline; queue, registry, REST and MCP against Postgres when
DEV_TEST_DSN points at a scratch database with pgvector (AlloyDB Omni works)."""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from memory_service import core
from memory_service.core import BadRequest, MemoryService, NotFound, field, memory_name, migrate

DSN = os.environ.get("DEV_TEST_DSN")
ALLOYDB_ONLY = "google_ml_integration"


def test_memory_names_are_normalized_and_validated():
    assert memory_name(" Henry ") == "henry"
    for bad in ("", "has space", "-lead", "x" * 64, "a/b"):
        with pytest.raises(BadRequest):
            memory_name(bad)
    assert field(None, "x") is None and field("cc:abc-1", "x") == "cc:abc-1"
    with pytest.raises(BadRequest):
        field("bad value", "x")


class FakeRetainer:
    def __init__(self):
        self.counts = {}
        self.flushed = []

    def rounds_since_maintenance(self, scope):
        return self.counts.get(scope, 0)

    def flush_maintenance(self, scope):
        self.flushed.append(scope)
        self.counts.pop(scope, None)


class FakeSystem:
    def __init__(self):
        self.retainer = FakeRetainer()
        self.retained, self.recalled = [], []

    def record_turn(self, scope, user, assistant, timestamp=None, episode_id=None):
        if user == "boom":
            raise RuntimeError("model down")
        self.retained.append((scope, episode_id, user, assistant))
        self.retainer.counts[scope] = self.retainer.counts.get(scope, 0) + 1
        return SimpleNamespace(extracted=1)

    def context(self, scope, query, **kw):
        self.recalled.append((scope, kw["plan"]))
        return SimpleNamespace(recall=None, format=lambda: "[LONG-TERM MEMORY]\nnothing")

    def close(self):
        pass


@pytest.fixture
def service(monkeypatch):
    if not DSN:
        pytest.skip("Set DEV_TEST_DSN to a scratch Postgres database with pgvector")
    import psycopg2

    def connect():
        return psycopg2.connect(DSN)

    conn = connect()
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_available_extensions WHERE name = %s", [ALLOYDB_ONLY])
        if cur.fetchone() is None:
            # Plain Postgres (CI): 001 holds only AlloyDB extensions and the codelab tables.
            files = tuple(f for f in core.MIGRATIONS if f != "001_schema.sql")
            monkeypatch.setattr(core, "MIGRATIONS", files)
    conn.commit()
    migrate(connect)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM memories WHERE name LIKE 'pytest-%'")
    conn.commit()
    conn.close()
    system = FakeSystem()
    now = [0.0]
    svc = MemoryService(connect, lambda: system, idle_seconds=60, clock=lambda: now[0])
    svc.fake, svc.now = system, now
    yield svc
    svc.stop()


def test_turns_are_deduplicated_retained_in_order_and_failures_back_off(service):
    turns = [
        {"id": "s1:1", "user": "We chose Omni", "assistant": "Noted", "at": "2026-12-07T10:00Z"},
        {"id": "s1:2", "user": "boom", "assistant": "x"},
        {"id": "s1:3", "user": "", "assistant": ""},
    ]
    first = service.enqueue("pytest-a", turns, client="cc", session_id="s1", project="repo")
    again = service.enqueue("pytest-a", turns, client="cc", session_id="s1", project="repo")
    assert (first["queued"], again["queued"], again["duplicates"]) == (2, 0, 2)
    assert service.retain_one() and service.retain_one() and not service.retain_one()
    scope, episode, *_ = service.fake.retained[0]
    assert (scope.user_id, scope.project_id, scope.session_id) == ("pytest-a", "pytest-a", "cc:s1")
    assert episode == "pytest-a:cc:s1:1"
    assert len(service.fake.retained) == 1  # the failed turn waits for its retry time

    service.now[0] = 120
    assert service.flush_idle() == 1 and service.fake.retainer.flushed == [scope]
    listed = {m["name"]: m for m in service.list_memories()}
    assert listed["pytest-a"]["turns_stored"] == 1 and listed["pytest-a"]["turns_pending"] == 1


def test_attach_creates_once_and_recall_needs_an_existing_memory(service):
    assert service.attach("pytest-b")["created"]
    assert not service.attach("PyTest-B")["created"]
    with pytest.raises(NotFound):
        service.attach("pytest-missing", create=False)
    with pytest.raises(NotFound):
        service.recall("pytest-missing", "anything")
    out = service.recall(
        "pytest-b", "what db?", queries=["database choice"], time_range="2026-11-01/2026-11-30"
    )
    assert out["searched"] == ["what db?", "database choice"]
    assert out["time_window"]["start"].startswith("2026-11-01")
    scope, plan = service.fake.recalled[-1]
    assert scope.user_id == "pytest-b" and not plan.llm_used


def test_rest_and_mcp_endpoints_with_token(service):
    import uvicorn

    from memory_service.app import create_app

    app = create_app(service, token="secret")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]

    def call(method, path, body=None, token="secret", headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                **({"Authorization": f"Bearer {token}"} if token else {}),
                **(headers or {}),
            },
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    try:
        assert call("GET", "/health", token=None)[0] == 200
        assert call("GET", "/v1/memories", token="wrong")[0] == 401
        assert call("POST", "/v1/memories", {"name": "pytest-c"})[1]["created"]
        status, body = call(
            "POST",
            "/v1/memories/pytest-c/turns",
            {"session_id": "s", "client": "hermes", "turns": [{"id": "1", "user": "u", "assistant": "a"}]},
        )  # fmt: skip
        assert status == 200 and body["queued"] == 1
        assert call("POST", "/v1/memories/pytest-c/turns", {"turns": []})[0] == 400
        assert call("POST", "/v1/memories/pytest-zz/recall", {"query": "q"})[0] == 404
        assert (
            call("POST", "/v1/memories/pytest-c/recall", {"query": "q", "max_tokens": "lots"})[0]
            == 400
        )

        headers = {"X-Memory-Name": "pytest-c"}
        tools = call(
            "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=headers
        )
        names = {tool["name"] for tool in tools[1]["result"]["tools"]}
        assert {"recall", "get_episode", "get_supporting", "list_memories"} <= names
        result = call(
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "recall", "arguments": {"query": "q", "queries": ["x"]}}},
            headers=headers,
        )[1]["result"]  # fmt: skip
        assert result["structuredContent"]["memory"] == "pytest-c"
    finally:
        server.should_exit = True
        thread.join(5)


def test_transient_errors_are_told_apart_from_permanent_ones():
    from memory_service.core import _is_transient
    from shared.llm import ProviderError

    class APIError(Exception):
        def __init__(self, code):
            self.code = code

    assert _is_transient(ConnectionRefusedError()) and _is_transient(TimeoutError())
    assert _is_transient(APIError(429)) and _is_transient(APIError(503))
    limited = APIError("rate_limit_exceeded")
    limited.status_code = 429
    assert _is_transient(limited)
    assert _is_transient(ProviderError("busy", retryable=True))
    assert not _is_transient(ProviderError("bad key"))
    assert not _is_transient(APIError(400)) and not _is_transient(ValueError("bad output"))
    try:
        try:
            raise APIError(500)
        except APIError as cause:
            raise RuntimeError("wrapped") from cause
    except RuntimeError as wrapped:
        assert _is_transient(wrapped)


def test_an_outage_does_not_use_up_attempts_and_failed_turns_can_be_requeued(service):
    import psycopg2

    calls = {"n": 0}

    def flaky(scope, user, assistant, timestamp=None, episode_id=None):
        calls["n"] += 1
        if user == "outage":
            raise psycopg2.OperationalError("server closed the connection")
        raise ValueError("bad model output")

    service.fake.record_turn = flaky
    service.enqueue(
        "pytest-r",
        [
            {"id": "o", "user": "outage", "assistant": "a"},
            {"id": "p", "user": "perm", "assistant": "a"},
        ],
        client="cc",
        session_id="s",
    )

    def row(episode):
        return service._query(
            "SELECT status, attempts, retries, next_attempt_at - now() FROM memory_turns "
            "WHERE memory='pytest-r' AND episode_id=%s",
            (episode,),
        )[0]

    def due():
        service._query(
            "UPDATE memory_turns SET next_attempt_at=now() WHERE memory='pytest-r'", fetch=False
        )

    for _ in range(7):
        due()
        while service.retain_one():
            pass
    status, attempts, retries, wait = row("cc:o")
    assert (status, attempts, retries) == ("pending", 0, 7)  # still queued after 7 outages
    assert 3500 < wait.total_seconds() <= 3600  # backed off to the one-hour cap
    assert row("cc:p")[:2] == ("failed", 3)  # permanent errors give up after 3 tries
    assert service.requeue_failed("pytest-r") == 1
    assert row("cc:p")[:2] == ("pending", 0)


def test_recall_failure_does_not_reset_the_worker_system(service):
    import psycopg2

    built = []

    class System(FakeSystem):
        def context(self, scope, query, **kw):
            raise psycopg2.OperationalError("gone")

    service._build = lambda: built.append(System()) or built[-1]
    worker = service.system("retain")
    service.attach("pytest-b")
    with pytest.raises(psycopg2.OperationalError):
        service.recall("pytest-b", "q")
    assert service.system("retain") is worker  # only the recall system was dropped
    assert "recall" not in service._systems


def test_text_postgres_cannot_store_does_not_block_the_batch(service):
    turns = [
        {"id": "n1", "user": "log \x00 line", "assistant": "cut emoji \ud83d"},
        {"id": "n2", "user": "next turn", "assistant": "ok"},
    ]
    sent = service.enqueue("pytest-n", turns, client="cc", session_id="s")
    assert sent["queued"] == 2
    assert service.retain_one() and service.retain_one()
    assert [t[2:] for t in service.fake.retained] == [
        ("log  line", "cut emoji ?"),
        ("next turn", "ok"),
    ]
    assert service.recall("pytest-n", "what \x00?", queries=["\ud83d x"])["searched"] == [
        "what ?",
        "? x",
    ]
