"""Hermes provider: turns are posted, kept on disk when the service is down, and resent."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "hermes_tiered_memory",
    Path(__file__).resolve().parent.parent / "clients" / "hermes" / "tiered_memory" / "__init__.py",
)
plugin = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plugin)


@pytest.fixture
def server():
    received = []
    state = {"up": True}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if state["up"] == "400" and any(t["user"] == "bad" for t in body["turns"]):
                self.send_response(400)
                self.end_headers()
                return
            if state["up"] == "401":
                self.send_response(401)
                self.end_headers()
                return
            if not state["up"]:
                self.send_response(503)
                self.end_headers()
                return
            received.append((self.path, self.headers.get("Authorization"), body))
            reply = (
                {"queued": len(body.get("turns", []))}
                if self.path.endswith("/turns")
                else {"context": "[LONG-TERM MEMORY]\nx", "memories_found": 1, "memory": "m"}
            )
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", received, state
    httpd.shutdown()


def provider(monkeypatch, tmp_path, url, **init):
    monkeypatch.setenv("MEMORY_SERVICE_URL", url)
    monkeypatch.setenv("MEMORY_NAME", "Alex")
    monkeypatch.setenv("MEMORY_SERVICE_TOKEN", "tok")
    p = plugin.TieredMemoryProvider()
    assert p.is_available()
    assert {s["name"] for s in p.get_tool_schemas()} == {"memory_recall", "memory_get_episode"}
    p.initialize("s1", hermes_home=str(tmp_path), platform="cli", **init)
    return p


def test_turns_are_sent_spooled_when_down_and_resent(server, monkeypatch, tmp_path):
    url, received, state = server
    p = provider(monkeypatch, tmp_path, url)
    p.sync_turn("We picked Omni", "Noted")
    path, auth, body = received[-1]
    assert path == "/v1/memories/alex/turns" and auth == "Bearer tok"
    assert body["client"] == "hermes" and body["session_id"] == "s1"
    assert body["turns"][0]["user"] == "We picked Omni" and body["turns"][0]["id"].startswith("s1:")

    state["up"] = False
    p.sync_turn("second", "reply 2")
    assert (tmp_path / "tiered_memory_pending.jsonl").exists()
    state["up"] = True
    p.sync_turn("third", "reply 3")
    assert [t["user"] for t in received[-1][2]["turns"]] == ["second", "third"]
    assert not (tmp_path / "tiered_memory_pending.jsonl").exists()


def test_recall_tool_and_no_writes_from_cron(server, monkeypatch, tmp_path):
    url, received, _ = server
    p = provider(monkeypatch, tmp_path, url, agent_context="cron")
    p.sync_turn("cron prompt", "cron reply")
    assert received == []
    out = json.loads(
        p.handle_tool_call(
            "memory_recall", {"query": "db?", "queries": ["database"], "time_range": ""}
        )
    )
    assert out["memories_found"] == 1
    assert received[-1][2] == {"query": "db?", "queries": ["database"], "session_id": "s1"}
    assert p.prefetch("anything") == ""


def test_rejected_turns_are_dropped_not_retried(server, monkeypatch, tmp_path):
    url, received, state = server
    p = provider(monkeypatch, tmp_path, url)
    state["up"] = "400"
    p.sync_turn("bad", "reply")
    assert not (tmp_path / "tiered_memory_pending.jsonl").exists()


def test_a_wrong_token_keeps_turns_and_a_bad_turn_does_not_take_others_with_it(
    server, monkeypatch, tmp_path
):
    url, received, state = server
    p = provider(monkeypatch, tmp_path, url)
    state["up"] = "401"
    p.sync_turn("one", "r")
    p.sync_turn("bad", "r")
    assert len((tmp_path / "tiered_memory_pending.jsonl").read_text().splitlines()) == 2
    state["up"] = "400"
    p.sync_turn("two", "r")
    assert [t["user"] for _, _, body in received for t in body["turns"]] == ["one", "two"]
    assert not (tmp_path / "tiered_memory_pending.jsonl").exists()


def test_concurrent_chats_never_lose_spooled_turns(server, monkeypatch, tmp_path):
    url, received, state = server
    providers = [provider(monkeypatch, tmp_path, url) for _ in range(4)]
    state["up"] = False
    threads = [
        threading.Thread(target=lambda p=p, i=i: [p.sync_turn(f"u{i}-{k}", "r") for k in range(10)])
        for i, p in enumerate(providers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = (tmp_path / "tiered_memory_pending.jsonl").read_text().splitlines()
    assert len(lines) == 40


def test_spooled_turns_stay_with_the_memory_they_were_said_to(server, monkeypatch, tmp_path):
    url, received, state = server
    p = provider(monkeypatch, tmp_path, url)
    state["up"] = False
    p.sync_turn("for alex", "r")
    state["up"] = True
    p._memory = "work"
    p.sync_turn("for work", "r")
    p._memory = "alex"
    p.sync_turn("back", "r")
    sent = [(path.split("/")[3], [t["user"] for t in body["turns"]]) for path, _, body in received]
    assert sent == [("work", ["for work"]), ("alex", ["for alex", "back"])]
