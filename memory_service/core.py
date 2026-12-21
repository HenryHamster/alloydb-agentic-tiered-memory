"""The memory service without its transport: named memories, a durable turn queue, one retain
worker and recall with agent-supplied query analysis.

A memory is a name. Everything stored in it has Scope.user_id = name, so two clients that name
the same memory share it, and a name nobody used before is a new, empty memory. A memory is also
one Scope project, so everything in it is visible to every client attached to it; to keep two
bodies of knowledge apart, use two memories. The client's `project` (e.g. the repository a
Claude Code session works in) is kept with each turn as metadata.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from retain.models import Scope

logger = logging.getLogger("memory_service")

NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
FIELD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@/-]{0,199}")
MAX_ATTEMPTS = 3  # permanent errors (bad model output, a bug) before a turn is marked failed
RETRY_SECONDS = 120  # wait 2, then 4 minutes after a permanent error
# Transient errors (database or network down, quota, 5xx) back off 1, 2, 4 ... minutes up to an
# hour between tries and only give up after TRANSIENT_GIVE_UP_HOURS since the turn was queued.
TRANSIENT_FIRST_SECONDS = 60
TRANSIENT_MAX_SECONDS = 3600
TRANSIENT_GIVE_UP_HOURS = 48
MAX_TURN_CHARS = 400_000  # stored as sent; Retain caps what it reads
SQL = Path(__file__).resolve().parent.parent / "sql"
# 002 and 003 register a model and trigger embeddings inside AlloyDB; the service embeds itself.
MIGRATIONS = (
    "001_schema.sql",
    "004_retain_schema.sql",
    "005_reflect_schema.sql",
    "006_document_embeddings.sql",
    "007_memory_service.sql",
    "008_memory_service_retries.sql",
)
AUTOCOMMIT = {"006_document_embeddings.sql"}  # CREATE INDEX CONCURRENTLY


class BadRequest(ValueError):
    pass


class NotFound(LookupError):
    pass


def memory_name(name: str) -> str:
    name = (name or "").strip().lower()
    if not NAME.fullmatch(name):
        raise BadRequest(
            "Memory names are 1-63 characters: lowercase letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return name


def field(value: Any, what: str, *, default: str | None = None) -> str | None:
    if value is None or value == "":
        return default
    value = str(value).strip()
    if not FIELD.fullmatch(value):
        raise BadRequest(f"Invalid {what}: use up to 200 letters, digits and . _ : @ / -")
    return value


def clean_text(text: str) -> str:
    """`text` without what Postgres cannot store: NUL characters, and half surrogate pairs (an
    emoji cut in two by a client's length cap)."""
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def migrate(connect: Callable[[], Any]) -> list[str]:
    """Apply the schema files this service needs once each; returns the ones applied now."""
    conn = connect()
    applied_now = []
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS memory_service_migrations "
                "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            cur.execute("SELECT name FROM memory_service_migrations")
            done = {row[0] for row in cur.fetchall()}
        for name in MIGRATIONS:
            if name in done:
                continue
            sql = (SQL / name).read_text()
            conn.autocommit = name in AUTOCOMMIT
            with conn.cursor() as cur:
                if name in AUTOCOMMIT:
                    for statement in _statements(sql):
                        cur.execute(statement)
                else:
                    cur.execute(sql)
                cur.execute("INSERT INTO memory_service_migrations (name) VALUES (%s)", (name,))
            if not conn.autocommit:
                conn.commit()
            applied_now.append(name)
    finally:
        conn.close()
    return applied_now


def _statements(sql: str) -> list[str]:
    lines = [line for line in sql.splitlines() if not line.strip().startswith("--")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


@dataclass
class Turn:
    id: int
    memory: str
    episode_id: str
    client: str
    project: str | None
    session_id: str
    user_text: str
    assistant_text: str
    occurred_at: datetime
    attempts: int
    retries: int = 0


class MemoryService:
    """One process-wide TieredMemory shared by all memories (scope is per call).

    Retain runs on one background worker that drains the Postgres queue, so a client's POST
    returns at once and a restart loses nothing. Recall runs on the request thread under a lock
    (the recall store holds one connection).
    """

    def __init__(
        self,
        connect: Callable[[], Any],
        build: Callable[[], Any],
        *,
        idle_seconds: float = 1800,
        poll_seconds: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.connect = connect
        self._build = build
        self._systems: dict[str, Any] = {}  # "retain" (worker) and "recall" (requests)
        self._recall_lock = threading.Lock()
        self._build_lock = threading.Lock()
        self.idle_seconds = idle_seconds
        self.poll_seconds = poll_seconds
        self.clock = clock
        self._last_turn: dict[Scope, float] = {}
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._worker: threading.Thread | None = None
        self.stats = {"retained": 0, "failed": 0, "observation_runs": 0}

    # -- system lifecycle ----------------------------------------------------------------------

    def system(self, role: str = "retain"):
        """The worker and recall requests each get their own system (own DB connections), so a
        failure on one side never closes the other's connection mid-transaction."""
        with self._build_lock:
            if self._systems.get(role) is None:
                self._systems[role] = self._build()
            return self._systems[role]

    def _reset(self, role: str | None = None):
        """Drop a system (both when role is None) after a connection error; the next call
        reconnects."""
        with self._build_lock:
            roles = [role] if role else list(self._systems)
            dropped = [self._systems.pop(r, None) for r in roles]
        for system in dropped:
            if system is None:
                continue
            for thing in (system, *getattr(system, "_service_clients", ())):
                try:
                    thing.close()
                except Exception:
                    logger.debug("Closing a broken memory system failed", exc_info=True)

    # -- memories ------------------------------------------------------------------------------

    def _query(self, sql, args=(), *, fetch=True):
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, args)
                rows = cur.fetchall() if fetch and cur.description else []
            conn.commit()
            return rows
        finally:
            conn.close()

    def list_memories(self) -> list[dict[str, Any]]:
        rows = self._query(
            """SELECT m.name, m.created_at, m.created_by,
                      count(t.id) FILTER (WHERE t.status = 'done'),
                      count(t.id) FILTER (WHERE t.status = 'pending'),
                      max(t.occurred_at)
               FROM memories m LEFT JOIN memory_turns t ON t.memory = m.name
               GROUP BY m.name ORDER BY m.name"""
        )
        return [
            {
                "name": name,
                "created_at": created.isoformat(),
                "created_by": by,
                "turns_stored": done,
                "turns_pending": pending,
                "last_turn_at": last.isoformat() if last else None,
            }
            for name, created, by, done, pending, last in rows
        ]

    def attach(self, name: str, *, client: str | None = None, create: bool = True) -> dict:
        """Attach to memory `name`, creating it when it is new (unless create=False)."""
        name = memory_name(name)
        client = field(client, "client")
        if create:
            rows = self._query(
                "INSERT INTO memories (name, created_by) VALUES (%s, %s) "
                "ON CONFLICT (name) DO NOTHING RETURNING name",
                (name, client),
            )
            created = bool(rows)
        else:
            created = False
            if not self._exists(name):
                raise NotFound(f"No memory named {name!r}")
        return {"name": name, "created": created}

    def _exists(self, name: str) -> bool:
        return bool(self._query("SELECT 1 FROM memories WHERE name = %s", (name,)))

    # -- retain --------------------------------------------------------------------------------

    def enqueue(
        self,
        name: str,
        turns: list[dict[str, Any]],
        *,
        client: str,
        session_id: str,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Queue conversation turns ({id, user, assistant, at?}) for Retain. A turn id seen before
        in this memory is ignored, so clients can resend safely."""
        name = memory_name(name)
        client = field(client, "client", default="client")
        session_id = field(session_id, "session_id")
        project = field(project, "project")
        if not session_id:
            raise BadRequest("session_id is required")
        if not isinstance(turns, list) or not turns:
            raise BadRequest("turns must be a non-empty list")
        rows = []
        for turn in turns:
            if not isinstance(turn, dict):
                raise BadRequest("each turn is an object with id, user and assistant")
            turn_id = field(turn.get("id"), "turn id")
            user, assistant = turn.get("user"), turn.get("assistant")
            if not turn_id or not isinstance(user, str) or not isinstance(assistant, str):
                raise BadRequest("each turn needs id, user and assistant text")
            if not user.strip() and not assistant.strip():
                continue
            rows.append(
                (
                    name,
                    f"{client}:{turn_id}",
                    client,
                    project,
                    session_id,
                    clean_text(user)[:MAX_TURN_CHARS],
                    clean_text(assistant)[:MAX_TURN_CHARS],
                    _timestamp(turn.get("at")),
                )
            )
        self.attach(name, client=client)
        queued = 0
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                for row in rows:
                    cur.execute(
                        """INSERT INTO memory_turns (memory, episode_id, client, project,
                               session_id, user_text, assistant_text, occurred_at)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (memory, episode_id) DO NOTHING""",
                        row,
                    )
                    queued += cur.rowcount
            conn.commit()
        finally:
            conn.close()
        if queued:
            self._wake.set()
        return {"memory": name, "queued": queued, "duplicates": len(rows) - queued}

    def scope(self, name: str, project: str | None, session_id: str) -> Scope:
        # `project` is metadata only; see the module docstring.
        return Scope(name, name, session_id)

    def _next_turn(self) -> Turn | None:
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT id, memory, episode_id, client, project, session_id, user_text,
                              assistant_text, occurred_at, attempts, retries
                       FROM memory_turns WHERE status = 'pending' AND next_attempt_at <= now()
                       ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED"""
                )
                row = cur.fetchone()
            conn.commit()
        finally:
            conn.close()
        return Turn(*row) if row else None

    def _finish(self, turn: Turn, *, facts=None, error=None, transient=False):
        if error is None:
            sql = "UPDATE memory_turns SET status='done', done_at=now(), facts=%s WHERE id=%s"
            args = (facts, turn.id)
        elif transient:
            # An outage does not use up attempts; back off to an hour and give up only after
            # TRANSIENT_GIVE_UP_HOURS (requeue_failed or a restart brings such turns back).
            delay = min(TRANSIENT_FIRST_SECONDS * 2 ** min(turn.retries, 12), TRANSIENT_MAX_SECONDS)
            sql = (
                "UPDATE memory_turns SET retries=retries+1, error=%s, "
                "status = CASE WHEN queued_at < now() - make_interval(hours => %s) "
                "THEN 'failed' ELSE 'pending' END, "
                "next_attempt_at = now() + make_interval(secs => %s) WHERE id=%s"
            )
            args = (error[:2000], TRANSIENT_GIVE_UP_HOURS, delay, turn.id)
        else:
            status = "failed" if turn.attempts + 1 >= MAX_ATTEMPTS else "pending"
            sql = (
                "UPDATE memory_turns SET status=%s, attempts=attempts+1, error=%s, "
                "next_attempt_at = now() + make_interval(secs => %s) WHERE id=%s"
            )
            args = (status, error[:2000], RETRY_SECONDS * (turn.attempts + 1), turn.id)
        try:
            self._query(sql, args, fetch=False)
        except Exception as db_error:  # the DB itself is down: the turn stays pending
            logger.warning("Could not record the retain result for turn %s (%s)", turn.id, db_error)
            raise

    def requeue_failed(self, name: str | None = None) -> int:
        """Put failed turns (all, or one memory's) back in the queue with fresh attempts."""
        sql = (
            "UPDATE memory_turns SET status='pending', attempts=0, retries=0, "
            "next_attempt_at=now() WHERE status='failed'"
        )
        args: tuple = ()
        if name:
            sql += " AND memory=%s"
            args = (memory_name(name),)
        rows = self._query(sql + " RETURNING id", args)
        if rows:
            self._wake.set()
        return len(rows)

    def retain_one(self) -> bool:
        """Retain the oldest pending turn; False when the queue is empty."""
        turn = self._next_turn()
        if turn is None:
            return False
        scope = self.scope(turn.memory, turn.project, f"{turn.client}:{turn.session_id}")
        try:
            result = self.system().record_turn(
                scope,
                turn.user_text,
                turn.assistant_text,
                timestamp=turn.occurred_at,
                episode_id=f"{turn.memory}:{turn.episode_id}",
            )
        except Exception as error:  # noqa: BLE001 - recorded on the turn and retried
            transient = _is_transient(error)
            logger.warning(
                "Retain failed for turn %s (%s)",
                turn.id,
                "will retry" if transient else "error",
                exc_info=True,
            )
            self.stats["failed"] += 1
            if _is_connection_error(error):
                self._reset("retain")
            self._finish(turn, error=f"{type(error).__name__}: {error}", transient=transient)
            return True
        self.stats["retained"] += 1
        self._last_turn[scope] = self.clock()
        self._finish(turn, facts=getattr(result, "extracted", None))
        return True

    def flush_idle(self, *, force=False) -> int:
        """Build observations for sessions idle for idle_seconds with turns not yet maintained.
        Returns the number of sessions flushed."""
        system = self._systems.get("retain")
        if system is None:
            return 0
        retainer = system.retainer
        now, flushed = self.clock(), 0
        for scope, last in list(self._last_turn.items()):
            if not force and now - last < self.idle_seconds:
                continue
            del self._last_turn[scope]
            if retainer.rounds_since_maintenance(scope) <= 0:
                continue
            try:
                retainer.flush_maintenance(scope)
                self.stats["observation_runs"] += 1
                flushed += 1
            except Exception as error:  # noqa: BLE001
                logger.warning("Idle maintenance failed for %s", scope, exc_info=True)
                if _is_connection_error(error):
                    self._reset("retain")
        return flushed

    def run_worker(self):
        while not self._stop.is_set():
            try:
                if self.retain_one():
                    continue
                self.flush_idle()
            except Exception as error:  # noqa: BLE001 - the worker must survive DB restarts
                logger.warning("Memory worker error", exc_info=True)
                if _is_connection_error(error):
                    self._reset("retain")
                self._stop.wait(5)
            self._wake.wait(self.poll_seconds)
            self._wake.clear()

    def start(self):
        if self._worker is None:
            self._worker = threading.Thread(target=self.run_worker, name="retain", daemon=True)
            self._worker.start()

    def stop(self, timeout=30):
        self._stop.set()
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout)
        self._reset()

    # -- recall --------------------------------------------------------------------------------

    def recall(
        self,
        name: str,
        query: str,
        *,
        queries: list[str] | None = None,
        time_range: str | None = None,
        entities: list[str] | None = None,
        wants_list: bool = False,
        max_tokens: int = 2048,
        project: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        from recall.query import agent_plan

        name = memory_name(name)
        query = clean_text(query).strip() if isinstance(query, str) else ""
        if not query:
            raise BadRequest("query is required")
        if not self._exists(name):
            raise NotFound(f"No memory named {name!r}; attach to it first")
        scope = self.scope(
            name, field(project, "project"), field(session_id, "session_id") or "recall"
        )
        now = datetime.now(timezone.utc)
        plan, warnings = agent_plan(
            query,
            now,
            queries=_strings(queries, "queries"),
            time_range=time_range or None,
            entities=_strings(entities, "entities"),
            wants_list=bool(wants_list),
        )
        try:
            max_tokens = max(256, min(int(max_tokens or 2048), 8192))
        except (TypeError, ValueError):
            raise BadRequest("max_tokens must be a number") from None
        with self._recall_lock:
            try:
                system = self.system("recall")
                context = system.context(
                    scope, query, query_time=now, max_tokens=max_tokens, plan=plan
                )
            except Exception as error:
                if _is_connection_error(error):
                    self._reset("recall")
                raise
        result = context.recall
        if result and system.recaller.reranker is not None:
            ranked = [s.detail.get("reranked") for s in result.trace if s.stage == "rerank"]
            if ranked and not any(ranked):
                warnings.append("the ranking model is unavailable; results are in search order")
        return {
            "memory": name,
            "context": context.format(),
            "memories_found": len(result.items) if result else 0,
            "searched": plan.sub_queries,
            "time_window": plan.window.to_dict() if plan.window else None,
            "warnings": warnings,
        }

    def tool(self, name: str, tool: str, item_id: str, *, project=None):
        """get_episode / get_supporting, bound to the memory's scope."""
        from recall import make_recall_tool_functions

        name = memory_name(name)
        with self._recall_lock:
            recaller = self.system("recall").recaller
            return make_recall_tool_functions(recaller, self.scope(name, project, "recall"))[tool](
                clean_text(item_id)
            )

    def status(self) -> dict[str, Any]:
        rows = self._query("SELECT status, count(*) FROM memory_turns GROUP BY status")
        return {"queue": {status: n for status, n in rows}, **self.stats}


def _strings(values, what) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise BadRequest(f"{what} must be a list of strings")
    return [v for v in (clean_text(v).strip() for v in values) if v][:8]


def _timestamp(value) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise BadRequest(f"Invalid timestamp {value!r}; use ISO 8601") from None
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


TRANSIENT_NAMES = (
    "ServerError", "ServiceUnavailable", "ResourceExhausted", "DeadlineExceeded", "Timeout",
    "Connect", "RemoteProtocolError", "TooManyRequests", "InternalServerError",
)  # fmt: skip


def _is_transient(error: BaseException) -> bool:
    """An outage that may pass by itself (DB or network down, rate limit, 5xx), as opposed to an
    error that will repeat on the same input."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if _is_connection_error(error) or isinstance(error, (ConnectionError, TimeoutError)):
            return True
        if getattr(error, "retryable", False) is True:  # shared.llm.ProviderError
            return True
        # Some SDK errors carry a string `code` next to the numeric `status_code`.
        for code in (getattr(error, "code", None), getattr(error, "status_code", None)):
            if isinstance(code, int) and (code in (408, 429) or code >= 500):
                return True
        if any(part in type(error).__name__ for part in TRANSIENT_NAMES):
            return True
        error = error.__cause__ or error.__context__
    return False


def _is_connection_error(error: BaseException) -> bool:
    try:
        import psycopg2
    except ImportError:  # pragma: no cover
        return False
    return isinstance(error, (psycopg2.OperationalError, psycopg2.InterfaceError))
