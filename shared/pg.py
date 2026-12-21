"""Connection handling shared by the AlloyDB stores: PgStore for the read/write stores
(Retain, Reflect), PgReader for the read-only ones (Recall, the reranker)."""

import threading
from contextlib import contextmanager

from psycopg2.extras import RealDictCursor


class PgStore:
    """Owns one connection from `conn_factory`, opened on first use and reopened after a drop."""

    def __init__(self, conn_factory):
        self.conn_factory = conn_factory
        self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @contextmanager
    def _transaction(self):
        """A dict-row cursor; commits on success, rolls back (and drops a dead connection) on
        any error."""
        conn = self._connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            if getattr(conn, "closed", False):
                conn.close()
                self._conn = None
            raise

    def _connection(self):
        if self._conn is None or getattr(self._conn, "closed", False):
            self._conn = self.conn_factory()
        return self._conn


class PgReader:
    """Read-only access over one reused connection, safe across threads (one lock).

    A read on a connection that dropped is retried once on a new one; other errors roll back
    and raise. Subclasses prepare each new connection in `_configure`.
    """

    def __init__(self, conn_factory):
        self.conn_factory = conn_factory
        self._conn = None
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _configure(self, conn) -> None:
        """Session settings for a newly opened connection; none by default."""

    def _connection(self):
        if self._conn is None or self._conn.closed:
            conn = self.conn_factory()
            self._configure(conn)
            self._conn = conn
        return self._conn

    def _fetch(self, sql: str, params) -> list[tuple]:
        with self._lock:
            for attempt in range(2):
                conn = self._connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(sql, params)
                        rows = cur.fetchall()
                    conn.commit()
                    return rows
                except Exception:
                    if conn.closed:
                        # Connection dropped: reads are safe to retry once on a new one.
                        self._conn = None
                        if attempt == 0:
                            continue
                    else:
                        conn.rollback()
                    raise
        raise AssertionError("unreachable")
