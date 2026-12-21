"""Cross-encoder reranking inside AlloyDB with ai.rank()."""

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from shared.pg import PgReader


class AlloyDBReranker(PgReader):
    """Scores texts against a query with AlloyDB's ai.rank(); one call per sub-query.

    Reuses one connection (get_db_connection shells out to gcloud for a token, too slow per
    call) and reconnects once if it drops. Rows ai.rank() does not return score 0.

    Signature, model ID and the 1-based `index` follow the AlloyDB docs; not yet run live. It
    needs the Discovery Engine API and is a preview function. The ranking API takes at most 200
    unique records per call, which RecallConfig.rerank_pool stays under.
    """

    def __init__(
        self,
        conn_factory,
        *,
        model_id: str = "semantic-ranker-default-003",
        timeout_seconds: float | None = None,
        pause_seconds: float = 30,
    ):
        """With `timeout_seconds` a call that takes longer fails, and after any failure calls
        fail at once for `pause_seconds`, for callers that can go on without a ranking."""
        super().__init__(conn_factory)
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self.pause_seconds = pause_seconds
        self._paused_until = 0.0
        self._worker = ThreadPoolExecutor(1, "ai-rank") if timeout_seconds is not None else None

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        # ai.rank() takes unique strings; repeated texts (common in chat) share one score.
        keys = [text if text.strip() else " " for text in texts]
        documents = list(dict.fromkeys(keys))
        if time.monotonic() < self._paused_until:
            raise RuntimeError("ai.rank failed a moment ago; not retried yet")
        sql = (
            "SELECT index, score FROM ai.rank("
            "model_id => %s, search_string => %s, documents => %s::text[]);"
        )
        params = (self.model_id, query, documents)
        if self._worker is None:
            rows = self._fetch(sql, params)
        else:
            # Postgres' statement_timeout does not interrupt ai.rank: a starting ranker blocks
            # for 30 s. So wait here instead, and leave the call to end on its own thread.
            call = self._worker.submit(self._fetch, sql, params)
            try:
                rows = call.result(self.timeout_seconds)
            except Exception as error:
                call.cancel()
                self._paused_until = time.monotonic() + self.pause_seconds
                raise RuntimeError(f"ai.rank failed: {error or type(error).__name__}") from error
        by_text = {documents[int(index) - 1]: float(score) for index, score in rows}  # 1-based
        return [by_text.get(key, 0.0) for key in keys]

    def _configure(self, conn) -> None:
        with conn.cursor() as cur:
            cur.execute("SET google_ml_integration.enable_preview_ai_functions = true;")
        conn.commit()
