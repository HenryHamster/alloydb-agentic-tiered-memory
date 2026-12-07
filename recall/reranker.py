"""Cross-encoder reranking inside AlloyDB with ai.rank()."""

from collections.abc import Sequence

from shared.pg import PgReader


class AlloyDBReranker(PgReader):
    """Scores texts against a query with AlloyDB's ai.rank(); one call per sub-query.

    Reuses one connection (get_db_connection shells out to gcloud for a token, too slow per
    call) and reconnects once if it drops. Rows ai.rank() does not return score 0.

    Signature, model ID and the 1-based `index` follow the AlloyDB docs; not yet run live. It
    needs the Discovery Engine API and is a preview function. The ranking API takes at most 200
    unique records per call, which RecallConfig.rerank_pool stays under.
    """

    def __init__(self, conn_factory, *, model_id: str = "semantic-ranker-default-003"):
        super().__init__(conn_factory)
        self.model_id = model_id

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        # ai.rank() takes unique strings; repeated texts (common in chat) share one score.
        keys = [text if text.strip() else " " for text in texts]
        documents = list(dict.fromkeys(keys))
        rows = self._fetch(
            "SELECT index, score FROM ai.rank("
            "model_id => %s, search_string => %s, documents => %s::text[]);",
            (self.model_id, query, documents),
        )
        by_text = {documents[int(index) - 1]: float(score) for index, score in rows}  # 1-based
        return [by_text.get(key, 0.0) for key in keys]

    def _configure(self, conn) -> None:
        with conn.cursor() as cur:
            cur.execute("SET google_ml_integration.enable_preview_ai_functions = true;")
        conn.commit()
