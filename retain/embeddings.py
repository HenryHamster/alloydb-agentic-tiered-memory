"""Fact and observation embeddings for the schema's 768-dimensional vectors."""

import math
from collections.abc import Callable, Sequence

from shared.llm import RETRY_ATTEMPTS, call_with_retry

Embedder = Callable[[Sequence[str]], list[list[float]]]
EMBEDDING_DIMENSIONS = 768


class GeminiEmbedder:
    """Call text-embedding-005 in bounded batches and validate each returned vector."""

    def __init__(
        self,
        client,
        *,
        model: str = "text-embedding-005",
        batch_size: int = 100,
        attempts: int = RETRY_ATTEMPTS,
    ):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.client = client
        self.model = model
        self.batch_size = batch_size
        self.attempts = attempts

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        texts = tuple(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty strings")
        vectors = []
        for batch in _batches(texts, self.batch_size):
            response = call_with_retry(
                lambda batch=batch: self.client.models.embed_content(
                    model=self.model, contents=list(batch)
                ),
                self.attempts,
            )
            embeddings = getattr(response, "embeddings", None)
            if not isinstance(embeddings, (list, tuple)) or len(embeddings) != len(batch):
                raise ValueError("Gemini must return one embedding per input")
            vectors.extend(_validate_vector(getattr(item, "values", None)) for item in embeddings)
        return vectors


def embed_each(embedder: Embedder, texts: Sequence[str]) -> list[tuple[float, ...]]:
    """Exactly one vector per text, as tuples (the records are frozen)."""
    vectors = embedder(texts) if texts else []
    if len(vectors) != len(texts):
        raise ValueError("Embedder must return one vector per input")
    return [tuple(vector) for vector in vectors]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity; 0.0 when either vector is zero."""
    norm = math.sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    return sum(x * y for x, y in zip(left, right, strict=True)) / norm if norm else 0.0


# text-embedding-005 rejects a request over 20,000 input tokens in total; code and logs can run
# near 2 characters per token, so cap each request's characters well below that.
MAX_BATCH_CHARS = 30_000


def _batches(texts, batch_size):
    batch, chars = [], 0
    for text in texts:
        if batch and (len(batch) == batch_size or chars + len(text) > MAX_BATCH_CHARS):
            yield tuple(batch)
            batch, chars = [], 0
        batch.append(text)
        chars += len(text)
    if batch:
        yield tuple(batch)


def _validate_vector(values):
    if not isinstance(values, (list, tuple)) or len(values) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Gemini embeddings must have {EMBEDDING_DIMENSIONS} dimensions")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("Gemini embeddings must contain finite numbers")
    vector = [float(value) for value in values]
    if not any(vector):
        raise ValueError("Gemini embeddings must be nonzero")
    return vector
