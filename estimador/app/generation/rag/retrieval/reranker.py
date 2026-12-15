"""Cross-encoder reranker wrapper (Session 10).

Bi-encoders (the embedding retriever) encode query and document SEPARATELY, so
"relevance" is the cosine of two vectors that never saw each other — fast, but
blind to fine-grained relevance ("payments" in a fintech gateway vs. in an
e-commerce marketplace payout). A cross-encoder feeds the ``(query, document)``
PAIR through the model together and outputs one relevance score. Far more
accurate, far too slow for the whole corpus — hence recall-then-rerank: the
vector/lexical branches recall a wide candidate set cheaply, the cross-encoder
rescores only those.

This module is the wrapper (model loading + pair scoring). The recall width and
the final cut live in ``pipeline.retrieve``.

The model (``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``) is multilingual and
small enough for CPU. It loads LAZILY on first use: importing this module must
stay cheap (tests, app startup) and must not need torch until something reranks.
"""

from __future__ import annotations

import threading
import time

import structlog

from app.config import get_settings

log = structlog.get_logger()


class CrossEncoderReranker:
    """Lazily-loaded cross-encoder that rescores ``(query, document)`` pairs.

    Loading is guarded by a lock so two concurrent first reranks do not trigger
    two parallel downloads/loads.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None  # sentence_transformers.CrossEncoder, loaded on demand
        self._load_lock = threading.Lock()

    @classmethod
    def from_settings(cls) -> "CrossEncoderReranker":
        return cls(get_settings().RERANKER_MODEL)

    @property
    def model_name(self) -> str:
        return self._model_name

    def load(self) -> None:
        """Force-load the model now (verify script and eval warm-up)."""
        self._ensure_loaded()

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:  # another thread won the race
                return self._model
            # Imported here, not at module top: keeps app startup and unit tests
            # free of torch until a rerank truly happens.
            from sentence_transformers import CrossEncoder

            started = time.perf_counter()
            self._model = CrossEncoder(self._model_name)
            log.info(
                "reranker_loaded",
                model=self._model_name,
                load_ms=int((time.perf_counter() - started) * 1000),
            )
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Relevance of ``query`` against each document (higher = better), in input order."""
        if not documents:
            return []
        model = self._ensure_loaded()
        pairs = [(query, document) for document in documents]
        started = time.perf_counter()
        scores = model.predict(pairs)
        log.info(
            "reranker_scored",
            model=self._model_name,
            pairs=len(pairs),
            score_ms=int((time.perf_counter() - started) * 1000),
        )
        return [float(score) for score in scores]

    def rerank(
        self,
        query: str,
        candidates: list,
        *,
        top_n: int,
        text_of=lambda candidate: candidate.content,
    ) -> list:
        """Reorder ``candidates`` by cross-encoder score and keep the top ``top_n``.

        ``text_of`` extracts the document text (default: ``.content``), so this
        works for ORM rows, schema objects or dicts. Equal scores keep their
        recall order (Python's sort is stable).
        """
        if not candidates:
            return []
        scores = self.score(query, [text_of(candidate) for candidate in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        return [candidate for candidate, _score in ranked[:top_n]]
