"""Offline tests for the Session 8 live-session material (no DB, no OpenAI).

Covers the pieces with real logic: ``OpenAIEmbedder.embed_texts`` (used by the
synthetic-corpus script) and the ``ef_search`` recommendation rule of
``sweep_ef_search_s08.py``. The scripts' DB paths were validated end to end
against Postgres + pgvector (see README, "Sesión 8 en directo").
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from app.embedding_pipeline import embedder as embedder_module
from app.embedding_pipeline.embedder import OpenAIEmbedder

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class FakeEmbeddingsAPI:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def create(self, *, model, input, **_):
        self.calls.append(list(input))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[float(len(text))]) for text in input]
        )


def test_embed_texts_batches_and_preserves_order(monkeypatch):
    monkeypatch.setattr(embedder_module, "BATCH_SIZE", 2)
    api = FakeEmbeddingsAPI()
    vectors = OpenAIEmbedder(client=SimpleNamespace(embeddings=api)).embed_texts(
        ["a", "bb", "ccc", "dddd", "eeeee"]
    )
    assert api.calls == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert vectors == [[1.0], [2.0], [3.0], [4.0], [5.0]]


def test_embed_texts_accepts_non_budget_ids():
    # The point of embed_texts: no strict Chunk schema in the way.
    api = FakeEmbeddingsAPI()
    OpenAIEmbedder(client=SimpleNamespace(embeddings=api)).embed_texts(["synthetic #1"])
    assert api.calls == [["synthetic #1"]]


def test_sweep_recommends_smallest_ef_past_recall_knee():
    from sweep_ef_search_s08 import recommendation_labels

    # Numbers observed in this repo with 3,060 chunks (README).
    results = [(10, 2.0, 0.92), (20, 2.5, 0.92), (40, 2.9, 0.92),
               (80, 3.2, 0.96), (120, 3.1, 0.96), (200, 13.4, 1.0)]
    labels = recommendation_labels(results)
    assert labels[200] == "★ recommended"
    assert labels[40] == "fast / low quality (pgvector default)"
    assert labels[80] == "good"


def test_sweep_flags_diminishing_returns_when_recall_saturates_early():
    from sweep_ef_search_s08 import recommendation_labels

    labels = recommendation_labels([(10, 1.0, 1.0), (40, 2.0, 1.0), (200, 9.0, 1.0)])
    assert labels[10] == "★ recommended"
    assert labels[200] == "diminishing returns"
