"""Tests for the chunking comparator, similarity helpers and POST /embeddings/compare."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.dependencies import ALL_STRATEGIES, build_chunkers, get_embedder
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.comparison import ChunkingComparator
from app.embedding_pipeline.schemas import Budget, EmbeddedChunk
from app.embedding_pipeline.similarity import cosine_similarity, percentile
from app.embedding_pipeline.strategies import HierarchicalChunker, SentenceWindowChunker
from app.main import app

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "budgets_sample.json"
URL = "/embeddings/compare"


@pytest.fixture(scope="module")
def raw_sample() -> list[dict]:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def budgets(raw_sample) -> list[Budget]:
    return [Budget.model_validate(b) for b in raw_sample]


class KeywordEmbedder:
    """Deterministic 'embedding': one dimension per keyword (bag of words)."""

    KEYWORDS = ("oauth", "payment", "inventory", "dashboard", "gdpr", "ledger")

    def __init__(self) -> None:
        self.embed_many_calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [float(low.count(k)) for k in self.KEYWORDS] + [0.01]

    def embed_one(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_many(self, chunks):
        self.embed_many_calls += 1
        return [EmbeddedChunk(**c.model_dump(), embedding=self._vec(c.text)) for c in chunks]


class CountingChunker(JSONStructuralChunker):
    calls = 0

    def chunk(self, budgets):
        type(self).calls += 1
        return super().chunk(budgets)


# --- similarity -----------------------------------------------------------------


def test_cosine_similarity_basics():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    assert cosine_similarity([1, 1], [2, 2]) == pytest.approx(1.0)  # scale-invariant
    with pytest.raises(ValueError):
        cosine_similarity([1, 0], [1, 0, 0])


def test_percentile_interpolates():
    assert percentile([], 50) == 0.0
    assert percentile([7], 95) == 7.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([10, 0, 5], 100) == 10.0
    assert math.isclose(percentile([0, 10], 95), 9.5)


# --- comparator -----------------------------------------------------------------


def test_stats_flag_orphans_and_obese(budgets):
    comparator = ChunkingComparator(
        [JSONStructuralChunker(), SentenceWindowChunker()], KeywordEmbedder()
    )
    stats = comparator.compute_stats(budgets)

    structural = stats["structural"]
    assert structural.n_chunks == 60
    assert structural.n_obese_chunks == 1  # BUD-2024-016::MONO-001
    assert structural.token_distribution.max > 800
    assert structural.ingestion_cost_usd == 0.0

    sentence = stats["sentence_window"]
    assert sentence.n_chunks > structural.n_chunks
    assert sentence.n_orphan_chunks > 0  # the one-line MVP tickets


def test_chunking_is_memoized_between_stats_and_queries(budgets):
    CountingChunker.calls = 0
    comparator = ChunkingComparator([CountingChunker()], KeywordEmbedder())
    comparator.compute_stats(budgets)
    comparator.run_queries(budgets, ["oauth"], top_k=2)
    assert CountingChunker.calls == 1


def test_run_queries_ranks_by_cosine(budgets):
    comparator = ChunkingComparator(
        [JSONStructuralChunker(), HierarchicalChunker()], KeywordEmbedder()
    )
    results = comparator.run_queries(budgets, ["OAuth login", "payment gateway"], top_k=3)

    assert set(results) == {"structural", "hierarchical"}
    oauth = results["structural"][0]
    assert oauth.query == "OAuth login"
    assert len(oauth.top_k) == 3
    assert oauth.top_k[0].chunk_id == "BUD-2024-001::AUTH-001"
    cosines = [t.cosine for t in oauth.top_k]
    assert cosines == sorted(cosines, reverse=True)
    assert len(oauth.top_k[0].text_preview) <= 160


def test_run_queries_without_queries_is_empty(budgets):
    embedder = KeywordEmbedder()
    comparator = ChunkingComparator([JSONStructuralChunker()], embedder)
    assert comparator.run_queries(budgets, [], top_k=3) == {}
    assert embedder.embed_many_calls == 0


# --- registry -------------------------------------------------------------------


def test_registry_lists_eight_strategies_in_canonical_order():
    assert ALL_STRATEGIES == [
        "structural",
        "fixed_size",
        "recursive",
        "sentence_window",
        "semantic",
        "propositional",
        "contextual_retrieval",
        "hierarchical",
    ]


def test_build_chunkers_unknown_strategy():
    with pytest.raises(KeyError):
        build_chunkers(["structural", "nope"])


# --- HTTP -----------------------------------------------------------------------


@pytest.fixture
def client_with():
    def _make(embedder):
        app.dependency_overrides[get_embedder] = lambda: embedder
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def test_compare_200_offline_strategies(client_with, raw_sample):
    response = client_with(KeywordEmbedder()).post(
        URL,
        json={
            "budgets": raw_sample,
            "queries": ["OAuth login"],
            "strategies": ["structural", "fixed_size", "hierarchical"],
            "top_k": 2,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert list(body["stats_per_strategy"]) == ["structural", "fixed_size", "hierarchical"]
    assert body["stats_per_strategy"]["structural"]["n_chunks"] == 60
    top = body["queries_per_strategy"]["structural"][0]["top_k"]
    assert len(top) == 2 and top[0]["chunk_id"] == "BUD-2024-001::AUTH-001"


def test_compare_400_unknown_strategy(client_with, raw_sample):
    response = client_with(KeywordEmbedder()).post(
        URL, json={"budgets": raw_sample[:1], "strategies": ["bogus"]}
    )
    assert response.status_code == 400
    assert "bogus" in response.json()["detail"]


def test_compare_500_when_embedder_unavailable(client_with, raw_sample):
    response = client_with(None).post(URL, json={"budgets": raw_sample[:1]})
    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}


def test_compare_422_on_invalid_top_k(client_with, raw_sample):
    response = client_with(KeywordEmbedder()).post(
        URL, json={"budgets": raw_sample[:1], "top_k": 0}
    )
    assert response.status_code == 422
