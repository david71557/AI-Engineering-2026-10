"""HTTP-level tests for ``POST /search`` (Session 8).

``get_semantic_retriever`` is overridden with a fake; no Postgres, no OpenAI.
The k bounds live in ``SearchRequest`` (422 before any I/O) and an empty
corpus is a 200 with an empty result list.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.dependencies import get_semantic_retriever
from app.embedding_pipeline.schemas import SearchHit, SearchResponse
from app.main import app

URL = "/search"


def make_hits() -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=156,
            document_id=12,
            chunk_type="budget_component",
            content="Backend service implementation with JWT-based authentication...",
            distance=0.231,
            metadata={"chunk_id": "BUD-2024-001::AUTH-001", "client_sector": "finance"},
        ),
        SearchHit(
            chunk_id=201,
            document_id=3,
            chunk_type="budget_component",
            content="Payment gateway integration with PSD2 compliance...",
            distance=0.305,
            metadata={"chunk_id": "BUD-2024-003::PAY-002", "client_sector": "finance"},
        ),
    ]


class FakeRetriever:
    def __init__(self, hits: list[SearchHit] | None = None, error: Exception | None = None):
        self.hits = hits if hits is not None else make_hits()
        self.error = error
        self.calls: list[dict] = []

    async def search(self, *, query: str, k: int) -> SearchResponse:
        self.calls.append({"query": query, "k": k})
        if self.error:
            raise self.error
        return SearchResponse(query=query, k=k, search_time_ms=87, results=self.hits[:k])


@pytest.fixture
def client_with():
    def _make(retriever):
        app.dependency_overrides[get_semantic_retriever] = lambda: retriever
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def test_search_returns_ranked_hits_with_full_contract(client_with):
    fake = FakeRetriever()
    query = "REST API with OAuth authentication for fintech sector"
    response = client_with(fake).post(URL, json={"query": query, "k": 5})

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"query", "k", "search_time_ms", "results"}
    assert body["query"] == query and body["k"] == 5 and body["search_time_ms"] == 87
    distances = [hit["distance"] for hit in body["results"]]
    assert distances == sorted(distances)
    assert set(body["results"][0]) == {
        "chunk_id", "document_id", "chunk_type", "content", "distance", "metadata"
    }
    assert fake.calls == [{"query": query, "k": 5}]


def test_search_k_defaults_to_5(client_with):
    fake = FakeRetriever()
    assert client_with(fake).post(URL, json={"query": "anything"}).status_code == 200
    assert fake.calls[0]["k"] == 5


@pytest.mark.parametrize(
    "body",
    [
        {"query": "anything", "k": 0},
        {"query": "anything", "k": -1},
        {"query": "anything", "k": 999},
        {"query": ""},
        {"query": "   "},
        {"k": 5},
        {"query": "anything", "extra": 1},
    ],
)
def test_search_invalid_request_returns_422_before_any_io(client_with, body):
    fake = FakeRetriever()
    assert client_with(fake).post(URL, json=body).status_code == 422
    assert fake.calls == []


def test_search_empty_corpus_returns_200_with_no_results(client_with):
    response = client_with(FakeRetriever(hits=[])).post(URL, json={"query": "anything"})
    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_retriever_unavailable_returns_500(client_with):
    with capture_logs() as logs:
        response = client_with(None).post(URL, json={"query": "anything"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}
    assert any(e.get("reason") == "retriever_unavailable" for e in logs)


def test_search_failure_returns_generic_500(client_with):
    secret = "Incorrect API key provided: sk-proj-XXXX"
    with capture_logs() as logs:
        response = client_with(FakeRetriever(error=RuntimeError(secret))).post(
            URL, json={"query": "anything"}
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to run semantic search."}
    assert secret not in response.text
    failure = next(e for e in logs if e["event"] == "search_failed")
    assert failure["reason"] == "search_error" and secret in failure["error"]


def test_search_published_in_openapi(client_with):
    spec = client_with(FakeRetriever()).get("/openapi.json").json()
    operation = spec["paths"]["/search"]["post"]
    assert operation["tags"] == ["search"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/SearchRequest"
    )
