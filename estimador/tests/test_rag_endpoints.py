"""Sessions 9-10 — HTTP layer: auth, switch precedence, runtime retrieval config.

Downstream work is stubbed (no OpenAI, no Postgres, no torch). The focus is the
401/200 boundary, key independence, the ``search_mode``/``rerank`` precedence
(request → runtime → .env) and the ``/api/v1/config/retrieval`` endpoints.
"""

from __future__ import annotations

from types import SimpleNamespace

import fakeredis
import pytest
from fastapi.testclient import TestClient

import app.routers.rag_estimate as estimate_router
import app.routers.retrieval as retrieval_router
import app.routers.security as security
from app.config import get_settings
from app.dependencies import get_runtime_retrieval_config
from app.main import app
from app.generation.rag.errors import GenerationError
from app.generation.rag.schemas import Estimate, RetrievalResult
from app.services.runtime_config import RuntimeRetrievalConfig

RET_KEY = "retrieval-secret"
EST_KEY = "estimate-secret"
_SEARCH_BODY = {"query_text": "ecommerce storefront with card checkout"}
_ESTIMATE_BODY = {"transcript": "x" * 200}


@pytest.fixture
def retrieve_calls(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(RETRIEVAL_API_KEY=RET_KEY, ESTIMATE_API_KEY=EST_KEY),
    )

    async def fake_retrieve(**kwargs):
        calls.append(kwargs)
        return RetrievalResult(chunks=[], low_confidence=True, candidates_evaluated=0)

    async def fake_estimate(transcript, idempotency_key=None):
        return Estimate(
            confidence="insufficient", reasoning="stub", insufficient_context_explanation="stub"
        )

    runtime = SimpleNamespace(effective_search_mode=lambda: "vector", effective_rerank=lambda: False)
    monkeypatch.setattr(
        retrieval_router, "get_embedder", lambda: SimpleNamespace(embed_one=lambda t: [0.0] * 1536)
    )
    monkeypatch.setattr(retrieval_router, "get_runtime_retrieval_config", lambda: runtime)
    monkeypatch.setattr(retrieval_router, "retrieve", fake_retrieve)
    monkeypatch.setattr(estimate_router, "estimate_from_transcript", fake_estimate)
    return calls


@pytest.fixture
def client():
    return TestClient(app)


def test_retrieval_requires_its_key(client, retrieve_calls):
    assert client.post("/v1/retrieval/search", json=_SEARCH_BODY).status_code == 401
    r = client.post("/v1/retrieval/search", json=_SEARCH_BODY, headers={"X-API-Key": RET_KEY})
    assert r.status_code == 200
    assert r.json()["low_confidence"] is True
    assert r.headers.get("X-Request-ID")


def test_estimate_requires_its_key(client, retrieve_calls):
    assert client.post("/v1/estimate/from-transcript", json=_ESTIMATE_BODY).status_code == 401
    r = client.post(
        "/v1/estimate/from-transcript", json=_ESTIMATE_BODY, headers={"X-API-Key": EST_KEY}
    )
    assert r.status_code == 200 and r.json()["confidence"] == "insufficient"


def test_keys_are_independent(client, retrieve_calls):
    r1 = client.post(
        "/v1/estimate/from-transcript", json=_ESTIMATE_BODY, headers={"X-API-Key": RET_KEY}
    )
    r2 = client.post("/v1/retrieval/search", json=_SEARCH_BODY, headers={"X-API-Key": EST_KEY})
    assert r1.status_code == 401 and r2.status_code == 401


def test_runtime_defaults_apply_when_request_omits_switches(client, retrieve_calls):
    client.post("/v1/retrieval/search", json=_SEARCH_BODY, headers={"X-API-Key": RET_KEY})
    assert retrieve_calls[-1]["search_mode"] == "vector"
    assert retrieve_calls[-1]["rerank"] is False


def test_request_switches_override_runtime(client, retrieve_calls):
    body = {**_SEARCH_BODY, "search_mode": "hybrid", "rerank": True}
    client.post("/v1/retrieval/search", json=body, headers={"X-API-Key": RET_KEY})
    assert retrieve_calls[-1]["search_mode"] == "hybrid"
    assert retrieve_calls[-1]["rerank"] is True


def test_invalid_search_mode_is_422(client, retrieve_calls):
    body = {**_SEARCH_BODY, "search_mode": "bm25"}
    r = client.post("/v1/retrieval/search", json=body, headers={"X-API-Key": RET_KEY})
    assert r.status_code == 422


def test_pipeline_failure_maps_to_502(client, retrieve_calls, monkeypatch):
    async def boom(transcript, idempotency_key=None):
        raise GenerationError("llm down")

    monkeypatch.setattr(estimate_router, "estimate_from_transcript", boom)
    r = client.post(
        "/v1/estimate/from-transcript", json=_ESTIMATE_BODY, headers={"X-API-Key": EST_KEY}
    )
    assert r.status_code == 502


# --- Runtime retrieval config ---------------------------------------------------


@pytest.fixture
def runtime_store():
    store = RuntimeRetrievalConfig(fakeredis.FakeRedis(decode_responses=True), get_settings())
    app.dependency_overrides[get_runtime_retrieval_config] = lambda: store
    yield store
    app.dependency_overrides.clear()


def test_runtime_retrieval_config_defaults_and_overrides(runtime_store):
    settings = get_settings()
    assert runtime_store.effective_search_mode() == settings.RETRIEVAL_SEARCH_MODE
    assert runtime_store.effective_rerank() is settings.RERANKER_ENABLED

    runtime_store.set_search_mode("hybrid")
    runtime_store.set_rerank(True)
    assert runtime_store.effective_search_mode() == "hybrid"
    assert runtime_store.effective_rerank() is True

    runtime_store.set_search_mode(None)
    assert runtime_store.effective_search_mode() == settings.RETRIEVAL_SEARCH_MODE
    with pytest.raises(ValueError):
        runtime_store.set_search_mode("bm25")


def test_config_retrieval_endpoints(client, runtime_store):
    r = client.get("/api/v1/config/retrieval")
    assert r.status_code == 200
    assert r.json()["retrieval"]["RETRIEVAL_SEARCH_MODE"]["overridden"] is False

    r = client.put("/api/v1/config/retrieval", json={"search_mode": "hybrid", "rerank": True})
    body = r.json()["retrieval"]
    assert body["RETRIEVAL_SEARCH_MODE"] == {
        "effective": "hybrid",
        "default": get_settings().RETRIEVAL_SEARCH_MODE,
        "overridden": True,
    }
    assert body["RERANKER_ENABLED"]["effective"] is True

    # Explicit null resets; absent key is left untouched.
    r = client.put("/api/v1/config/retrieval", json={"search_mode": None})
    body = r.json()["retrieval"]
    assert body["RETRIEVAL_SEARCH_MODE"]["overridden"] is False
    assert body["RERANKER_ENABLED"]["overridden"] is True

    assert client.put("/api/v1/config/retrieval", json={"search_mode": "x"}).status_code == 422
