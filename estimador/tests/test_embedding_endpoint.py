"""HTTP tests for the persisting POST /embeddings/ingest (Session 8).

Postgres and OpenAI are bypassed: ``get_rag_ingest_service`` is overridden with
an in-memory fake that mimics the service contract (response model +
``DuplicateDocumentError``). This exercises the router wiring, the literal 409
shape and the error mapping without infrastructure.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.dependencies import get_rag_ingest_service
from app.embedding_pipeline.ingest_service import DuplicateDocumentError
from app.embedding_pipeline.schemas import IngestResponse
from app.main import app

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "budgets_sample.json"
URL = "/embeddings/ingest"


@pytest.fixture(scope="module")
def sample() -> list[dict]:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture
def payload(sample) -> dict:
    return {
        "source_path": "data/budgets/budget_2024_q1_fintech.json",
        "document_type": "historical_budget",
        "content": copy.deepcopy(sample[0]),
    }


class FakeRagIngestService:
    def __init__(self, *, duplicate_of: int | None = None, error: Exception | None = None):
        self.duplicate_of = duplicate_of
        self.error = error
        self.calls: list[dict] = []

    async def ingest(self, *, source_path, document_type, budget) -> IngestResponse:
        self.calls.append(
            {"source_path": source_path, "document_type": document_type, "budget": budget}
        )
        if self.error:
            raise self.error
        if self.duplicate_of is not None:
            raise DuplicateDocumentError(self.duplicate_of)
        return IngestResponse(
            document_id=42, chunks_created=17, embedding_dimension=1536, ingestion_time_ms=1240
        )


@pytest.fixture
def client_with():
    def _make(service):
        app.dependency_overrides[get_rag_ingest_service] = lambda: service
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def test_ingest_200_returns_ids_and_metrics_only(client_with, payload):
    fake = FakeRagIngestService()
    response = client_with(fake).post(URL, json=payload)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "document_id": 42,
        "chunks_created": 17,
        "embedding_dimension": 1536,
        "ingestion_time_ms": 1240,
    }
    call = fake.calls[0]
    assert call["source_path"] == payload["source_path"]
    assert call["document_type"] == "historical_budget"
    # The router passes the validated Budget through, not the raw dict.
    assert call["budget"].budget_id == payload["content"]["budget_id"]


def test_ingest_409_duplicate_has_literal_top_level_shape(client_with, payload):
    response = client_with(FakeRagIngestService(duplicate_of=42)).post(URL, json=payload)
    assert response.status_code == 409
    assert response.json() == {"detail": "Document already ingested", "document_id": 42}


def test_ingest_422_on_invalid_budget_before_touching_service(client_with, payload):
    payload["content"]["client_metadata"]["sector"] = "retail"
    fake = FakeRagIngestService()
    response = client_with(fake).post(URL, json=payload)
    assert response.status_code == 422
    assert fake.calls == []


@pytest.mark.parametrize("missing", ["source_path", "document_type", "content"])
def test_ingest_422_on_missing_field(client_with, payload, missing):
    payload.pop(missing)
    assert client_with(FakeRagIngestService()).post(URL, json=payload).status_code == 422


def test_ingest_422_on_old_contract(client_with, sample):
    # The Session 7 {"budgets": [...]} body is no longer accepted.
    response = client_with(FakeRagIngestService()).post(URL, json={"budgets": sample[:1]})
    assert response.status_code == 422


def test_ingest_500_generic_message_when_ingest_fails(client_with, payload):
    secret_detail = "Incorrect API key provided: sk-proj-XXXX"
    with capture_logs() as logs:
        response = client_with(
            FakeRagIngestService(error=RuntimeError(secret_detail))
        ).post(URL, json=payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to generate embeddings."}
    assert secret_detail not in response.text  # detail never reaches the client
    failure = next(e for e in logs if e["event"] == "embeddings_ingest_failed")
    assert failure["reason"] == "ingest_error"
    assert failure["error_type"] == "RuntimeError"
    assert secret_detail in failure["error"]  # ...but it is in the logs


def test_ingest_500_when_service_unavailable(client_with, payload):
    with capture_logs() as logs:
        response = client_with(None).post(URL, json=payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}
    assert any(e.get("reason") == "embedder_unavailable" for e in logs)


def test_endpoint_published_in_openapi(client_with):
    spec = client_with(FakeRagIngestService()).get("/openapi.json").json()
    operation = spec["paths"]["/embeddings/ingest"]["post"]
    assert operation["tags"] == ["embeddings"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/IngestRequest"
    )
    assert {"200", "409", "422"} <= set(operation["responses"])
