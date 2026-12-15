"""Session 9 — orchestrator flow + pure pipeline stages.

Every external component is mocked: we validate the wiring (which stage runs,
in what order, soft-fail short-circuit, idempotency, citation retry) and the
pure helpers (context assembly, token budget, validation, search text).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import app.dependencies as deps
from app.generation.rag import estimator as orch
from app.generation.rag.context_assembler import build_context_block, truncate_to_token_budget
from app.generation.rag.idempotency import IdempotencyStore
from app.generation.rag.query_reformulator import compose_search_text
from app.generation.rag.schemas import (
    Estimate,
    EstimationQuery,
    RetrievalResult,
    RetrievedChunk,
    SourceCitation,
    TaskItem,
    WorkModule,
)
from app.generation.rag.validation import check_coherence, validate_citations

_SETTINGS = SimpleNamespace(
    REFORMULATION_MODEL="gpt-5-mini",
    GENERATION_MODEL="gpt-5",
    GENERATION_REASONING_EFFORT="high",
    GENERATION_MAX_TOKENS=64_000,
    RETRIEVAL_TOP_K=10,
    RETRIEVAL_DISTANCE_THRESHOLD=0.6,
    MAX_CONTEXT_TOKENS=100_000,
    RETRIEVAL_RECALL_TOP_K=50,
    RERANK_TOP_N=5,
    RRF_K=60,
)


class _CharEncoder:
    def encode(self, text: str) -> list[str]:
        return list(text)


def _chunk(chunk_id: int, content: str = "Component: Checkout\nEstimated hours: 140"):
    return RetrievedChunk(
        id=chunk_id,
        content=content,
        sector="ecommerce",
        project_year=2024,
        chunk_type="budget_component",
        distance=0.42,
    )


def _estimate(source_id: int = 1, confidence: str = "high") -> Estimate:
    return Estimate(
        total_engineer_days=18,
        duration_weeks=4,
        modules=[
            WorkModule(
                name="Checkout",
                tasks=[TaskItem(name="Cart & payment", engineer_days=18, sources=[source_id])],
            )
        ],
        sources=[SourceCitation(source_id=source_id, relevance="primary", used_for="checkout")],
        confidence=confidence,
        reasoning="Grounded in BUD-2024-005.",
    )


@pytest.fixture
def wire(monkeypatch):
    calls = {"reformulate": 0, "retrieve": 0, "generate": 0, "embed": 0}
    captured: dict = {}
    store = IdempotencyStore(redis_client=None)

    def _wire(*, retrieval, estimates, search_mode="hybrid", rerank=True):
        queue = list(estimates)

        async def fake_reformulate(transcript):
            calls["reformulate"] += 1
            return EstimationQuery(function="ecommerce storefront", sector="Ecommerce")

        async def fake_retrieve(**kwargs):
            calls["retrieve"] += 1
            captured.update(kwargs)
            return retrieval

        async def fake_generate(context_block, structured_query, *, feedback=None):
            calls["generate"] += 1
            captured.setdefault("feedbacks", []).append(feedback)
            return queue.pop(0)

        def fake_embed(text):
            calls["embed"] += 1
            return [0.0] * 1536

        runtime = SimpleNamespace(
            effective_search_mode=lambda: search_mode, effective_rerank=lambda: rerank
        )
        monkeypatch.setattr(orch, "get_settings", lambda: _SETTINGS)
        monkeypatch.setattr(orch, "reformulate_query", fake_reformulate)
        monkeypatch.setattr(orch, "retrieve", fake_retrieve)
        monkeypatch.setattr(orch, "_generate", fake_generate)
        monkeypatch.setattr(deps, "get_embedder", lambda: SimpleNamespace(embed_one=fake_embed))
        monkeypatch.setattr(deps, "get_token_encoder", lambda: _CharEncoder())
        monkeypatch.setattr(deps, "get_idempotency_store", lambda: store)
        monkeypatch.setattr(deps, "get_runtime_retrieval_config", lambda: runtime)
        return calls, captured, store

    return _wire


def _run(transcript="x" * 200, **kwargs):
    return asyncio.run(orch.estimate_from_transcript(transcript, **kwargs))


def test_happy_path_runs_every_stage_with_runtime_retrieval_switches(wire):
    retrieval = RetrievalResult(chunks=[_chunk(1)], low_confidence=False, candidates_evaluated=5)
    calls, captured, _ = wire(retrieval=retrieval, estimates=[_estimate()])

    result = _run()

    assert result.confidence == "high" and result.total_engineer_days == 18
    assert calls == {"reformulate": 1, "retrieve": 1, "generate": 1, "embed": 1}
    # Session 10 switches flow from the runtime config into retrieve().
    assert captured["search_mode"] == "hybrid" and captured["rerank"] is True
    assert captured["recall_k"] == 50 and captured["rerank_top_n"] == 5
    # The brief's sector is normalised and used as a structural filter.
    assert captured["sectors"] == ["ecommerce"]
    assert captured["query_text"].startswith("ecommerce storefront")


def test_soft_fail_skips_generation(wire):
    retrieval = RetrievalResult(chunks=[], low_confidence=True, candidates_evaluated=7)
    calls, _, _ = wire(retrieval=retrieval, estimates=[])

    result = _run()

    assert result.confidence == "insufficient" and result.total_engineer_days is None
    assert result.insufficient_context_explanation
    assert calls["generate"] == 0


def test_fabricated_citation_triggers_one_corrective_retry(wire):
    retrieval = RetrievalResult(chunks=[_chunk(1)], low_confidence=False, candidates_evaluated=5)
    calls, captured, _ = wire(retrieval=retrieval, estimates=[_estimate(99), _estimate(1)])

    result = _run()

    assert calls["generate"] == 2
    assert "[99]" in captured["feedbacks"][1]
    assert result.confidence == "high"


def test_unrepaired_citations_downgrade_confidence(wire):
    retrieval = RetrievalResult(chunks=[_chunk(1)], low_confidence=False, candidates_evaluated=5)
    _, _, _ = wire(retrieval=retrieval, estimates=[_estimate(99), _estimate(98)])

    assert _run().confidence == "low"


def test_idempotency_hit_short_circuits_the_pipeline(wire):
    retrieval = RetrievalResult(chunks=[_chunk(1)], low_confidence=False, candidates_evaluated=5)
    calls, _, store = wire(retrieval=retrieval, estimates=[_estimate()])

    first = _run(idempotency_key="k1")
    second = _run(idempotency_key="k1")

    assert second == first
    assert store.get("k1") == first
    assert calls == {"reformulate": 1, "retrieve": 1, "generate": 1, "embed": 1}


def test_generate_passes_model_reasoning_effort_and_token_budget(monkeypatch):
    captured: dict = {}

    def fake_complete_structured(**kwargs):
        captured.update(kwargs)
        return _estimate(), {}

    monkeypatch.setattr(orch, "get_settings", lambda: _SETTINGS)
    monkeypatch.setattr(
        deps, "get_llm_wrapper", lambda: SimpleNamespace(complete_structured=fake_complete_structured)
    )

    asyncio.run(orch.generate_estimate('<source id="1">x</source>', EstimationQuery(function="f")))

    assert captured["model_override"] == "gpt-5"
    assert captured["reasoning_effort"] == "high"
    assert captured["max_tokens"] == 64_000
    assert captured["response_model"] is Estimate


# --- Pure stages ------------------------------------------------------------------


def test_context_block_wraps_each_chunk_in_a_citable_source():
    block = build_context_block([_chunk(7), _chunk(8)])
    assert block.count("<source ") == 2 and block.count("</source>") == 2
    assert '<source id="7"' in block and 'sector="ecommerce"' in block


def test_token_budget_keeps_whole_chunks_only():
    chunks = [_chunk(1, "a" * 50), _chunk(2, "b" * 50), _chunk(3, "c" * 50)]
    one = len(build_context_block([chunks[0]]))
    kept = truncate_to_token_budget(chunks, one * 2 + 5, _CharEncoder())
    assert [c.id for c in kept] == [1, 2]


def test_validate_citations_checks_top_level_and_task_sources():
    estimate = _estimate(1)
    estimate.modules[0].tasks.append(TaskItem(name="extra", engineer_days=0, sources=[42]))
    assert validate_citations(estimate, [_chunk(1)]) == [42]
    assert validate_citations(_estimate(1), [_chunk(1)]) == []


def test_coherence_rule_for_insufficient_estimates():
    ok = Estimate(confidence="insufficient", reasoning="r", insufficient_context_explanation="e")
    bad = Estimate(
        confidence="insufficient", reasoning="r", insufficient_context_explanation="e",
        total_engineer_days=5,
    )
    assert check_coherence(ok) and not check_coherence(bad)
    assert check_coherence(_estimate())


def test_compose_search_text_drops_empty_fields():
    query = EstimationQuery(
        function="Mobile banking app",
        technologies=["OAuth2"],
        sector="finance",
        regulations=["PSD2"],
    )
    assert compose_search_text(query) == "Mobile banking app with OAuth2 for finance PSD2-compliant"
    assert compose_search_text(EstimationQuery(function="  x  ")) == "x"


def test_in_memory_idempotency_store_roundtrip():
    store = IdempotencyStore(redis_client=None, ttl=60)
    assert store.get("missing") is None
    store.set("k", _estimate())
    assert store.get("k") == _estimate()
    store.delete("k")
    assert store.get("k") is None
