"""Tests for the Session 7 live chunking strategies (offline: no API calls).

The no-API strategies run for real over the sample. The API-backed ones
(semantic, propositional, contextual_retrieval) get fake clients/splitters so
we test OUR logic: chunk ids, metadata, cost accounting and degradation.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from structlog.testing import capture_logs

from app.embedding_pipeline.base import Chunker, count_tokens
from app.embedding_pipeline.chunker import (
    JSONStructuralChunker,
    render_component_text,
    serialize_budget,
)
from app.embedding_pipeline.schemas import Budget, Chunk
from app.embedding_pipeline.strategies import (
    ContextualRetrievalChunker,
    FixedSizeChunker,
    HierarchicalChunker,
    PropositionalChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceWindowChunker,
)

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "budgets_sample.json"


@pytest.fixture(scope="module")
def budgets() -> list[Budget]:
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return [Budget.model_validate(b) for b in raw]


def _by_id(budgets, budget_id) -> Budget:
    return next(b for b in budgets if b.budget_id == budget_id)


def _assert_valid_chunks(chunks: list[Chunk]) -> None:
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids), "chunk ids must be unique"
    for c in chunks:
        assert c.token_count == count_tokens(c.text)
        assert c.metadata["budget_id"] == c.chunk_id.split("::")[0]


# --- Common interface ---------------------------------------------------------


@pytest.mark.parametrize(
    "chunker",
    [
        JSONStructuralChunker(),
        FixedSizeChunker(),
        RecursiveChunker(),
        SentenceWindowChunker(),
        HierarchicalChunker(),
    ],
    ids=lambda c: c.strategy_name,
)
def test_offline_strategies_share_interface(chunker, budgets):
    assert isinstance(chunker, Chunker)
    with capture_logs() as logs:
        chunks = chunker.chunk(budgets)
    assert chunks
    _assert_valid_chunks(chunks)
    assert chunker.last_extra_cost_usd == 0.0
    done = [e for e in logs if e["event"] == "chunking_done"]
    assert done and done[0]["strategy"] == chunker.strategy_name
    assert done[0]["n_chunks"] == len(chunks)
    assert done[0]["n_input_documents"] == len(budgets)


def test_serialize_budget_never_embeds_client_name(budgets):
    for budget in budgets:
        assert budget.client_metadata.name not in serialize_budget(budget)


# --- fixed_size ---------------------------------------------------------------


def test_fixed_size_splits_obese_component_with_overlap(budgets):
    obese = _by_id(budgets, "BUD-2024-016")
    chunks = FixedSizeChunker().chunk([obese])
    mono = [c for c in chunks if c.metadata["component_id"] == "MONO-001"]
    assert len(mono) > 1
    assert [c.metadata["part"] for c in mono] == list(range(len(mono)))
    assert all(c.token_count <= 512 for c in mono)
    assert mono[0].chunk_id == "BUD-2024-016::MONO-001::p0"


def test_fixed_size_small_component_is_one_part(budgets):
    chunks = FixedSizeChunker().chunk([budgets[0]])
    assert len(chunks) == len(budgets[0].components)


def test_fixed_size_rejects_bad_geometry():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size_tokens=100, overlap_tokens=100)


# --- recursive ----------------------------------------------------------------


def test_recursive_respects_size_and_budget_scope(budgets):
    chunks = RecursiveChunker().chunk(budgets)
    assert all(c.token_count <= 512 for c in chunks)
    assert {c.chunk_id.split("::")[0] for c in chunks} == {b.budget_id for b in budgets}
    # The obese budget is the only one that needs more than one piece.
    assert sum(1 for c in chunks if c.metadata["budget_id"] == "BUD-2024-016") > 1


# --- sentence_window ----------------------------------------------------------


def test_sentence_window_indexes_sentence_and_carries_window(budgets):
    obese = _by_id(budgets, "BUD-2024-016")
    chunks = SentenceWindowChunker(window_size=2).chunk([obese])
    mono = [c for c in chunks if c.metadata["component_id"] == "MONO-001"]
    assert len(mono) > 5
    middle = mono[3]
    assert middle.chunk_id == "BUD-2024-016::MONO-001::s3"
    # Indexed unit (one sentence) != returned unit (±2 sentences).
    assert middle.text in middle.metadata["window_text"]
    assert len(middle.metadata["window_text"]) > len(middle.text)
    for neighbour in mono[1:6]:
        assert neighbour.text in middle.metadata["window_text"]


def test_sentence_window_produces_orphans_on_one_liners(budgets):
    mvp = _by_id(budgets, "BUD-2024-017")
    chunks = SentenceWindowChunker().chunk([mvp])
    assert all(c.token_count < 20 for c in chunks)


# --- hierarchical -------------------------------------------------------------


def test_hierarchical_has_parent_and_children(budgets):
    budget = budgets[0]
    chunks = HierarchicalChunker().chunk([budget])
    parent, *children = chunks
    assert parent.chunk_id == f"{budget.budget_id}::parent"
    assert parent.metadata["level"] == "parent"
    assert parent.text == serialize_budget(budget)
    assert len(children) == len(budget.components)
    for child in children:
        assert child.metadata["level"] == "child"
        assert child.metadata["parent_chunk_id"] == parent.chunk_id


# --- semantic (fake splitter) -------------------------------------------------


class _HalfSplitter:
    def split_text(self, text: str) -> list[str]:
        mid = len(text) // 2
        return [text[:mid], text[mid:], "   "]  # blank piece must be dropped


def test_semantic_requires_key_without_injected_splitter():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        SemanticChunker(api_key=None)


def test_semantic_chunks_and_reports_ingestion_cost(budgets):
    chunker = SemanticChunker(api_key=None, splitter=_HalfSplitter())
    chunks = chunker.chunk(budgets[:2])
    assert [c.chunk_id for c in chunks[:2]] == [
        f"{budgets[0].budget_id}::sem0",
        f"{budgets[0].budget_id}::sem1",
    ]
    assert len(chunks) == 4
    assert chunker.last_extra_api_calls == 2
    expected_tokens = sum(count_tokens(serialize_budget(b)) for b in budgets[:2])
    assert chunker.last_extra_cost_usd == pytest.approx(expected_tokens / 1_000_000 * 0.02)


# --- propositional (fake OpenAI client) ---------------------------------------


class _FakeCompletions:
    def __init__(self, contents: list[str] | None = None, error: Exception | None = None):
        self.contents = list(contents or [])
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        content = self.contents.pop(0) if self.contents else '{"propositions": []}'
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0),
        )


def _fake_openai(completions: _FakeCompletions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_propositional_one_chunk_per_proposition(budgets):
    budget = budgets[0].model_copy(deep=True)
    budget.components = budget.components[:1]
    budget.total_estimated_hours = budget.components[0].estimated_hours
    completions = _FakeCompletions(['{"propositions": ["Fact one.", " ", "Fact two."]}'])
    chunker = PropositionalChunker(client=_fake_openai(completions), model="gpt-4o-mini")

    chunks = chunker.chunk([budget])

    cid = f"{budget.budget_id}::{budget.components[0].component_id}"
    assert [c.chunk_id for c in chunks] == [f"{cid}::prop0", f"{cid}::prop1"]
    assert [c.text for c in chunks] == ["Fact one.", "Fact two."]
    assert completions.calls[0]["model"] == "gpt-4o-mini"
    assert completions.calls[0]["response_format"]["type"] == "json_schema"
    assert chunker.last_extra_api_calls == 1
    assert chunker.last_extra_cost_usd == pytest.approx(0.15)  # 1M input tokens


@pytest.mark.parametrize(
    "completions",
    [_FakeCompletions(error=RuntimeError("boom")), _FakeCompletions(["not json"])],
    ids=["api_error", "invalid_payload"],
)
def test_propositional_degrades_to_whole_component(budgets, completions):
    budget = budgets[0]
    chunks = PropositionalChunker(client=_fake_openai(completions)).chunk([budget])
    assert len(chunks) == len(budget.components)
    assert chunks[0].text == render_component_text(budget, budget.components[0])


# --- contextual_retrieval (fake Anthropic client) -----------------------------


class _FakeMessages:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=[SimpleNamespace(text="  Situating context.  ")],
            usage=SimpleNamespace(
                input_tokens=0,
                output_tokens=0,
                cache_creation_input_tokens=1_000_000,
                cache_read_input_tokens=0,
            ),
        )


def test_contextual_retrieval_prepends_context_and_caches_parent(budgets):
    budget = budgets[0]
    messages = _FakeMessages()
    chunker = ContextualRetrievalChunker(client=SimpleNamespace(messages=messages))

    chunks = chunker.chunk([budget])

    assert len(chunks) == len(budget.components) == len(messages.calls)
    first = chunks[0]
    assert first.chunk_id == f"{budget.budget_id}::{budget.components[0].component_id}"
    assert first.text.startswith("Situating context.\n\n[Project: ")
    assert first.metadata["generated_context"] == "Situating context."
    system = messages.calls[0]["system"][0]
    assert system["cache_control"] == {"type": "ephemeral"}
    assert serialize_budget(budget) in system["text"]
    assert chunker.last_extra_cost_usd == pytest.approx(3.75 * len(budget.components))


def test_contextual_retrieval_degrades_without_context(budgets):
    budget = budgets[0]
    chunker = ContextualRetrievalChunker(
        client=SimpleNamespace(messages=_FakeMessages(error=RuntimeError("down")))
    )
    chunks = chunker.chunk([budget])
    assert chunks[0].text == render_component_text(budget, budget.components[0])
    assert chunker.last_extra_cost_usd == 0.0
