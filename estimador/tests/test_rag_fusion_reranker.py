"""Session 10 — pure units: RRF fusion and the cross-encoder wrapper.

The reranker gets a FAKE model injected (``reranker._model``) so no torch
weights are downloaded or loaded: we test ordering/truncation, not the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.generation.rag.retrieval.fusion import reciprocal_rank_fusion
from app.generation.rag.retrieval.reranker import CrossEncoderReranker

# --- RRF ---------------------------------------------------------------------


def test_rrf_rewards_documents_ranked_by_both_branches():
    # id 2 is #2 in vector and #1 in lexical → beats id 1 (#1 in vector only).
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 4]], k=60)
    assert [cid for cid, _ in fused][:2] == [2, 1]


def test_rrf_scores_follow_the_formula():
    fused = dict(reciprocal_rank_fusion([[10, 20], [20]], k=60))
    assert fused[10] == pytest.approx(1 / 60)
    assert fused[20] == pytest.approx(1 / 61 + 1 / 60)


def test_rrf_includes_ids_only_one_branch_found():
    fused = reciprocal_rank_fusion([[1], [99]], k=60)
    assert {cid for cid, _ in fused} == {1, 99}


def test_rrf_ignores_duplicates_within_a_ranking_and_breaks_ties_by_id():
    fused = reciprocal_rank_fusion([[5, 5, 3]], k=60)
    assert dict(fused)[5] == pytest.approx(1 / 60)
    # Equal scores → ascending id.
    assert [cid for cid, _ in reciprocal_rank_fusion([[7], [4]], k=60)] == [4, 7]


def test_rrf_empty_and_invalid_k():
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1]], k=0)


# --- Cross-encoder wrapper ------------------------------------------------------


@dataclass
class _Candidate:
    id: int
    content: str


class _FakeModel:
    def __init__(self, scores_by_text: dict[str, float]) -> None:
        self.scores_by_text = scores_by_text
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return [self.scores_by_text[doc] for _query, doc in pairs]


def _reranker_with(scores: dict[str, float]) -> tuple[CrossEncoderReranker, _FakeModel]:
    reranker = CrossEncoderReranker("fake-model")
    fake = _FakeModel(scores)
    reranker._model = fake  # bypass the lazy load
    return reranker, fake


def test_rerank_orders_by_descending_score():
    candidates = [_Candidate(1, "weak"), _Candidate(2, "strong"), _Candidate(3, "none")]
    reranker, _ = _reranker_with({"weak": 0.4, "strong": 0.9, "none": 0.1})
    assert [c.id for c in reranker.rerank("q", candidates, top_n=3)] == [2, 1, 3]


def test_rerank_truncates_to_top_n():
    candidates = [_Candidate(i, f"doc{i}") for i in range(5)]
    reranker, _ = _reranker_with({f"doc{i}": float(i) for i in range(5)})
    assert [c.id for c in reranker.rerank("q", candidates, top_n=2)] == [4, 3]


def test_rerank_empty_candidates_does_not_score():
    reranker, fake = _reranker_with({})
    assert reranker.rerank("q", [], top_n=5) == []
    assert fake.calls == []


def test_score_builds_query_document_pairs_in_order():
    reranker, fake = _reranker_with({"a": 0.2, "b": 0.5})
    assert reranker.score("my query", ["a", "b"]) == [0.2, 0.5]
    assert fake.calls == [[("my query", "a"), ("my query", "b")]]


def test_rerank_accepts_custom_text_extractor():
    candidates = [{"id": 1, "body": "low"}, {"id": 2, "body": "high"}]
    reranker, _ = _reranker_with({"low": 0.1, "high": 0.8})
    ordered = reranker.rerank("q", candidates, top_n=2, text_of=lambda c: c["body"])
    assert [c["id"] for c in ordered] == [2, 1]


def test_reranker_import_does_not_load_the_model():
    reranker = CrossEncoderReranker("anything")
    assert reranker._model is None
