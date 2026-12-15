"""Pydantic contract of the RAG estimation pipeline (Sessions 9 and 10).

Lives alongside the Session 8 search types in
``app.embedding_pipeline.schemas``; nothing here replaces them. The ``Estimate``
is hours-based (engineer-days) with mandatory citations — distinct from, and
coexisting with, the Session 4 euro/weeks ``EstimationResult``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Scale = Literal["small", "medium", "large", "unknown"]
Confidence = Literal["high", "medium", "low", "insufficient"]
Relevance = Literal["primary", "supporting", "tangential"]
Impact = Literal["high", "medium", "low"]
SearchMode = Literal["vector", "hybrid"]


class EstimationQuery(BaseModel):
    """Structured brief distilled from a raw meeting transcript.

    A transcript is full of digressions, so we extract only what drives
    retrieval (what to build, with which tech, under which constraints) instead
    of embedding the raw text.
    """

    function: str = Field(description="Functional summary of the project.")
    technologies: list[str] = Field(default_factory=list)
    sector: str | None = None
    scale: Scale = "unknown"
    country: str | None = None
    regulations: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """One chunk returned by the retrieval stage.

    ``id`` is the chunk's DB primary key (cited as a ``source id`` downstream).
    ``sector``/``project_year`` are flattened from the chunk JSONB metadata
    (``client_sector``/``year``). ``budget_id`` is the traceable parent budget,
    used by the Session 10 evaluation to grade precision per budget.
    """

    id: int
    content: str
    sector: str
    project_year: int
    chunk_type: str
    distance: float = Field(description="Cosine distance (lower = more similar).")
    budget_id: str | None = None


class RetrievalResult(BaseModel):
    """Outcome of the retrieval stage."""

    chunks: list[RetrievedChunk]
    low_confidence: bool = Field(
        description="True when nothing was retrieved (soft-fail)."
    )
    candidates_evaluated: int = Field(
        ge=0, description="Chunks matching the structural filters before threshold/limit."
    )


class SourceCitation(BaseModel):
    """A reference from the estimate back to a retrieved chunk."""

    source_id: int = Field(description="DB id of the cited chunk (a RetrievedChunk.id).")
    relevance: Relevance
    used_for: str = Field(description="What this source contributed to the estimate.")


class Assumption(BaseModel):
    """An estimate component NOT backed by any retrieved source."""

    description: str
    impact: Impact
    rationale: str


class TaskItem(BaseModel):
    """One concrete engineering task inside a functional module, in engineer-days."""

    name: str
    description: str | None = Field(default=None, description="One-line scope of the task.")
    engineer_days: int = Field(ge=0)
    sources: list[int] = Field(default_factory=list, description="Chunk ids backing this task.")


class WorkModule(BaseModel):
    """A functional block grouping the concrete tasks needed to deliver it."""

    name: str
    description: str | None = Field(default=None, description="What this block covers.")
    tasks: list[TaskItem] = Field(default_factory=list)


class Estimate(BaseModel):
    """Grounded estimate produced from retrieved historical budgets.

    When the retrieved context is insufficient, ``confidence='insufficient'``
    and the numeric totals stay ``None`` with ``modules`` empty (enforced by
    :func:`app.generation.rag.validation.check_coherence`).
    """

    total_engineer_days: int | None = None
    modules: list[WorkModule] = Field(default_factory=list)
    duration_weeks: int | None = None
    sources: list[SourceCitation] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    confidence: Confidence
    reasoning: str = Field(description="How the estimate was derived from the sources.")
    insufficient_context_explanation: str | None = None


# ---- HTTP request models ---------------------------------------------------
# Named ``RetrievalRequest``/``EstimateRequest`` (not ``SearchRequest``) to avoid
# colliding with the Session 8 ``SearchRequest``.


class RetrievalRequest(BaseModel):
    """Payload for ``POST /v1/retrieval/search`` (threshold + structural filters)."""

    query_text: str = Field(min_length=10, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=30)
    distance_threshold: float = Field(default=0.6, ge=0.0, le=2.0)
    sectors: list[str] | None = None
    project_year_min: int | None = Field(default=None, ge=2010, le=2100)
    project_year_max: int | None = Field(default=None, ge=2010, le=2100)
    chunk_types: list[str] | None = None
    # Session 10 overrides (None = fall back to runtime/settings default). They
    # make the four measured configurations invocable per request.
    search_mode: SearchMode | None = None
    rerank: bool | None = None


class EstimateRequest(BaseModel):
    """Payload for ``POST /v1/estimate/from-transcript``."""

    transcript: str = Field(min_length=100, max_length=50_000)
    idempotency_key: str | None = Field(default=None, max_length=128)
