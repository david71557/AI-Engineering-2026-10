"""Exception hierarchy for the RAG estimation pipeline (Session 9).

Each stage raises a specific subclass so the API layer can map failures to the
right HTTP status and log a meaningful ``error_type``.
"""

from __future__ import annotations


class RagError(Exception):
    """Base class for every error raised inside the RAG pipeline."""


class ReformulationError(RagError):
    """Query understanding failed even after the simple-rewrite fallback."""


class RetrievalError(RagError):
    """The vector store could not be queried (DB/connection failure)."""


class GenerationError(RagError):
    """The LLM generation step failed irrecoverably."""


class MalformedEstimateError(RagError):
    """The estimate violates the insufficient-context coherence rule even after
    one repair attempt."""
