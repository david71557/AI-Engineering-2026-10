"""Propositional chunker.

An LLM decomposes each component into self-contained atomic propositions; each
proposition becomes its own chunk. Precise and great for fact-level retrieval,
but expensive: one LLM call per component. We capture token usage and report the
extra cost.

Requires an OpenAI key. estimator7 uses Instructor here; in this project
Instructor cannot be installed next to ``openai>=3`` (see
``app/services/llm_wrapper.py``), so the typed response is obtained the same
way the wrapper does it: a JSON-schema ``response_format`` validated with
Pydantic. A failed call or an invalid payload degrades to "one chunk per
component" instead of dropping content.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from pydantic import BaseModel, Field, ValidationError

from app.embedding_pipeline.base import Chunker, count_tokens, emit_chunking_done
from app.embedding_pipeline.chunker import component_metadata, render_component_text
from app.embedding_pipeline.schemas import Budget, Chunk

log = structlog.get_logger()

# gpt-4o-mini pricing (input/output, USD per 1M tokens). CHANGES OVER TIME.
GPT4O_MINI_INPUT_PER_MILLION_USD = 0.15
GPT4O_MINI_OUTPUT_PER_MILLION_USD = 0.60

SYSTEM_PROMPT = (
    "Decompose the following content into clear, simple, self-contained "
    "propositions. Each proposition must:\n"
    "1. Express a single atomic fact.\n"
    "2. Be understandable on its own, without the surrounding text.\n"
    "3. Resolve pronouns and references to the explicit entity they refer to "
    "(e.g. replace 'it' with the component name).\n"
    'Return a JSON object: {"propositions": ["...", "..."]}.'
)


class Propositions(BaseModel):
    propositions: list[str] = Field(default_factory=list)


_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "Propositions",
        "schema": Propositions.model_json_schema(),
        "strict": False,
    },
}


class PropositionalChunker(Chunker):
    strategy_name = "propositional"

    def __init__(self, client: Any, model: str = "gpt-4o-mini") -> None:
        self._client = client
        self._model = model

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        calls = 0
        cost = 0.0
        for budget in budgets:
            for component in budget.components:
                text = render_component_text(budget, component)
                props, call_cost = self._decompose(text)
                calls += 1
                cost += call_cost
                if not props:
                    # Fallback: keep the component as a single chunk so a failed
                    # decomposition never drops content silently.
                    props = [text]
                for j, prop in enumerate(props):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{budget.budget_id}::{component.component_id}::prop{j}",
                            text=prop,
                            metadata={**component_metadata(budget, component), "proposition": j},
                            token_count=count_tokens(prop),
                        )
                    )
        self.last_extra_api_calls = calls
        self.last_extra_cost_usd = cost
        emit_chunking_done(
            strategy=self.strategy_name,
            chunks=chunks,
            n_input_documents=len(budgets),
            extra_api_calls=calls,
            extra_cost_usd=cost,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        return chunks

    def _decompose(self, text: str) -> tuple[list[str], float]:
        """Return (propositions, cost_usd). Logs and degrades on any API error."""
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                response_format=_RESPONSE_FORMAT,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "propositional_call_failed", error_type=type(exc).__name__, error=str(exc)[:200]
            )
            return [], 0.0

        usage = completion.usage
        cost = (
            (getattr(usage, "prompt_tokens", 0) or 0) / 1_000_000 * GPT4O_MINI_INPUT_PER_MILLION_USD
            + (getattr(usage, "completion_tokens", 0) or 0)
            / 1_000_000
            * GPT4O_MINI_OUTPUT_PER_MILLION_USD
        )
        content = completion.choices[0].message.content or ""
        try:
            parsed = Propositions.model_validate_json(content)
        except ValidationError as exc:
            log.warning("propositional_invalid_payload", error=str(exc)[:200])
            return [], cost
        return [p.strip() for p in parsed.propositions if p.strip()], cost
