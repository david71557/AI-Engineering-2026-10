#!/usr/bin/env python3
"""Semantic-search smoke test against the persisted corpus (Session 8).

Takes over ``compare.py``'s role: instead of measuring similarity between two
loose texts, it exercises the real retrieval path — HTTP against
``POST /embeddings/ingest`` and ``POST /search`` — with five queries that probe
the corpus from different angles (direct match, semantic reformulation,
out-of-domain, ambiguous, highly specific).

Idempotent: it first ingests ``data/budgets_sample.json`` (one document per
budget); documents already persisted answer 409 and are skipped, so re-running
the script never duplicates data. ``--skip-ingest`` goes straight to search.

Usage::

    # stack up first: docker compose up -d
    docker compose run --rm estimator python scripts/query_examples.py

    # or from the host (with the API on localhost:8000):
    uv run python scripts/query_examples.py

The base URL is taken from ``ESTIMATOR_BASE_URL`` if set; otherwise the script
probes ``http://localhost:8000`` and ``http://estimator:8000`` (the compose
network alias) via ``GET /health``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "budgets_sample.json"

CANDIDATE_BASE_URLS = ("http://localhost:8000", "http://estimator:8000")

# Five angles on the same corpus — see the exercise statement.
QUERIES: list[tuple[str, str]] = [
    (
        "Componente directo conocido (sanity check)",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "Reformulación semántica (mismo concepto, otro vocabulario)",
        "secure backend service with token-based access control for banking applications",
    ),
    (
        "Dominio distinto (no debería estar en el corpus)",
        "mobile application for restaurant reservations",
    ),
    (
        "Consulta ambigua (sin match dominante)",
        "integration with external system",
    ),
    (
        "Consulta muy específica (vocabulario técnico preciso)",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]

TOP_K = 5
CONTENT_PREVIEW_CHARS = 120


def resolve_base_url(client: httpx.Client) -> str:
    """Honour ESTIMATOR_BASE_URL; otherwise probe the usual suspects."""
    explicit = os.environ.get("ESTIMATOR_BASE_URL")
    candidates = (explicit,) if explicit else CANDIDATE_BASE_URLS
    for base_url in candidates:
        try:
            if client.get(f"{base_url}/health").status_code == 200:
                return base_url
        except httpx.TransportError:
            continue
    print(
        "ERROR: no estimator API reachable. Start the stack (docker compose up -d) "
        "or set ESTIMATOR_BASE_URL.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def ingest_corpus(client: httpx.Client, base_url: str) -> None:
    """One document per budget; 409 means already ingested (idempotent)."""
    budgets = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    created, skipped = 0, 0
    for budget in budgets:
        response = client.post(
            f"{base_url}/embeddings/ingest",
            json={
                "source_path": f"data/budgets_sample.json::{budget['budget_id']}",
                "document_type": "historical_budget",
                "content": budget,
            },
        )
        if response.status_code == 200:
            created += 1
        elif response.status_code == 409:
            skipped += 1
        else:
            print(
                f"ERROR ingesting {budget['budget_id']}: "
                f"{response.status_code} {response.text[:200]}",
                file=sys.stderr,
            )
            raise SystemExit(1)

    print(f"Corpus: {len(budgets)} budgets — {created} ingested, {skipped} already present.")


def format_hit(hit: dict) -> str:
    # The first ~120 chars are the parent-budget context header, identical for
    # every chunk of a budget — the traceable id tells which component it is.
    preview = " ".join(hit["content"].split())[:CONTENT_PREVIEW_CHARS]
    trace = hit.get("metadata", {}).get("chunk_id", "")
    return (
        f"    {hit['chunk_id']:>8}  {hit['distance']:>8.4f}  "
        f"{hit['chunk_type']:<18}  {trace:<26}  {preview}"
    )


def run_queries(client: httpx.Client, base_url: str) -> None:
    for index, (label, query) in enumerate(QUERIES, start=1):
        response = client.post(f"{base_url}/search", json={"query": query, "k": TOP_K})
        response.raise_for_status()
        body = response.json()

        print()
        print(f"[{index}/{len(QUERIES)}] {label}")
        print(f'    query: "{query}"')
        print(f"    search_time_ms: {body['search_time_ms']}")
        print(
            f"    {'chunk_id':>8}  {'distance':>8}  {'chunk_type':<18}  "
            f"{'budget::component':<26}  content"
        )
        if not body["results"]:
            print("    (no results — is the corpus ingested?)")
        for hit in body["results"]:
            print(format_hit(hit))


def main() -> int:
    parser = argparse.ArgumentParser(description="Five representative /search queries.")
    parser.add_argument(
        "--skip-ingest", action="store_true", help="Do not (re)ingest the sample corpus first."
    )
    args = parser.parse_args()

    # Windows consoles default to cp1252; the labels and previews are UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with httpx.Client(timeout=120.0) as client:
        base_url = resolve_base_url(client)
        print(f"Estimator API: {base_url}")
        if not args.skip_ingest:
            ingest_corpus(client, base_url)
        run_queries(client, base_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
