#!/usr/bin/env python3
"""Measure retrieval quality AND cost across the four Session 10 configurations.

Runs the golden set (``evals/golden_retrieval.json``) through the same
``retrieve()`` pipeline the API uses, for each of:

    A  Vector  / no rerank   (the Session 9 baseline)
    B  Hybrid  / no rerank
    C  Vector  / rerank
    D  Hybrid  / rerank

and reports, per configuration: precision@k and MRR (quality), mean and p95
query latency (cost), plus the delta of each against the baseline A and a
per-query precision breakdown. ``--output`` also writes the report to a
Markdown file so the numbers can be committed next to the code.

Method notes:
* Queries are embedded ONCE upfront: embedding latency is an OpenAI round-trip
  shared by every config, so it is excluded — we time only what the techniques
  add (the extra SQL branch, the fusion, the cross-encoder).
* A permissive distance threshold is used so the top-k is never truncated by the
  relevance floor: we compare RANKING quality, not the soft-fail gate.
* A retrieved chunk is relevant iff its parent ``budget_id`` is in the query's
  annotated ``relevant_budget_ids``. precision@k = relevant_in_topk / k.
  MRR = 1 / rank of the first relevant chunk (0 if none in the top-k).
* Each (query, config) pair runs one discarded warm-up + ``--runs`` timed runs.

Usage (stack up, corpus ingested, OPENAI_API_KEY in .env)::

    uv run python scripts/query_examples.py          # ingests the corpus (idempotent)
    uv run python -m app.generation.rag.retrieval.verify_reranker
    uv run python scripts/eval_retrieval_s10.py --output evals/retrieval_s10_report.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.s08_common import Stopwatch, require_embedder  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.dependencies import get_reranker  # noqa: E402
from app.generation.rag.retrieval.pipeline import retrieve  # noqa: E402

GOLDEN_PATH = ROOT / "evals" / "golden_retrieval.json"

# (id, search label, rerank label, search_mode, rerank)
CONFIGS = [
    ("A", "Vector", "No", "vector", False),
    ("B", "Hybrid", "No", "hybrid", False),
    ("C", "Vector", "Yes", "vector", True),
    ("D", "Hybrid", "Yes", "hybrid", True),
]

# No effective relevance floor: we want a full top-k to grade ranking quality.
NO_FLOOR_THRESHOLD = 2.0


def precision_at_k(chunks, relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k results whose parent budget is genuinely relevant."""
    return sum(1 for chunk in chunks[:k] if chunk.budget_id in relevant_ids) / k


def reciprocal_rank(chunks, relevant_ids: set[str], k: int) -> float:
    """1 / position of the first relevant result in the top-k (0 if none)."""
    for position, chunk in enumerate(chunks[:k], start=1):
        if chunk.budget_id in relevant_ids:
            return 1.0 / position
    return 0.0


def p95(samples: list[float]) -> float:
    if len(samples) < 20:
        return max(samples)
    return statistics.quantiles(samples, n=20)[-1]


async def _run_once(query_embedding, query_text, search_mode, rerank, settings, chunk_types, k):
    return await retrieve(
        query_embedding=query_embedding,
        query_text=query_text,
        search_mode=search_mode,
        rerank=rerank,
        top_k=k,
        recall_k=settings.RETRIEVAL_RECALL_TOP_K,
        rerank_top_n=k,
        distance_threshold=NO_FLOOR_THRESHOLD,
        rrf_k=settings.RRF_K,
        chunk_types=chunk_types,
    )


async def evaluate(runs: int) -> tuple[str, bool]:
    settings = get_settings()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    queries = golden["queries"]
    chunk_types = golden.get("chunk_types")
    k = int(golden.get("k", 5))

    embedder = require_embedder()
    print(f"Embedding {len(queries)} golden queries (excluded from timings)...")
    embeddings = {q["id"]: embedder.embed_one(q["query"]) for q in queries}

    # Warm the reranker once so its one-time model load does not skew timings.
    print(f"Warming up the cross-encoder ({settings.RERANKER_MODEL})...")
    get_reranker().load()

    results = {
        cfg[0]: {"precisions": [], "rr": [], "latencies_ms": [], "per_query": {}}
        for cfg in CONFIGS
    }
    empty = False

    for cfg_id, _s, _r, search_mode, rerank in CONFIGS:
        print(f"Running config {cfg_id} (search_mode={search_mode}, rerank={rerank})...")
        for q in queries:
            relevant = set(q["relevant_budget_ids"])
            emb = embeddings[q["id"]]
            await _run_once(emb, q["query"], search_mode, rerank, settings, chunk_types, k)
            last = None
            for _ in range(runs):
                with Stopwatch() as sw:
                    last = await _run_once(
                        emb, q["query"], search_mode, rerank, settings, chunk_types, k
                    )
                results[cfg_id]["latencies_ms"].append(sw.elapsed_ms)
            if not last.chunks:
                empty = True
            precision = precision_at_k(last.chunks, relevant, k)
            results[cfg_id]["precisions"].append(precision)
            results[cfg_id]["rr"].append(reciprocal_rank(last.chunks, relevant, k))
            results[cfg_id]["per_query"][q["id"]] = (
                precision,
                [chunk.budget_id for chunk in last.chunks[:k]],
            )

    return _render_report(results, queries, k, runs, settings), empty


def _render_report(results: dict, queries: list, k: int, runs: int, settings) -> str:
    summary = {
        cfg_id: {
            "precision": statistics.fmean(b["precisions"]),
            "mrr": statistics.fmean(b["rr"]),
            "mean_ms": statistics.fmean(b["latencies_ms"]),
            "p95_ms": p95(b["latencies_ms"]),
        }
        for cfg_id, b in results.items()
    }
    base = summary["A"]
    lines = [
        f"## Retrieval evaluation — precision@{k}, MRR and latency",
        "",
        f"Golden set: {len(queries)} queries · {runs} timed runs per query/config · "
        f"recall_k={settings.RETRIEVAL_RECALL_TOP_K} · RRF k={settings.RRF_K} · "
        f"reranker={settings.RERANKER_MODEL}",
        "",
        f"| Config | Search | Reranking | Precision@{k} | Δ vs A | MRR | "
        "Latency mean (ms) | Latency p95 (ms) | Latency × A |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cfg_id, search_label, rerank_label, _m, _rr in CONFIGS:
        s = summary[cfg_id]
        delta = s["precision"] - base["precision"]
        factor = s["mean_ms"] / base["mean_ms"] if base["mean_ms"] else float("nan")
        lines.append(
            f"| {cfg_id} | {search_label} | {rerank_label} | {s['precision']:.2f} | "
            f"{delta:+.2f} | {s['mrr']:.2f} | {s['mean_ms']:.1f} | {s['p95_ms']:.1f} | "
            f"{factor:.1f}× |"
        )

    lines += [
        "",
        f"### Per-query precision@{k}",
        "",
        "| Query | " + " | ".join(cfg[0] for cfg in CONFIGS) + " |",
        "| --- | " + " | ".join("---" for _ in CONFIGS) + " |",
    ]
    for q in queries:
        cells = [f"{results[cfg[0]]['per_query'][q['id']][0]:.2f}" for cfg in CONFIGS]
        lines.append(f"| {q['id']} | " + " | ".join(cells) + " |")

    lines += ["", f"### Top-{k} budgets retrieved (relevant marked with *)", ""]
    for q in queries:
        relevant = set(q["relevant_budget_ids"])
        lines.append(f"**{q['id']}** — {q['query']}")
        lines.append("")
        for cfg in CONFIGS:
            ids = results[cfg[0]]["per_query"][q["id"]][1]
            rendered = ", ".join(f"{bid}*" if bid in relevant else str(bid) for bid in ids)
            lines.append(f"- {cfg[0]}: {rendered or '(none)'}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=3, help="Timed runs per query/config.")
    parser.add_argument("--output", type=Path, help="Also write the report to this Markdown file.")
    args = parser.parse_args()

    report, empty = asyncio.run(evaluate(args.runs))
    print()
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
        print(f"\nReport written to {args.output}")
    if empty:
        print(
            "\nWARNING: some configurations returned 0 chunks. Is the corpus ingested? "
            "Run `uv run python scripts/query_examples.py` first.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
