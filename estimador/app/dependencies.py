"""FastAPI dependency factories for shared singletons (caches, LLM wrapper, OpenAI client)."""

from __future__ import annotations

from functools import lru_cache

import redis
import structlog
from openai import OpenAI

from app.cache.semantic import EstimationSemanticCache
from app.cache.semantic import OpenAIEmbedder as SemanticCacheVectorizer
from app.config import get_settings
from app.embedding_pipeline.base import Chunker
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.ingest_service import RagIngestService
from app.embedding_pipeline.retriever import SemanticRetriever
from app.embedding_pipeline.store.repository import ChunkStore
from app.embedding_pipeline.strategies import (
    ContextualRetrievalChunker,
    FixedSizeChunker,
    HierarchicalChunker,
    PropositionalChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceWindowChunker,
)
from app.ingestion.catalog import DataCatalog, load_catalog
from app.ingestion.loaders.filesystem import FileSystemLoader
from app.ingestion.parsers.registry import ParserRegistry, default_registry
from app.services.cache import EstimationCache
from app.services.estimation import EstimationService
from app.services.llm_wrapper import LLMWrapper
from app.services.runtime_config import RuntimeModelConfig, RuntimeRetrievalConfig
from app.sessions.store import SessionStore

log = structlog.get_logger()


@lru_cache
def get_cache() -> EstimationCache:
    settings = get_settings()
    return EstimationCache.from_url(settings.REDIS_URL, ttl=settings.CACHE_TTL)


@lru_cache
def get_runtime_config() -> RuntimeModelConfig:
    """Redis-backed override store for the LLM model knobs (Settings UI).

    The singleton is just the Redis handle — freshness comes from reading
    Redis on every call, not from rebuilding this object.
    """
    settings = get_settings()
    return RuntimeModelConfig.from_url(settings.REDIS_URL, settings)


@lru_cache
def get_llm_wrapper() -> LLMWrapper:
    settings = get_settings()
    return LLMWrapper(
        openai_api_key=settings.OPENAI_API_KEY,
        anthropic_api_key=settings.ANTHROPIC_API_KEY,
        primary_model=settings.PRIMARY_MODEL,
        fallback_model=settings.FALLBACK_MODEL,
        timeout=settings.LLM_TIMEOUT,
        num_retries=settings.LLM_RETRIES,
        cache=get_cache(),
        runtime_config=get_runtime_config(),
    )


@lru_cache
def get_openai_client() -> OpenAI | None:
    """OpenAI client used by ``check_input`` for the Moderation API.

    ``None`` without an OpenAI key: the moderation layer is then skipped and
    only the regex layers (prompt injection, PII) run.
    """
    settings = get_settings()
    if not settings.OPENAI_API_KEY:
        return None
    return OpenAI(api_key=settings.OPENAI_API_KEY)


@lru_cache
def get_semantic_cache() -> EstimationSemanticCache | None:
    """Build the semantic cache, swallowing setup errors so the rest of the
    pipeline keeps working if Redis Stack / RediSearch is not available
    (e.g. running on vanilla redis:7-alpine)."""
    settings = get_settings()
    if not settings.SEMANTIC_CACHE_ENABLED:
        log.info("semantic_cache_disabled", reason="disabled_by_config")
        return None
    openai_client = get_openai_client()
    if openai_client is None:
        log.warning("semantic_cache_disabled", reason="no_openai_key")
        return None
    try:
        return EstimationSemanticCache(
            redis_client=redis.from_url(settings.REDIS_URL, decode_responses=False),
            vectorizer=SemanticCacheVectorizer(openai_client, model=settings.EMBEDDING_MODEL),
            threshold=settings.SEMANTIC_CACHE_THRESHOLD,
            ttl=settings.SEMANTIC_CACHE_TTL,
            log_only=settings.SEMANTIC_CACHE_LOG_ONLY,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "semantic_cache_disabled",
            reason="setup_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:200],
        )
        return None


@lru_cache
def get_chunker() -> JSONStructuralChunker:
    """Stateless structural chunker for the embedding pipeline (Session 7)."""
    return JSONStructuralChunker()


@lru_cache
def get_embedder() -> OpenAIEmbedder | None:
    """OpenAI embedder for the embedding pipeline. ``None`` when no API key is
    configured (mirrors ``get_semantic_cache``); the router maps that to a 500."""
    settings = get_settings()
    client = get_openai_client()
    if client is None:
        log.warning("embedder_disabled", reason="no_openai_key")
        return None
    return OpenAIEmbedder(client=client, model=settings.EMBEDDING_MODEL)


# --- Session 8: pgvector persistence ----------------------------------------


@lru_cache
def get_chunk_store() -> ChunkStore:
    """Stateless async data-access layer over documents/chunks."""
    return ChunkStore()


@lru_cache
def get_rag_ingest_service() -> RagIngestService | None:
    """Chunk → embed → persist orchestration. ``None`` without an OpenAI key
    (mirrors ``get_embedder``); the router maps that to a 500."""
    embedder = get_embedder()
    if embedder is None:
        return None
    # Imported lazily: building the async engine needs asyncpg, which tests
    # that override this dependency never have to load.
    from app.persistence.database import get_async_session_factory

    return RagIngestService(
        chunker=get_chunker(),
        embedder=embedder,
        session_factory=get_async_session_factory(),
        store=get_chunk_store(),
    )


@lru_cache
def get_semantic_retriever() -> SemanticRetriever | None:
    """Query-side counterpart of the ingest service. Same ``None`` contract.
    Reuses ``get_embedder`` so queries and chunks share the embedding model."""
    embedder = get_embedder()
    if embedder is None:
        return None
    from app.persistence.database import get_async_session_factory

    return SemanticRetriever(
        embedder=embedder,
        session_factory=get_async_session_factory(),
        store=get_chunk_store(),
    )


# --- Sessions 9-10: RAG estimation pipeline ----------------------------------


def get_async_session_factory():
    """Async session factory for the vector store. Imported lazily (asyncpg is
    only loaded when something actually queries); patchable in tests."""
    from app.persistence.database import get_async_session_factory as _factory

    return _factory()


@lru_cache
def get_runtime_retrieval_config() -> RuntimeRetrievalConfig:
    """Redis-backed override store for the Session 10 retrieval toggles (search
    mode + reranking), read per call so a flip takes effect on the next
    retrieval without a restart."""
    settings = get_settings()
    return RuntimeRetrievalConfig.from_url(settings.REDIS_URL, settings)


@lru_cache
def get_reranker():
    """Cross-encoder reranker singleton (Session 10). The model loads lazily on
    the first rerank, so building this is cheap and needs no torch at import."""
    from app.generation.rag.retrieval.reranker import CrossEncoderReranker

    return CrossEncoderReranker.from_settings()


@lru_cache
def get_idempotency_store():
    """Idempotency cache for ``POST /v1/estimate/from-transcript`` (singleton):
    Redis when reachable, in-process dict otherwise."""
    from app.generation.rag.idempotency import IdempotencyStore

    return IdempotencyStore.from_settings(get_settings())


@lru_cache
def get_token_encoder():
    """tiktoken ``cl100k_base`` encoder used for the context token budget."""
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


@lru_cache
def get_anthropic_client():
    """Lazy Anthropic client (Contextual Retrieval). ``None`` without a key."""
    settings = get_settings()
    if not settings.ANTHROPIC_API_KEY:
        return None
    import anthropic

    return anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)


# --- Session 7 live: one factory per chunking strategy ----------------------
# The no-API strategies are plain singletons. The LLM-backed ones raise a clear
# RuntimeError if their key is missing; /embeddings/compare maps that to a 500.


@lru_cache
def get_fixed_size_chunker() -> FixedSizeChunker:
    return FixedSizeChunker()


@lru_cache
def get_recursive_chunker() -> RecursiveChunker:
    return RecursiveChunker()


@lru_cache
def get_sentence_window_chunker() -> SentenceWindowChunker:
    return SentenceWindowChunker()


@lru_cache
def get_hierarchical_chunker() -> HierarchicalChunker:
    return HierarchicalChunker()


@lru_cache
def get_semantic_chunker() -> SemanticChunker:
    settings = get_settings()
    # SemanticChunker raises a clear error if the OpenAI key is missing.
    return SemanticChunker(api_key=settings.OPENAI_API_KEY, model=settings.EMBEDDING_MODEL)


# NOT @lru_cache: these chunkers are rebuilt per comparison (construction is
# cheap — the underlying API clients stay singletons) so a runtime model
# override takes effect on the next comparison.
def get_propositional_chunker() -> PropositionalChunker:
    client = get_openai_client()
    if client is None:
        raise RuntimeError("PropositionalChunker requires OPENAI_API_KEY.")
    model = get_runtime_config().effective("PROPOSITIONAL_CHUNKER_MODEL")
    return PropositionalChunker(client=client, model=model)


def get_contextual_retrieval_chunker() -> ContextualRetrievalChunker:
    client = get_anthropic_client()
    if client is None:
        raise RuntimeError("ContextualRetrievalChunker requires ANTHROPIC_API_KEY.")
    model = get_runtime_config().effective("CONTEXTUAL_CHUNKER_MODEL")
    return ContextualRetrievalChunker(client=client, model=model)


# Registry: strategy name → factory. ``structural`` reuses ``get_chunker``.
# Order is the canonical comparison order used by "all".
CHUNKER_FACTORIES = {
    "structural": get_chunker,
    "fixed_size": get_fixed_size_chunker,
    "recursive": get_recursive_chunker,
    "sentence_window": get_sentence_window_chunker,
    "semantic": get_semantic_chunker,
    "propositional": get_propositional_chunker,
    "contextual_retrieval": get_contextual_retrieval_chunker,
    "hierarchical": get_hierarchical_chunker,
}
ALL_STRATEGIES = list(CHUNKER_FACTORIES)


def build_chunkers(names: list[str]) -> list[Chunker]:
    """Instantiate the requested chunkers by name.

    Raises ``KeyError`` for an unknown strategy and ``RuntimeError`` for a
    strategy whose API key is missing (both mapped to HTTP errors by the router).
    """
    chunkers: list[Chunker] = []
    for name in names:
        factory = CHUNKER_FACTORIES.get(name)
        if factory is None:
            raise KeyError(name)
        chunkers.append(factory())
    return chunkers


@lru_cache
def get_session_store() -> SessionStore:
    """In-memory store of conversational sessions. Singleton per worker.

    State lives in process memory: docker compose restart clears it, and
    workers > 1 each get their own copy. Documented limitation for the
    Session 5 exercise; persistence is module-3 territory.
    """
    settings = get_settings()
    return SessionStore(max_turns=settings.MAX_CONVERSATION_TURNS)


@lru_cache
def get_estimation_service() -> EstimationService:
    settings = get_settings()
    return EstimationService(
        llm_wrapper=get_llm_wrapper(),
        exact_cache=get_cache(),
        semantic_cache=get_semantic_cache(),
        openai_client=get_openai_client(),
        metadata_extractor_model=settings.METADATA_EXTRACTOR_MODEL,
        conversational_prompt_version=settings.CONVERSATIONAL_PROMPT_VERSION,
        compression_model=settings.COMPRESSION_MODEL,
        anchor_detection_mode=settings.ANCHOR_DETECTION_MODE,
        critic_model=settings.CRITIC_MODEL,
        boss_max_iterations=settings.BOSS_MAX_ITERATIONS,
        runtime_config=get_runtime_config(),
    )


# --- Session 6: ingestion + PII ---------------------------------------------


def build_pseudonymizer(session):
    """Build a :class:`ConsistentPseudonymizer` backed by Postgres.

    Not a singleton — the mapping store wraps a Session, so callers (scripts,
    BackgroundTasks, tests) must pass their own. The analyzer (singleton via
    ``build_analyzer``) and the salt come from settings.
    """
    from app.ingestion.pii import (
        ConsistentPseudonymizer,
        PostgresMappingStore,
        build_analyzer,
    )

    settings = get_settings()
    return ConsistentPseudonymizer(
        analyzer=build_analyzer(),
        mapping_store=PostgresMappingStore(session),
        salt=settings.PSEUDONYM_HASH_SALT,
        faker_locale=settings.PSEUDONYM_FAKER_LOCALE,
        language="es",
    )


@lru_cache
def get_catalog() -> DataCatalog:
    """Load and cache the data-source catalog. A new catalog version requires
    a process restart by design."""
    return load_catalog(get_settings().CATALOG_PATH)


@lru_cache
def get_filesystem_loader() -> FileSystemLoader:
    return FileSystemLoader(data_root=get_settings().INGESTION_DATA_ROOT)


@lru_cache
def get_parser_registry() -> ParserRegistry:
    """Registry of parsers available (JSON budgets + TXT transcripts)."""
    return default_registry()
