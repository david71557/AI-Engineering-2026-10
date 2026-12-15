# main.py
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from slowapi.errors import RateLimitExceeded

from app.embedding_pipeline.router import router as embeddings_router
from app.embedding_pipeline.search_router import router as search_router
from app.routers import config as config_router
from app.routers import estimations, ingestion, sessions
from app.routers.rag_estimate import router as rag_estimate_router
from app.routers.rate_limiting import limiter, rate_limit_exceeded_handler
from app.routers.retrieval import router as retrieval_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Session 6: fail fast on a malformed catalog rather than at the first
    ingestion request. A broken catalog is a deploy-time problem."""
    log = structlog.get_logger()
    try:
        from app.dependencies import get_catalog

        catalog = get_catalog()
        log.info(
            "catalog_loaded",
            version=catalog.version,
            sources_total=len(catalog.sources),
            sources_included=len(catalog.included_sources()),
        )
    except Exception as exc:  # noqa: BLE001
        log.error("catalog_load_failed", error=str(exc)[:400])
    yield


app = FastAPI(
    title="Estimador CAG",
    description="Sistema de estimación de software con arquitectura CAG + RAG",
    version="0.1.0",
    lifespan=lifespan,
)

# Session 9: per-API-key rate limiting (slowapi). The route decorators read
# ``app.state.limiter``; the custom handler turns a breach into a JSON 429.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Session 9: assign a correlation id per request, bind it for structlog and
    echo it on the ``X-Request-ID`` response header so failures are debuggable."""
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = request_id
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
    finally:
        structlog.contextvars.unbind_contextvars("request_id")
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(estimations.router)
app.include_router(sessions.router)
app.include_router(ingestion.router)
app.include_router(embeddings_router)
app.include_router(search_router)
app.include_router(config_router.router)
# Sessions 9-10 — RAG retrieval (vector/hybrid ± rerank) + grounded estimation,
# each router independently secured by its own API key.
app.include_router(retrieval_router)
app.include_router(rag_estimate_router)


@app.get("/health")
async def health():
    return {"status": "healthy"}
