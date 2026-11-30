"""Runtime model configuration: Redis store, wrapper/service wiring and the
GET/PUT /api/v1/config/models endpoint."""
from __future__ import annotations

from unittest.mock import MagicMock

import fakeredis
import pytest
import redis as redis_lib
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.dependencies import get_runtime_config
from app.main import app
from app.services.estimation import EstimationService
from app.services.llm_wrapper import LLMWrapper
from app.services.runtime_config import (
    HASH_KEY,
    MODEL_KEYS,
    RuntimeConfigUnavailable,
    RuntimeModelConfig,
)


def make_settings(**overrides) -> Settings:
    defaults = {"OPENAI_API_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-ant-test"}
    return Settings(_env_file=None, **{**defaults, **overrides})


@pytest.fixture
def store() -> RuntimeModelConfig:
    return RuntimeModelConfig(fakeredis.FakeRedis(decode_responses=True), make_settings())


# --- Store ------------------------------------------------------------------------


def test_effective_returns_settings_default_when_no_override(store):
    assert store.effective("PRIMARY_MODEL") == "gpt-4o-mini"
    assert store.is_overridden("PRIMARY_MODEL") is False


def test_set_and_reset_round_trip(store):
    store.set("PRIMARY_MODEL", "gpt-4o")
    assert store.effective("PRIMARY_MODEL") == "gpt-4o"
    assert store.is_overridden("CRITIC_MODEL") is False
    store.set("PRIMARY_MODEL", None)
    assert store.effective("PRIMARY_MODEL") == "gpt-4o-mini"


def test_unknown_key_raises(store):
    with pytest.raises(ValueError, match="Unknown model key"):
        store.effective("EMBEDDING_MODEL")  # deliberately not runtime-configurable
    with pytest.raises(ValueError, match="Unknown model key"):
        store.set("NOT_A_KEY", "gpt-4o")


def test_snapshot_covers_every_key(store):
    store.set("CRITIC_MODEL", "gpt-4o")
    snapshot = store.snapshot()
    assert set(snapshot) == set(MODEL_KEYS)
    assert snapshot["CRITIC_MODEL"] == {
        "effective": "gpt-4o",
        "default": "gpt-4o-mini",
        "overridden": True,
    }
    assert snapshot["CONTEXTUAL_CHUNKER_MODEL"]["default"] == "claude-sonnet-4-5"


def test_reset_all_and_hash_key(store):
    store.set("PRIMARY_MODEL", "gpt-4o")
    assert store._redis.hgetall(HASH_KEY) == {"PRIMARY_MODEL": "gpt-4o"}
    store.reset_all()
    assert store.snapshot()["PRIMARY_MODEL"]["overridden"] is False


def test_bytes_client_is_tolerated():
    store = RuntimeModelConfig(fakeredis.FakeRedis(decode_responses=False), make_settings())
    store.set("PRIMARY_MODEL", "gpt-4o")
    assert store.effective("PRIMARY_MODEL") == "gpt-4o"
    assert store.snapshot()["PRIMARY_MODEL"]["overridden"] is True


def test_reads_degrade_and_writes_raise_when_redis_down():
    broken = MagicMock()
    broken.hget.side_effect = redis_lib.RedisError("down")
    broken.hgetall.side_effect = redis_lib.RedisError("down")
    broken.hset.side_effect = redis_lib.RedisError("down")
    store = RuntimeModelConfig(broken, make_settings())
    assert store.effective("PRIMARY_MODEL") == "gpt-4o-mini"  # .env behaviour
    assert store.snapshot()["PRIMARY_MODEL"]["overridden"] is False
    with pytest.raises(RuntimeConfigUnavailable):
        store.set("PRIMARY_MODEL", "gpt-4o")


# --- Wrapper / service wiring -------------------------------------------------------


def _wrapper(runtime_config=None) -> LLMWrapper:
    return LLMWrapper(
        openai_api_key="sk-test",
        anthropic_api_key=None,
        primary_model="gpt-4o-mini",
        fallback_model="claude-haiku-4-5-20251001",
        timeout=5,
        num_retries=0,
        cache=MagicMock(),
        runtime_config=runtime_config,
    )


def test_wrapper_resolves_primary_per_call(store):
    wrapper = _wrapper(store)
    assert wrapper.primary_model == "gpt-4o-mini"
    store.set("PRIMARY_MODEL", "gpt-4o")
    assert wrapper.primary_model == "gpt-4o"
    store.set("FALLBACK_MODEL", "claude-sonnet-4-5")
    assert wrapper.fallback_model == "claude-sonnet-4-5"


def test_wrapper_without_store_uses_settings():
    assert _wrapper().primary_model == "gpt-4o-mini"


def test_dispatch_goes_direct_when_primary_overridden(store, monkeypatch):
    wrapper = _wrapper(store)
    direct, routed = [], []
    monkeypatch.setattr(wrapper, "_direct_completion", lambda **kw: direct.append(kw["model"]))
    monkeypatch.setattr(wrapper.router, "completion", lambda **kw: routed.append(kw["model"]))

    wrapper._dispatch(model_override=None, messages=[])
    store.set("PRIMARY_MODEL", "gpt-4o")
    wrapper._dispatch(model_override=None, messages=[])

    assert routed == ["estimator"]  # default → Router (with fallback)
    assert direct == ["gpt-4o"]  # override → direct call, no fallback


def test_service_resolves_auxiliary_models_per_call(store):
    service = EstimationService(
        llm_wrapper=MagicMock(), exact_cache=None, runtime_config=store, critic_model="x"
    )
    assert service._critic_model() == "gpt-4o-mini"  # store default wins over ctor arg
    store.set("CRITIC_MODEL", "gpt-4o")
    store.set("COMPRESSION_MODEL", "gpt-4o")
    assert service._critic_model() == "gpt-4o"
    assert service._compression_model() == "gpt-4o"
    no_store = EstimationService(llm_wrapper=MagicMock(), exact_cache=None, critic_model="x")
    assert no_store._critic_model() == "x"


# --- HTTP ---------------------------------------------------------------------------


@pytest.fixture
def client(store):
    settings = make_settings()
    app.dependency_overrides[get_runtime_config] = lambda: store
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_get_returns_full_snapshot(client):
    body = client.get("/api/v1/config/models").json()
    assert set(body["models"]) == set(MODEL_KEYS)
    assert body["models"]["PRIMARY_MODEL"]["overridden"] is False
    assert {"gpt-4o", "claude-sonnet-4-5"} <= set(body["available_models"])
    assert body["embedding_model"] == "text-embedding-3-small"


def test_available_models_filtered_by_configured_keys(client):
    settings = make_settings(ANTHROPIC_API_KEY=None)
    app.dependency_overrides[get_settings] = lambda: settings
    body = client.get("/api/v1/config/models").json()
    assert all(not m.startswith("claude") for m in body["available_models"])


def test_put_overrides_and_null_resets(client, store):
    body = client.put("/api/v1/config/models", json={"models": {"PRIMARY_MODEL": "gpt-4o"}}).json()
    assert body["models"]["PRIMARY_MODEL"]["effective"] == "gpt-4o"
    assert store.effective("PRIMARY_MODEL") == "gpt-4o"
    client.put("/api/v1/config/models", json={"models": {"PRIMARY_MODEL": None}})
    assert store.get("PRIMARY_MODEL") is None


@pytest.mark.parametrize(
    "models, status, fragment",
    [
        ({"EMBEDDING_MODEL": "gpt-4o"}, 422, "Unknown model key"),
        ({"PRIMARY_MODEL": "gpt-99-ultra"}, 422, "not in the catalog"),
    ],
)
def test_put_validation_errors(client, models, status, fragment):
    response = client.put("/api/v1/config/models", json={"models": models})
    assert response.status_code == status
    assert fragment in response.json()["detail"]


def test_put_model_with_missing_provider_key_is_400(client):
    settings = make_settings(ANTHROPIC_API_KEY=None)
    app.dependency_overrides[get_settings] = lambda: settings
    response = client.put(
        "/api/v1/config/models", json={"models": {"PRIMARY_MODEL": "claude-sonnet-4-5"}}
    )
    assert response.status_code == 400
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_put_is_all_or_nothing(client, store):
    response = client.put(
        "/api/v1/config/models",
        json={"models": {"PRIMARY_MODEL": "gpt-4o", "BOGUS_KEY": "gpt-4o"}},
    )
    assert response.status_code == 422
    assert store.is_overridden("PRIMARY_MODEL") is False


def test_put_503_when_store_unavailable(client):
    broken = RuntimeModelConfig(MagicMock(), make_settings())
    broken._redis.hset.side_effect = redis_lib.RedisError("down")
    broken._redis.hget.return_value = None
    app.dependency_overrides[get_runtime_config] = lambda: broken
    response = client.put("/api/v1/config/models", json={"models": {"PRIMARY_MODEL": "gpt-4o"}})
    assert response.status_code == 503
