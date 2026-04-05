"""Tests for provider auth resolution and factory helpers."""

from __future__ import annotations

import pytest

from alpha_lab.client import (
    get_github_models_base_url,
    get_provider,
    normalize_provider_name,
    require_provider_auth,
    resolve_provider_api_key,
)
from alpha_lab.provider_github_models import GitHubModelsProvider
from alpha_lab.provider_local_cli import LocalCLIProvider
from alpha_lab.provider_openrouter import OpenRouterProvider


def test_normalize_provider_name() -> None:
    assert normalize_provider_name("github") == "github_models"
    assert normalize_provider_name("github_models") == "github_models"
    assert normalize_provider_name("copilot") == "local_cli"
    assert normalize_provider_name("openai") == "openai"


def test_resolve_provider_api_key_prefers_explicit_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai")
    assert resolve_provider_api_key("openai", api_key="explicit-openai") == "explicit-openai"


def test_resolve_provider_api_key_uses_github_models_env_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "generic-token")
    monkeypatch.setenv("GH_TOKEN", "gh-token")
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "models-token")
    assert resolve_provider_api_key("github_models") == "models-token"


def test_get_github_models_base_url_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_MODELS_BASE_URL", raising=False)
    monkeypatch.delenv("GITHUB_MODELS_ORG", raising=False)
    assert get_github_models_base_url() == "https://models.github.ai/inference"


def test_get_github_models_base_url_uses_org(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_MODELS_BASE_URL", raising=False)
    monkeypatch.setenv("GITHUB_MODELS_ORG", "octo-org")
    assert get_github_models_base_url() == "https://models.github.ai/orgs/octo-org/inference"


def test_require_provider_auth_for_github_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "github-models-token")
    assert require_provider_auth("github_models") == "github-models-token"


def test_require_provider_auth_raises_for_missing_github_models_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_MODELS_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(ValueError, match="GitHub Models token not set"):
        require_provider_auth("github_models")


def test_get_provider_returns_github_models_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "github-models-token")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = get_provider("github_models")
    assert isinstance(provider, GitHubModelsProvider)


def test_get_provider_returns_local_cli_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHA_LAB_LOCAL_AGENT_CMD", "python3")
    provider = get_provider("local_cli", working_directory="/tmp")
    assert isinstance(provider, LocalCLIProvider)


def test_get_provider_attaches_openrouter_fallback_to_local_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHA_LAB_LOCAL_AGENT_CMD", "python3")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    provider = get_provider(
        "local_cli",
        fallback_provider_name="openrouter",
        fallback_model="qwen/qwen3.6-plus:free",
        working_directory="/tmp",
    )
    assert isinstance(provider, LocalCLIProvider)
    assert isinstance(provider._fallback_provider, OpenRouterProvider)  # type: ignore[attr-defined]
    assert provider._fallback_model == "qwen/qwen3.6-plus:free"  # type: ignore[attr-defined]
