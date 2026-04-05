"""Centralized client and provider factory for alpha-lab.

Every module that needs an LLM provider should call ``get_provider()``
instead of constructing one directly.  This makes it easy to swap between
OpenAI and Anthropic (or any future provider) by changing config.

Authentication:
  - OpenAI: set OPENAI_API_KEY
  - Anthropic: set ANTHROPIC_API_KEY
  - GitHub Models: set GITHUB_MODELS_TOKEN (or GH_TOKEN / GITHUB_TOKEN)
"""

from __future__ import annotations

import logging
import os

from openai import OpenAI

from alpha_lab.provider import Provider

logger = logging.getLogger("alpha_lab.client")


def normalize_provider_name(provider_name: str) -> str:
    """Normalize provider aliases to a canonical name."""
    normalized = provider_name.strip().lower()
    if normalized == "github":
        return "github_models"
    return normalized


def provider_env_vars(provider_name: str) -> tuple[str, ...]:
    """Return the env vars used to authenticate a provider."""
    normalized = normalize_provider_name(provider_name)
    if normalized == "openai":
        return ("OPENAI_API_KEY",)
    if normalized in ("anthropic", "bedrock"):
        return ("ANTHROPIC_API_KEY",)
    if normalized == "github_models":
        return ("GITHUB_MODELS_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
    return ()


def resolve_provider_api_key(
    provider_name: str,
    api_key: str | None = None,
) -> str:
    """Resolve an API key for a provider from explicit input or env."""
    if api_key:
        return api_key

    for env_var in provider_env_vars(provider_name):
        value = os.environ.get(env_var, "")
        if value:
            return value

    return ""


def require_provider_auth(
    provider_name: str,
    api_key: str | None = None,
) -> str:
    """Return the provider credential or raise a helpful error."""
    normalized = normalize_provider_name(provider_name)
    key = resolve_provider_api_key(normalized, api_key)

    if normalized == "openai":
        if key:
            return key
        raise ValueError(
            "OPENAI_API_KEY environment variable not set."
        )

    if normalized == "github_models":
        if key:
            return key
        raise ValueError(
            "GitHub Models token not set. Define GITHUB_MODELS_TOKEN, GH_TOKEN, "
            "or GITHUB_TOKEN with a PAT that has models:read permission."
        )

    if normalized in ("anthropic", "bedrock"):
        if key:
            return key
        raise ValueError("ANTHROPIC_API_KEY environment variable not set.")

    raise ValueError(
        f"Unknown provider: {provider_name!r}. Use 'openai', 'anthropic', or 'github_models'."
    )


def get_client(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
) -> OpenAI:
    """Return a configured OpenAI client.

    Parameters
    ----------
    api_key : str, optional
        Explicit API key.  Falls back to ``OPENAI_API_KEY`` env var.
    """
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    return OpenAI(api_key=key, base_url=resolved_base_url)


def get_github_models_base_url() -> str:
    """Return the GitHub Models base URL."""
    configured = os.environ.get("GITHUB_MODELS_BASE_URL", "").strip()
    if configured:
        return configured

    org = os.environ.get("GITHUB_MODELS_ORG", "").strip()
    if org:
        return f"https://models.github.ai/orgs/{org}/inference"

    return "https://models.github.ai/inference"


def get_github_models_client(api_key: str | None = None) -> OpenAI:
    """Return a GitHub Models client."""
    key = require_provider_auth("github_models", api_key=api_key)
    return get_client(api_key=key, base_url=get_github_models_base_url())


def get_anthropic_client():
    """Create an Anthropic client using ANTHROPIC_API_KEY."""
    require_provider_auth("anthropic")
    import anthropic
    return anthropic.Anthropic()


def get_provider(
    provider_name: str = "openai",
    api_key: str | None = None,
) -> Provider:
    """Return a configured Provider instance.

    Parameters
    ----------
    provider_name : str
        One of "openai", "anthropic", or "github_models".
    api_key : str, optional
        Explicit API key for OpenAI or GitHub Models. Ignored for Anthropic.
    """
    normalized = normalize_provider_name(provider_name)

    if normalized == "openai":
        from alpha_lab.provider_openai import OpenAIProvider
        return OpenAIProvider(get_client(require_provider_auth("openai", api_key)))
    elif normalized in ("anthropic", "bedrock"):
        from alpha_lab.provider_anthropic import AnthropicProvider
        openai_key = resolve_provider_api_key("openai")
        oai_client = get_client(openai_key) if openai_key else None
        return AnthropicProvider(
            anthropic_client=get_anthropic_client(),
            openai_client=oai_client,
        )
    elif normalized == "github_models":
        from alpha_lab.provider_github_models import GitHubModelsProvider
        openai_key = resolve_provider_api_key("openai")
        search_client = get_client(openai_key) if openai_key else None
        return GitHubModelsProvider(
            client=get_github_models_client(api_key=api_key),
            search_client=search_client,
        )
    else:
        raise ValueError(
            f"Unknown provider: {provider_name!r}. Use 'openai', 'anthropic', or 'github_models'."
        )
