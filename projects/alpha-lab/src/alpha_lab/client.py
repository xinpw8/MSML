"""Centralized client and provider factory for alpha-lab.

Every module that needs an LLM provider should call ``get_provider()``
instead of constructing one directly.  This makes it easy to swap between
OpenAI, Anthropic, GitHub Models, the local CLI backend, or OpenRouter by
changing config.

Authentication:
  - OpenAI: set OPENAI_API_KEY
  - Anthropic: set ANTHROPIC_API_KEY
  - GitHub Models: set GITHUB_MODELS_TOKEN (or GH_TOKEN / GITHUB_TOKEN)
  - Local CLI: optionally set ALPHA_LAB_LOCAL_AGENT_CMD if the default command
    is not on PATH
  - OpenRouter: set OPENROUTER_API_KEY
"""

from __future__ import annotations

import logging
import os

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]

from alpha_lab.provider import Provider

logger = logging.getLogger("alpha_lab.client")


def normalize_provider_name(provider_name: str) -> str:
    """Normalize provider aliases to a canonical name."""
    normalized = provider_name.strip().lower()
    if normalized == "github":
        return "github_models"
    if normalized in {"copilot", "local", "local_gpt"}:
        return "local_cli"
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
    if normalized == "local_cli":
        return ()
    if normalized == "openrouter":
        return ("OPENROUTER_API_KEY",)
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

    if normalized == "openrouter":
        if key:
            return key
        raise ValueError("OPENROUTER_API_KEY environment variable not set.")

    if normalized == "local_cli":
        return ""

    raise ValueError(
        f"Unknown provider: {provider_name!r}. "
        f"Use 'openai', 'anthropic', 'github_models', 'local_cli', "
        "or 'openrouter'."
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


def get_openrouter_client(api_key: str | None = None) -> OpenAI:
    """Return an OpenRouter client (OpenAI-compatible, custom base_url)."""
    key = require_provider_auth("openrouter", api_key=api_key)
    return get_client(api_key=key, base_url="https://openrouter.ai/api/v1")


def get_anthropic_client():
    """Create an Anthropic client using ANTHROPIC_API_KEY."""
    require_provider_auth("anthropic")
    import anthropic
    return anthropic.Anthropic()


def get_provider(
    provider_name: str = "openai",
    api_key: str | None = None,
    *,
    fallback_provider_name: str = "",
    fallback_model: str = "",
    working_directory: str | None = None,
) -> Provider:
    """Return a configured Provider instance.

    Parameters
    ----------
    provider_name : str
        One of "openai", "anthropic", "github_models", "local_cli",
        or "openrouter".
    api_key : str, optional
        Explicit API key. Ignored for Anthropic.
    fallback_provider_name : str, optional
        If set, a fallback provider is created and attached to the primary
        as ``_fallback_provider`` / ``_fallback_model``. The agent loop
        uses these when the primary exhausts retries.
    fallback_model : str, optional
        Model to use with the fallback provider.
    """
    normalized = normalize_provider_name(provider_name)

    if normalized == "openai":
        from alpha_lab.provider_openai import OpenAIProvider
        provider = OpenAIProvider(get_client(require_provider_auth("openai", api_key)))
    elif normalized in ("anthropic", "bedrock"):
        from alpha_lab.provider_anthropic import AnthropicProvider
        openai_key = resolve_provider_api_key("openai")
        oai_client = get_client(openai_key) if openai_key else None
        provider = AnthropicProvider(
            anthropic_client=get_anthropic_client(),
            openai_client=oai_client,
        )
    elif normalized == "github_models":
        from alpha_lab.provider_github_models import GitHubModelsProvider
        openai_key = resolve_provider_api_key("openai")
        search_client = get_client(openai_key) if openai_key else None
        provider = GitHubModelsProvider(
            client=get_github_models_client(api_key=api_key),
            search_client=search_client,
        )
    elif normalized == "openrouter":
        from alpha_lab.provider_openrouter import OpenRouterProvider
        provider = OpenRouterProvider(
            client=get_openrouter_client(api_key=api_key),
        )
    elif normalized == "local_cli":
        from alpha_lab.provider_local_cli import LocalCLIProvider
        provider = LocalCLIProvider(working_directory=working_directory)
    else:
        raise ValueError(
            f"Unknown provider: {provider_name!r}. "
            "Use 'openai', 'anthropic', 'github_models', 'local_cli', "
            "or 'openrouter'."
        )

    # Attach fallback if configured
    if fallback_provider_name:
        try:
            fb_normalized = normalize_provider_name(fallback_provider_name)
            fb_provider = get_provider(
                fb_normalized,
                working_directory=working_directory,
            )
            provider._fallback_provider = fb_provider  # type: ignore[attr-defined]
            provider._fallback_model = fallback_model  # type: ignore[attr-defined]
            logger.info(
                "Fallback provider attached: %s (model: %s)",
                fb_normalized,
                fallback_model,
            )
        except Exception as e:
            logger.warning("Failed to create fallback provider: %s", e)

    return provider
