"""OpenRouter chat completions provider for alpha-lab.

Uses OpenRouter's OpenAI-compatible API via the OpenAI SDK with a custom
base URL (https://openrouter.ai/api/v1). Supports all models available on
OpenRouter, including free-tier models like qwen/qwen3.6-plus:free.

Since OpenRouter is fully OpenAI chat-completions compatible, this provider
subclasses GitHubModelsProvider and reuses its streaming, tool translation,
and history management logic.
"""

from __future__ import annotations

import logging

from alpha_lab.provider_github_models import GitHubModelsProvider

logger = logging.getLogger("alpha_lab.provider_openrouter")

# Default model for OpenRouter when none specified
DEFAULT_OPENROUTER_MODEL = "qwen/qwen3.6-plus:free"


class OpenRouterProvider(GitHubModelsProvider):
    """Provider backed by OpenRouter (OpenAI-compatible chat completions).

    Inherits all streaming, tool-calling, and history logic from
    GitHubModelsProvider. The only difference is the client configuration
    (base_url and api_key), handled in client.py.
    """

    pass
