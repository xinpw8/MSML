"""Tests for the GitHub Models provider."""

from __future__ import annotations

from unittest.mock import MagicMock

from alpha_lab.provider import Response
from alpha_lab.provider_github_models import GitHubModelsProvider


def _make_provider(search_enabled: bool = False) -> GitHubModelsProvider:
    client = MagicMock()
    search_client = MagicMock() if search_enabled else None
    return GitHubModelsProvider(client=client, search_client=search_client)


def test_translate_tools_skips_web_search_without_proxy_client() -> None:
    provider = _make_provider(search_enabled=False)
    translated = provider._translate_tools(  # noqa: SLF001 - intentional unit test
        [
            {"type": "web_search_preview"},
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
    )
    assert len(translated) == 1
    assert translated[0]["function"]["name"] == "read_file"


def test_translate_tools_includes_web_search_with_proxy_client() -> None:
    provider = _make_provider(search_enabled=True)
    translated = provider._translate_tools(  # noqa: SLF001 - intentional unit test
        [{"type": "web_search_preview"}]
    )
    assert translated[0]["function"]["name"] == "web_search"


def test_build_tool_result_items_includes_tool_and_image_messages() -> None:
    provider = _make_provider()
    items = provider.build_tool_result_items(
        [{"call_id": "call-1", "output": "done"}],
        images=[("ZmFrZQ==", "image/png")],
    )
    assert items[0] == {"role": "tool", "tool_call_id": "call-1", "content": "done"}
    assert items[1]["role"] == "user"
    assert items[1]["content"][0]["type"] == "text"
    assert items[1]["content"][1]["type"] == "image_url"


def test_append_response_to_history() -> None:
    provider = _make_provider()
    history: list[dict[str, object]] = []
    response = Response(
        id="resp-1",
        text="hello",
        tool_calls=[],
        has_web_search=False,
        input_tokens=1,
        output_tokens=2,
        raw_output_items=[{"role": "assistant", "content": "hello"}],
    )
    provider.append_response_to_history(history, response)
    assert history == [{"role": "assistant", "content": "hello"}]
