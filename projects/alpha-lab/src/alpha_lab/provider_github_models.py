"""GitHub Models chat completions provider for alpha-lab.

Uses the GitHub Models chat completions endpoint via the OpenAI SDK with a
custom base URL. Unlike the OpenAI provider, this backend does not use the
Responses API, so tool calls and history are managed in chat-completions form.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from openai import OpenAI

from alpha_lab.provider import Response, StreamEvent, ToolCall

WEB_SEARCH_OPENAI_TYPE = "web_search_preview"


class GitHubModelsProvider:
    """Provider backed by GitHub Models chat completions."""

    def __init__(
        self,
        client: OpenAI,
        search_client: OpenAI | None = None,
    ) -> None:
        self._client = client
        self._search_client = search_client

    @property
    def openai_client(self) -> OpenAI | None:
        """Optional standard OpenAI client used for web-search proxying."""
        return self._search_client

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        reasoning_effort: str,
    ) -> Iterator[StreamEvent]:
        """Stream a response via GitHub Models chat completions."""
        del reasoning_effort  # GitHub Models chat completions do not expose this knob.

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": self._build_messages(system, history),
            "stream": True,
        }
        chat_tools = self._translate_tools(tools)
        if chat_tools:
            kwargs["tools"] = chat_tools
        else:
            kwargs["tool_choice"] = "none"

        stream = self._client.chat.completions.create(**kwargs)

        text_chunks: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        input_tokens = 0
        output_tokens = 0
        response_id = ""

        for chunk in stream:
            if getattr(chunk, "id", None):
                response_id = chunk.id

            usage = getattr(chunk, "usage", None)
            if usage is not None:
                input_tokens = getattr(usage, "prompt_tokens", 0) or input_tokens
                output_tokens = getattr(usage, "completion_tokens", 0) or output_tokens

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue

            delta = choices[0].delta
            text_delta = self._coerce_text(getattr(delta, "content", None))
            if text_delta:
                text_chunks.append(text_delta)
                yield StreamEvent(type="text_delta", delta=text_delta)

            for tool_delta in getattr(delta, "tool_calls", None) or []:
                index = getattr(tool_delta, "index", 0) or 0
                buffer = tool_buffers.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": ""},
                )

                tool_id = getattr(tool_delta, "id", None)
                if tool_id:
                    buffer["id"] = tool_id

                function = getattr(tool_delta, "function", None)
                if function is None:
                    continue

                name = getattr(function, "name", None)
                if name:
                    if not buffer["name"]:
                        buffer["name"] = name
                    elif not buffer["name"].endswith(name):
                        buffer["name"] += name

                arguments = getattr(function, "arguments", None)
                if arguments:
                    buffer["arguments"] += arguments

        tool_calls: list[ToolCall] = []
        chat_tool_calls: list[dict[str, Any]] = []
        for index in sorted(tool_buffers):
            tool = tool_buffers[index]
            call_id = tool["id"] or f"github-models-tool-{index}"
            arguments = tool["arguments"] or "{}"
            tool_calls.append(
                ToolCall(
                    call_id=call_id,
                    name=tool["name"],
                    arguments=arguments,
                )
            )
            chat_tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "arguments": arguments,
                    },
                }
            )

        full_text = "".join(text_chunks)
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": full_text,
        }
        if chat_tool_calls:
            assistant_message["tool_calls"] = chat_tool_calls

        response = Response(
            id=response_id or f"github-models-{id(stream)}",
            text=full_text,
            tool_calls=tool_calls,
            has_web_search=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_output_items=[assistant_message],
        )
        yield StreamEvent(type="done", response=response)

    def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 4000,
    ) -> str:
        """Simple non-streaming completion via chat completions."""
        response = self._client.chat.completions.create(
            model=model,
            messages=self._build_messages(system, messages),
            max_tokens=max_tokens,
        )
        message = response.choices[0].message
        return self._coerce_text(message.content)

    def build_user_items(self, message: str) -> list[dict[str, Any]]:
        """Build chat-completions user items."""
        return [{"role": "user", "content": message}]

    def build_tool_result_items(
        self,
        results: list[dict[str, Any]],
        images: list[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build tool messages plus optional multimodal user follow-up."""
        items: list[dict[str, Any]] = []

        for result in results:
            item: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": result["call_id"],
                "content": result["output"],
            }
            if "name" in result:
                item["name"] = result["name"]
            items.append(item)

        if images:
            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": "Here is the image you requested. Analyze it carefully.",
                }
            ]
            for b64_data, media_type in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{b64_data}",
                        },
                    }
                )
            items.append({"role": "user", "content": content})

        return items

    def append_response_to_history(
        self,
        history: list[dict[str, Any]],
        response: Response,
    ) -> None:
        """Append the assistant response to local history."""
        history.extend(response.raw_output_items)

    def _translate_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Translate Responses-API tool schemas to chat-completions tool schemas."""
        chat_tools: list[dict[str, Any]] = []

        for tool in tools:
            tool_type = tool.get("type", "")

            if tool_type == WEB_SEARCH_OPENAI_TYPE:
                if self._search_client is None:
                    continue
                chat_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "description": (
                                "Search the web for current information. "
                                "Returns search results as text."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query.",
                                    }
                                },
                                "required": ["query"],
                            },
                        },
                    }
                )
            elif tool_type == "function":
                chat_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool.get("name", ""),
                            "description": tool.get("description", ""),
                            "parameters": tool.get("parameters", {}),
                        },
                    }
                )

        return chat_tools

    @staticmethod
    def _build_messages(
        system: str,
        history: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(history)
        return messages

    @staticmethod
    def _coerce_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                        continue
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    parts.append(text)
            return "".join(parts)
        return str(content)
