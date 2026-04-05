"""Tests for the local CLI provider."""

from __future__ import annotations

import io

from alpha_lab.provider_local_cli import LocalCLIProvider


class _FakeStdin:
    def __init__(self) -> None:
        self.data = ""
        self.closed = False

    def write(self, text: str) -> int:
        self.data += text
        return len(text)

    def close(self) -> None:
        self.closed = True


class _FakeProcess:
    def __init__(self, stdout_lines: list[str], return_code: int = 0, stderr: str = "") -> None:
        self.stdin = _FakeStdin()
        self.stdout = iter(stdout_lines)
        self.stderr = io.StringIO(stderr)
        self._return_code = return_code

    def wait(self) -> int:
        return self._return_code


def _provider() -> LocalCLIProvider:
    return LocalCLIProvider(command="python3", working_directory="/tmp")


def test_stream_response_synthesizes_report_calls(monkeypatch) -> None:
    provider = _provider()
    events = [
        '{"type":"assistant.message_delta","data":{"deltaContent":"Hello"}}\n',
        '{"type":"assistant.message","data":{"messageId":"msg-1","content":"Hello world","phase":"final_answer","outputTokens":12}}\n',
        '{"type":"result","sessionId":"session-1","exitCode":0}\n',
    ]

    monkeypatch.setattr(
        provider,
        "_start_process",
        lambda **_: _FakeProcess(events),
    )

    stream = list(
        provider.stream_response(
            model="gpt-5.4",
            system="System prompt",
            history=[{"role": "user", "content": "Do the thing"}],
            tools=[{"type": "function", "name": "shell_exec"}],
            reasoning_effort="xhigh",
        )
    )

    assert stream[0].type == "text_delta"
    assert stream[0].delta == "Hello"

    response = stream[-1].response
    assert response is not None
    assert response.id == "msg-1"
    assert response.text == "Hello world"
    assert [tool.name for tool in response.tool_calls] == ["report_to_user", "report_to_user"]
    assert all('"summary": "Hello world"' in tool.arguments for tool in response.tool_calls)


def test_complete_returns_final_text(monkeypatch) -> None:
    provider = _provider()
    events = [
        '{"type":"assistant.message","data":{"messageId":"msg-2","content":"Condensed summary","phase":"final_answer","outputTokens":8}}\n',
        '{"type":"result","sessionId":"session-2","exitCode":0}\n',
    ]

    monkeypatch.setattr(
        provider,
        "_start_process",
        lambda **_: _FakeProcess(events),
    )

    text = provider.complete(
        model="gpt-5.4",
        system="Summarize",
        messages=[{"role": "user", "content": "Lots of detail"}],
    )

    assert text == "Condensed summary"


def test_normalize_reasoning_effort_maps_none_to_low() -> None:
    assert LocalCLIProvider._normalize_reasoning_effort("none") == "low"  # noqa: SLF001
