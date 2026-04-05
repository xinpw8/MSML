"""Local CLI-backed provider for alpha-lab.

Runs the locally installed agent CLI in non-interactive JSON mode so alpha-lab
can use the real locally configured GPT backend (including xhigh reasoning)
without depending on a direct HTTP API key.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, TextIO

from alpha_lab.provider import Response, StreamEvent, ToolCall

DEFAULT_LOCAL_CLI_COMMAND = "copilot"
LOCAL_CLI_COMMAND_ENV = "ALPHA_LAB_LOCAL_AGENT_CMD"
LOCAL_CLI_ARGS_ENV = "ALPHA_LAB_LOCAL_AGENT_ARGS"
SUPPORTED_REASONING_EFFORTS = {"low", "medium", "high", "xhigh"}
REPORT_CONFIRMATION_CALLS = 2
TOKEN_ESTIMATE_CHARS_PER_TOKEN = 3.5


class _CliStreamState:
    """Incrementally parse the local CLI JSON event stream."""

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt
        self.text_chunks: list[str] = []
        self.final_text = ""
        self.last_assistant_text = ""
        self.response_id = ""
        self.session_id = ""
        self.output_tokens = 0

    def handle_event(self, event: dict[str, Any]) -> str:
        """Consume a single JSON event and return any streamed text delta."""
        event_type = event.get("type", "")
        data = event.get("data", {})

        if event_type == "assistant.message_delta":
            delta = data.get("deltaContent", "")
            if delta:
                self.text_chunks.append(delta)
            return delta

        if event_type == "assistant.message":
            message_id = data.get("messageId", "")
            if message_id:
                self.response_id = message_id

            content = data.get("content", "")
            if isinstance(content, str) and content:
                self.last_assistant_text = content
                if data.get("phase") == "final_answer":
                    self.final_text = content

            output_tokens = data.get("outputTokens")
            if isinstance(output_tokens, int):
                self.output_tokens = max(self.output_tokens, output_tokens)

        if event_type == "result":
            session_id = event.get("sessionId", "")
            if isinstance(session_id, str) and session_id:
                self.session_id = session_id

        return ""

    def build_response(self, *, synthesize_report: bool) -> Response:
        """Build a normalized alpha-lab response after the process exits."""
        streamed_text = "".join(self.text_chunks)
        full_text = self.final_text or streamed_text or self.last_assistant_text
        if not full_text:
            raise RuntimeError("Local CLI backend produced no final answer.")

        if self.final_text and self.final_text.startswith(streamed_text):
            full_text = self.final_text

        output_tokens = self.output_tokens or _estimate_tokens(full_text)
        input_tokens = _estimate_tokens(self.prompt)

        tool_calls: list[ToolCall] = []
        if synthesize_report:
            summary_json = json.dumps({"summary": full_text})
            for index in range(REPORT_CONFIRMATION_CALLS):
                tool_calls.append(
                    ToolCall(
                        call_id=f"local-cli-report-{index + 1}",
                        name="report_to_user",
                        arguments=summary_json,
                    )
                )

        return Response(
            id=self.response_id or self.session_id or f"local-cli-{uuid.uuid4().hex}",
            text=full_text,
            tool_calls=tool_calls,
            has_web_search=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_output_items=[{"role": "assistant", "content": full_text}],
        )


class LocalCLIProvider:
    """Provider backed by the locally installed agent CLI."""

    def __init__(
        self,
        *,
        command: str | None = None,
        working_directory: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        configured_command = (command or os.environ.get(LOCAL_CLI_COMMAND_ENV, "")).strip()
        self._command = configured_command or DEFAULT_LOCAL_CLI_COMMAND
        self._working_directory = str(Path(working_directory or os.getcwd()).resolve())
        self._extra_args = list(extra_args) if extra_args is not None else self._load_extra_args()
        self._validate_command()

    @property
    def openai_client(self) -> None:
        """The local CLI provider does not expose an OpenAI client."""
        return None

    def stream_response(
        self,
        *,
        model: str,
        system: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        reasoning_effort: str,
    ):
        """Stream a response via the local CLI JSON event stream."""
        prompt = self._build_prompt(system, history, tools)
        process = self._start_process(model=model, reasoning_effort=reasoning_effort)
        self._write_prompt(process.stdin, prompt)

        state = _CliStreamState(prompt)
        try:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                event = self._parse_json_line(line)
                if event is None:
                    continue
                delta = state.handle_event(event)
                if delta:
                    yield StreamEvent(type="text_delta", delta=delta)
        finally:
            stderr = self._read_stderr(process.stderr)
            return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(self._format_process_error(return_code, stderr))

        yield StreamEvent(type="done", response=state.build_response(synthesize_report=True))

    def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 4000,
    ) -> str:
        """Run a one-shot completion via the local CLI."""
        del max_tokens  # The local CLI backend does not expose a max-token knob.

        prompt = self._build_prompt(system, messages, tools=[])
        process = self._start_process(model=model, reasoning_effort="medium")
        self._write_prompt(process.stdin, prompt)

        state = _CliStreamState(prompt)
        try:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                event = self._parse_json_line(line)
                if event is None:
                    continue
                state.handle_event(event)
        finally:
            stderr = self._read_stderr(process.stderr)
            return_code = process.wait()

        if return_code != 0:
            raise RuntimeError(self._format_process_error(return_code, stderr))

        return state.build_response(synthesize_report=False).text

    def build_user_items(self, message: str) -> list[dict[str, Any]]:
        """Build chat-style user items for local history."""
        return [{"role": "user", "content": message}]

    def build_tool_result_items(
        self,
        results: list[dict[str, Any]],
        images: list[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build simple tool-result messages for local history."""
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

    def _validate_command(self) -> None:
        """Raise a helpful error if the local CLI command cannot be resolved."""
        if shutil.which(self._command):
            return

        if Path(self._command).exists():
            return

        raise ValueError(
            "Local CLI command not found. Set "
            f"{LOCAL_CLI_COMMAND_ENV} or install '{DEFAULT_LOCAL_CLI_COMMAND}'."
        )

    def _load_extra_args(self) -> list[str]:
        """Load optional additional CLI args from the environment."""
        raw = os.environ.get(LOCAL_CLI_ARGS_ENV, "").strip()
        return shlex.split(raw) if raw else []

    def _resolve_cwd(self) -> str:
        """Return the best cwd for the copilot process.

        The copilot CLI requires running inside a git repository to
        build a compact system prompt.  Outside a repo (e.g. /tmp) the
        instructions can exceed the API's 1 MB limit.

        Strategy: use the configured working_directory if it is inside
        a git tree; otherwise walk up from it to find the nearest git
        root and fall back to HOME as a last resort.
        """
        candidate = Path(self._working_directory)

        # Check if working_directory is inside a git repo
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=str(candidate),
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return str(candidate)
        except (OSError, subprocess.TimeoutExpired):
            pass

        # Fall back to HOME (typically inside a trusted folder)
        home = Path.home()
        if home.exists():
            return str(home)

        return str(candidate)

    def _start_process(
        self,
        *,
        model: str,
        reasoning_effort: str,
    ) -> subprocess.Popen[str]:
        """Spawn the local CLI process."""
        cwd = self._resolve_cwd()
        command = [
            self._command,
            "--model",
            model,
            "--reasoning-effort",
            self._normalize_reasoning_effort(reasoning_effort),
            "--output-format",
            "json",
            "--stream",
            "on",
            "--allow-all-tools",
            "--allow-all-paths",
            "--allow-all-urls",
            "--no-ask-user",
            "--no-custom-instructions",
            "--disable-builtin-mcps",
            "--add-dir",
            self._working_directory,
            *self._extra_args,
        ]

        return subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

    def _build_prompt(
        self,
        system: str,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> str:
        """Render alpha-lab history into a single prompt for the local CLI."""
        tool_names = [tool.get("name", "") for tool in tools if tool.get("type") == "function"]
        tool_line = ", ".join(name for name in tool_names if name) or "(none)"

        transcript: list[str] = []
        for item in history:
            rendered = self._render_history_item(item)
            if rendered:
                transcript.append(rendered)

        history_block = "\n\n".join(transcript) if transcript else "[no prior conversation]"

        return (
            "You are Alpha Lab's local CLI backend.\n"
            "The system instructions below were originally written for alpha-lab's own tool names.\n"
            "Interpret them using the local CLI tools available in this session.\n"
            "\n"
            "Tool mapping guidance:\n"
            "- shell_exec -> bash\n"
            "- read_file -> view\n"
            "- grep_file -> rg\n"
            "- view_image -> view\n"
            "- ask_user is unavailable; proceed autonomously.\n"
            "- report_to_user is handled by the caller after your final answer.\n"
            "- For board/playbook/experiment updates, use bash/sql/file-editing tools directly in the workspace.\n"
            "\n"
            "Do not ask the user clarifying questions.\n"
            "Work until the task is complete, then output only the final user-facing answer as assistant text.\n"
            "\n"
            f"Alpha-lab conceptual tools in this step: {tool_line}\n"
            "\n"
            "## Alpha-lab system instructions\n"
            f"{system}\n"
            "\n"
            "## Conversation history\n"
            f"{history_block}\n"
            "\n"
            "Continue from the latest state and complete the task."
        )

    def _render_history_item(self, item: dict[str, Any]) -> str:
        """Render a provider-native history item into plain prompt text."""
        if "role" in item:
            role = str(item.get("role", "assistant")).upper()
            content = self._render_content(item.get("content", ""))
            if role == "TOOL":
                tool_name = item.get("name", "")
                header = f"TOOL[{tool_name}]" if tool_name else "TOOL"
                return f"{header}:\n{content}"
            return f"{role}:\n{content}"

        item_type = item.get("type", "")
        if item_type == "message":
            role = str(item.get("role", "assistant")).upper()
            content = self._render_content(item.get("content", ""))
            return f"{role}:\n{content}"
        if item_type == "function_call_output":
            content = self._render_content(item.get("output", ""))
            return f"TOOL:\n{content}"
        if item_type == "function_call":
            name = item.get("name", "")
            arguments = item.get("arguments", "")
            return f"ASSISTANT TOOL REQUEST [{name}]:\n{arguments}"
        return ""

    def _render_content(self, content: Any) -> str:
        """Render mixed content blocks into plain text."""
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                    continue
                if not isinstance(part, dict):
                    parts.append(str(part))
                    continue

                part_type = part.get("type", "")
                if part_type in {"text", "input_text", "output_text"}:
                    parts.append(str(part.get("text", "")))
                elif part_type in {"image_url", "input_image"}:
                    parts.append("[image omitted]")
                else:
                    parts.append(json.dumps(part))
            return "\n".join(part for part in parts if part)

        if isinstance(content, dict):
            return json.dumps(content)

        return str(content)

    @staticmethod
    def _normalize_reasoning_effort(reasoning_effort: str) -> str:
        """Normalize alpha-lab effort levels to the local CLI values."""
        normalized = reasoning_effort.strip().lower()
        if normalized == "none":
            return "low"
        if normalized in SUPPORTED_REASONING_EFFORTS:
            return normalized
        raise ValueError(
            f"Unsupported reasoning_effort {reasoning_effort!r}. "
            "Use one of: none, low, medium, high, xhigh."
        )

    @staticmethod
    def _write_prompt(stdin: TextIO | None, prompt: str) -> None:
        """Write the prompt to the subprocess stdin."""
        if stdin is None:
            raise RuntimeError("Local CLI process did not expose stdin.")
        stdin.write(prompt)
        stdin.close()

    @staticmethod
    def _read_stderr(stderr: TextIO | None) -> str:
        """Read stderr safely after the subprocess exits."""
        if stderr is None:
            return ""
        return stderr.read().strip()

    @staticmethod
    def _parse_json_line(line: str) -> dict[str, Any] | None:
        """Parse a single JSONL line, ignoring malformed non-JSON output."""
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _format_process_error(return_code: int, stderr: str) -> str:
        """Build a concise subprocess failure message."""
        detail = stderr or "Local CLI command failed without stderr output."
        return f"Local CLI backend failed (exit {return_code}): {detail}"


def _estimate_tokens(text: str) -> int:
    """Estimate token count when the backend does not report it."""
    if not text:
        return 0
    return max(1, int(len(text) / TOKEN_ESTIMATE_CHARS_PER_TOKEN))
