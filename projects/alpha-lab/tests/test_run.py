"""Tests for the headless runner's phase gating."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import alpha_lab.run as run_mod


def _write_config(path: Path) -> None:
    path.write_text(json.dumps({
        "data_path": ".",
        "description": "Test task",
        "provider": "local_cli",
        "pipeline": {
            "phases": ["phase1", "phase2", "phase3"],
            "phase3": {
                "gpu_ids": [],
                "cpu_enabled": False,
            },
        },
    }))


def _install_fake_runtime(
    monkeypatch,
    workspace: Path,
    *,
    phase2_state: str,
    phase3_events: list[str],
) -> None:
    adapter = types.SimpleNamespace(
        domain_name="test_domain",
        metric=types.SimpleNamespace(primary_metric="score"),
    )

    class FakeAgentLoop:
        def __init__(self, **kwargs) -> None:
            self.workspace = Path(kwargs["context"].workspace)

        def run(self, initial_message: str) -> None:
            del initial_message
            (self.workspace / "learnings.md").write_text("# Learnings\n")
            report_dir = self.workspace / "data_report"
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "schema.md").write_text("# Schema\n")

        def stop(self) -> None:
            return

    class FakePipeline:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def run_phase2(self) -> None:
            return

        def stop(self) -> None:
            return

    class FakeSupervisor:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def validate_adapter(self) -> None:
            return

        def review_phase1(self) -> None:
            return

        def review_phase2(self) -> None:
            return

    class FakeExperimentDB:
        def __init__(self, path: str) -> None:
            self.path = path

    class FakeLocalManager:
        def __init__(self, **kwargs) -> None:
            del kwargs

        def cleanup_all(self) -> None:
            return

    class FakeDispatcher:
        def __init__(self, **kwargs) -> None:
            del kwargs
            phase3_events.append("init")

        def run(self) -> None:
            phase3_events.append("run")

        def stop(self) -> None:
            return

    monkeypatch.setattr(run_mod, "AgentLoop", FakeAgentLoop)
    monkeypatch.setattr(
        run_mod,
        "ContextManager",
        lambda **kwargs: types.SimpleNamespace(workspace=kwargs["workspace"]),
    )
    monkeypatch.setattr(run_mod, "Pipeline", FakePipeline)
    monkeypatch.setattr(run_mod, "detect_phase2_progress", lambda *_args, **_kwargs: phase2_state)

    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.client",
        types.SimpleNamespace(
            get_provider=lambda *_args, **_kwargs: types.SimpleNamespace(openai_client=None),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.phase0",
        types.SimpleNamespace(run_phase0=lambda *_args, **_kwargs: adapter),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.supervisor",
        types.SimpleNamespace(Supervisor=FakeSupervisor),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.experiment_db",
        types.SimpleNamespace(ExperimentDB=FakeExperimentDB),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.dispatcher",
        types.SimpleNamespace(Dispatcher=FakeDispatcher),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.local_cpu",
        types.SimpleNamespace(LocalCPUManager=FakeLocalManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "alpha_lab.local_gpu",
        types.SimpleNamespace(LocalGPUManager=FakeLocalManager),
    )

    workspace.mkdir(parents=True, exist_ok=True)


def test_run_main_skips_phase3_when_phase2_incomplete(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    workspace = tmp_path / "workspace"
    _write_config(config_path)

    phase3_events: list[str] = []
    _install_fake_runtime(
        monkeypatch,
        workspace,
        phase2_state="builder",
        phase3_events=phase3_events,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["alpha-lab-run", "--config", str(config_path), "--workspace", str(workspace)],
    )

    run_mod.run_main()

    assert phase3_events == []


def test_run_main_starts_phase3_when_phase2_complete(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    workspace = tmp_path / "workspace"
    _write_config(config_path)

    phase3_events: list[str] = []
    _install_fake_runtime(
        monkeypatch,
        workspace,
        phase2_state="done",
        phase3_events=phase3_events,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["alpha-lab-run", "--config", str(config_path), "--workspace", str(workspace)],
    )

    run_mod.run_main()

    assert phase3_events == ["init", "run"]
