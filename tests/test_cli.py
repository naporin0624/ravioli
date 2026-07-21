from collections.abc import Callable

import pytest
import torch
from typer.testing import CliRunner

from ravioli.cli import app
from ravioli.core.capture import SyphonServerInfo
from ravioli.core.effects.polytrace import SeedSource
from ravioli.core.pipeline import PipelineConfig
from ravioli.source_select import (
    NoSourcesAvailable,
    SelectionCancelled,
    SourceSelected,
    SourceSelectionResult,
    StdinNotInteractive,
)

runner = CliRunner()


def test_source_list_prints_found_servers(monkeypatch) -> None:
    servers = [
        SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS"),
        SyphonServerInfo(index=1, uuid="u1", name="Cam", app_name="gemelli"),
    ]
    monkeypatch.setattr("ravioli.cli.list_syphon_servers", lambda: servers)

    result = runner.invoke(app, ["--source-list"])

    assert result.exit_code == 0
    assert "[0] OBS / Main" in result.output
    assert "[1] gemelli / Cam" in result.output


def test_source_list_handles_no_servers(monkeypatch) -> None:
    monkeypatch.setattr("ravioli.cli.list_syphon_servers", lambda: [])

    result = runner.invoke(app, ["--source-list"])

    assert result.exit_code == 0
    assert "No Syphon sources found." in result.output


def test_run_invokes_pipeline_with_config(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--mode", "fill", "--no-gate"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.source_name == "Main"
    assert config.params.mode.value == "fill"
    assert config.gate_to_persons is False


def test_run_defaults(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.source_name == "Main"
    assert config.gate_to_persons is True
    assert config.server_name == "ravioli"
    assert config.render_fps == 60.0


def test_run_render_fps_option(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--render-fps", "30"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.render_fps == 30.0


def _fake_selection(result: SourceSelectionResult) -> Callable[..., SourceSelectionResult]:
    def fake_select_source(**kwargs: object) -> SourceSelectionResult:
        return result

    return fake_select_source


def test_no_args_non_tty_exits_with_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_source", _fake_selection(StdinNotInteractive()))

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "stdin is not a terminal" in result.output


def test_no_args_no_sources_exits_with_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_source", _fake_selection(NoSourcesAvailable()))

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "No Syphon sources found." in result.output


def test_no_args_cancel_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_source", _fake_selection(SelectionCancelled()))

    result = runner.invoke(app, [])

    assert result.exit_code == 130
    assert "cancelled" in result.output


def test_no_args_selection_runs_pipeline_with_chosen_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    monkeypatch.setattr("ravioli.cli.select_source", _fake_selection(SourceSelected(name="Cam")))

    result = runner.invoke(app, [])

    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.source_name == "Cam"


def test_explicit_source_skips_interactive_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_be_called(**kwargs: object) -> SourceSelectionResult:
        raise AssertionError("select_source must not be called when source is given")

    monkeypatch.setattr("ravioli.cli.select_source", must_not_be_called)
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config: 0)

    result = runner.invoke(app, ["Main"])

    assert result.exit_code == 0


def test_source_list_skips_interactive_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_be_called(**kwargs: object) -> SourceSelectionResult:
        raise AssertionError("select_source must not be called with --source-list")

    monkeypatch.setattr("ravioli.cli.select_source", must_not_be_called)
    monkeypatch.setattr("ravioli.cli.list_syphon_servers", lambda: [])

    result = runner.invoke(app, ["--source-list"])

    assert result.exit_code == 0


def test_rotate_option_reaches_pipeline_config(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--rotate", "90"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 90


def test_rotate_defaults_to_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 0


def test_rotate_rejects_invalid_angle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config: 0)
    result = runner.invoke(app, ["Main", "--rotate", "45"])
    assert result.exit_code == 2
    assert "45" in result.output


def test_motion_params_reach_polytrace_params(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(
        app,
        [
            "Main",
            "--lfo-rate",
            "0.5",
            "--lfo-depth",
            "0",
            "--smooth",
            "0.6",
            "--effect-fps",
            "15",
        ],
    )
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.lfo_rate == 0.5
    assert config.params.lfo_depth == 0.0
    assert config.params.smooth == 0.6
    assert config.params.effect_fps == 15.0


def test_motion_params_defaults_preserve_current_behavior(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.lfo_rate == 0.98
    assert config.params.lfo_depth == 0.21
    assert config.params.smooth == 0.0
    assert config.params.effect_fps == 0.0


def test_smooth_out_of_range_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config: 0)
    result = runner.invoke(app, ["Main", "--smooth", "1.5"])
    assert result.exit_code == 2


def test_seed_and_shade_reach_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--seed", "42", "--shade", "0.5"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 42
    assert config.params.shade == 0.5


def test_seed_and_shade_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 0
    assert config.params.shade == 1.0


def test_seed_source_reaches_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--seed-source", "position"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.POSITION


def test_seed_source_defaults_to_index(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.INDEX


def test_device_auto_resolves_to_mps_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.seg_device == "mps"
    assert "seg device: mps" in result.output


def test_device_auto_resolves_to_cpu_when_mps_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.seg_device == "cpu"
    assert "seg device: cpu" in result.output


def test_device_cpu_explicit_ignores_mps_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--device", "cpu"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.seg_device == "cpu"


def test_device_mps_explicit_succeeds_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--device", "mps"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.seg_device == "mps"


def test_device_mps_explicit_exits_1_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config: 0)
    result = runner.invoke(app, ["Main", "--device", "mps"])
    assert result.exit_code == 1
    assert "mps" in result.output
