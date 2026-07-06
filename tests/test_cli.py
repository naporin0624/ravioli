from collections.abc import Callable

import pytest
from typer.testing import CliRunner

from ravioli.cli import app
from ravioli.core.capture import (
    WebcamInfo,
    WebcamInfoNamed,
    WebcamInfoProbed,
    format_webcam_line,
)
from ravioli.core.effects.polytrace import SeedSource
from ravioli.core.pipeline import PipelineConfig
from ravioli.webcam_select import (
    CameraSelected,
    NoWebcamsAvailable,
    SelectionCancelled,
    SelectionResult,
    StdinNotInteractive,
    WebcamPrompt,
)

runner = CliRunner()


def test_web_cam_list_prints_found_cameras(monkeypatch) -> None:
    fake_webcams = [
        WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="Logitech StreamCam"),
        WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="OBS Virtual Camera"),
    ]
    monkeypatch.setattr("ravioli.cli.list_webcams", lambda: fake_webcams)

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
    assert "[0] Logitech StreamCam" in result.output
    assert "[1] OBS Virtual Camera" in result.output


def test_web_cam_list_handles_no_cameras(monkeypatch) -> None:
    monkeypatch.setattr("ravioli.cli.list_webcams", lambda: [])

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
    assert "No webcams found." in result.output


def test_format_webcam_line_named() -> None:
    info = WebcamInfoNamed(index=2, backend="AVFOUNDATION", name="Logitech StreamCam")

    assert format_webcam_line(info) == "[2] Logitech StreamCam"


def test_format_webcam_line_probed() -> None:
    info = WebcamInfoProbed(index=2, backend="AVFOUNDATION")

    assert format_webcam_line(info) == "[2] backend=AVFOUNDATION"


def test_run_invokes_pipeline_with_config(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        captured["camera_fps"] = camera_fps
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["2", "--mode", "fill", "--no-gate", "--camera-fps", "30"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.camera_index == 2
    assert config.params.mode.value == "fill"
    assert config.gate_to_persons is False
    assert captured["camera_fps"] == 30.0


def test_run_defaults(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        captured["camera_fps"] = camera_fps
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.camera_index == 0
    assert config.gate_to_persons is True
    assert config.server_name == "ravioli"
    assert captured["camera_fps"] == 60.0  # 60fps ストレッチの既定リクエスト
    assert config.render_fps == 60.0  # render loop の既定 tick レート


def test_run_render_fps_option(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--render-fps", "30"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.render_fps == 30.0


def _fake_selection(result: SelectionResult) -> Callable[..., SelectionResult]:
    def fake_select_webcam(
        *,
        stdin_is_tty: bool,
        list_webcams_fn: Callable[[], list[WebcamInfo]],
        prompt: WebcamPrompt,
    ) -> SelectionResult:
        return result

    return fake_select_webcam


def test_no_args_non_tty_exits_with_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_webcam", _fake_selection(StdinNotInteractive()))

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "stdin is not a terminal" in result.output


def test_no_args_no_webcams_exits_with_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_webcam", _fake_selection(NoWebcamsAvailable()))

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "No webcams found." in result.output


def test_no_args_cancel_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli.select_webcam", _fake_selection(SelectionCancelled()))

    result = runner.invoke(app, [])

    assert result.exit_code == 130
    assert "cancelled" in result.output


def test_no_args_selection_runs_pipeline_with_chosen_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    monkeypatch.setattr("ravioli.cli.select_webcam", _fake_selection(CameraSelected(index=1)))

    result = runner.invoke(app, [])

    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.camera_index == 1


def test_explicit_camera_id_skips_interactive_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_be_called(**kwargs: object) -> SelectionResult:
        raise AssertionError("select_webcam must not be called when camera_id is given")

    monkeypatch.setattr("ravioli.cli.select_webcam", must_not_be_called)
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config, camera_fps: 0)

    result = runner.invoke(app, ["2"])

    assert result.exit_code == 0


def test_web_cam_list_skips_interactive_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_be_called(**kwargs: object) -> SelectionResult:
        raise AssertionError("select_webcam must not be called with --web-cam-list")

    monkeypatch.setattr("ravioli.cli.select_webcam", must_not_be_called)
    monkeypatch.setattr("ravioli.cli.list_webcams", lambda: [])

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0


def test_rotate_option_reaches_pipeline_config(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--rotate", "90"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 90


def test_rotate_defaults_to_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 0


def test_rotate_rejects_invalid_angle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config, camera_fps: 0)
    result = runner.invoke(app, ["0", "--rotate", "45"])
    assert result.exit_code == 2
    assert "45" in result.output


def test_motion_params_reach_polytrace_params(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(
        app,
        [
            "0",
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

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.lfo_rate == 0.98
    assert config.params.lfo_depth == 0.21
    assert config.params.smooth == 0.0
    assert config.params.effect_fps == 0.0


def test_smooth_out_of_range_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config, camera_fps: 0)
    result = runner.invoke(app, ["0", "--smooth", "1.5"])
    assert result.exit_code == 2


def test_seed_and_shade_reach_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--seed", "42", "--shade", "0.5"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 42
    assert config.params.shade == 0.5


def test_seed_and_shade_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 0
    assert config.params.shade == 1.0


def test_seed_source_reaches_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--seed-source", "position"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.POSITION


def test_seed_source_defaults_to_index(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.INDEX
