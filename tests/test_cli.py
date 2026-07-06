from typer.testing import CliRunner

from web_cam_mask.cli import app
from web_cam_mask.core.capture import WebcamInfoNamed, WebcamInfoProbed, format_webcam_line
from web_cam_mask.core.pipeline import PipelineConfig

runner = CliRunner()


def test_web_cam_list_prints_found_cameras(monkeypatch) -> None:
    fake_webcams = [
        WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="Logitech StreamCam"),
        WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="OBS Virtual Camera"),
    ]
    monkeypatch.setattr("web_cam_mask.cli.list_webcams", lambda: fake_webcams)

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
    assert "[0] Logitech StreamCam" in result.output
    assert "[1] OBS Virtual Camera" in result.output


def test_web_cam_list_handles_no_cameras(monkeypatch) -> None:
    monkeypatch.setattr("web_cam_mask.cli.list_webcams", lambda: [])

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

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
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

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.camera_index == 0
    assert config.gate_to_persons is True
    assert config.server_name == "web-cam-mask"
    assert captured["camera_fps"] == 60.0  # 60fps ストレッチの既定リクエスト
    assert config.render_fps == 60.0  # render loop の既定 tick レート


def test_run_render_fps_option(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["--render-fps", "30"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.render_fps == 30.0
