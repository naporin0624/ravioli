from typer.testing import CliRunner

from web_cam_mask import camera
from web_cam_mask.camera import WebcamInfo, format_webcam_line
from web_cam_mask.cli import app

runner = CliRunner()


def test_web_cam_list_prints_found_cameras(monkeypatch) -> None:
    fake_webcams = [
        WebcamInfo(index=0, backend="AVFOUNDATION"),
        WebcamInfo(index=1, backend="AVFOUNDATION"),
    ]
    monkeypatch.setattr(camera, "list_webcams", lambda: fake_webcams)

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
    assert "[0] backend=AVFOUNDATION" in result.output
    assert "[1] backend=AVFOUNDATION" in result.output


def test_web_cam_list_handles_no_cameras(monkeypatch) -> None:
    monkeypatch.setattr(camera, "list_webcams", lambda: [])

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
    assert "No webcams found." in result.output


def test_camera_id_prints_gui_placeholder() -> None:
    result = runner.invoke(app, ["3"])

    assert result.exit_code == 0
    assert "GUI not implemented yet" in result.output
    assert "camera_id=3" in result.output


def test_format_webcam_line() -> None:
    info = WebcamInfo(index=2, backend="AVFOUNDATION")

    assert format_webcam_line(info) == "[2] backend=AVFOUNDATION"
