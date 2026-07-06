from collections.abc import Sequence

import pytest

from web_cam_mask.core.capture import WebcamInfo, WebcamInfoNamed
from web_cam_mask.webcam_select import (
    SELECT_MESSAGE,
    CameraSelected,
    NoWebcamsAvailable,
    SelectionCancelled,
    StdinNotInteractive,
    select_webcam,
)

FAKE_WEBCAMS: list[WebcamInfo] = [
    WebcamInfoNamed(index=0, backend="AVFOUNDATION", name="Logitech StreamCam"),
    WebcamInfoNamed(index=1, backend="AVFOUNDATION", name="FaceTime HD Camera"),
]


def test_non_tty_returns_stdin_not_interactive_without_listing() -> None:
    def must_not_be_called() -> list[WebcamInfo]:
        raise AssertionError("list_webcams_fn must not be called when stdin is not a TTY")

    result = select_webcam(
        stdin_is_tty=False,
        list_webcams_fn=must_not_be_called,
        prompt=lambda webcams: 0,
    )

    assert result == StdinNotInteractive()


def test_no_webcams_returns_no_webcams_available() -> None:
    result = select_webcam(
        stdin_is_tty=True,
        list_webcams_fn=lambda: [],
        prompt=lambda webcams: 0,
    )

    assert result == NoWebcamsAvailable()


def test_prompt_choice_returns_camera_selected_with_that_index() -> None:
    result = select_webcam(
        stdin_is_tty=True,
        list_webcams_fn=lambda: FAKE_WEBCAMS,
        prompt=lambda webcams: 1,
    )

    assert result == CameraSelected(index=1)


def test_prompt_receives_the_listed_webcams() -> None:
    seen: list[WebcamInfo] = []

    def recording_prompt(webcams: Sequence[WebcamInfo]) -> int | None:
        seen.extend(webcams)
        return 0

    select_webcam(
        stdin_is_tty=True,
        list_webcams_fn=lambda: FAKE_WEBCAMS,
        prompt=recording_prompt,
    )

    assert seen == FAKE_WEBCAMS


def test_prompt_none_returns_selection_cancelled() -> None:
    result = select_webcam(
        stdin_is_tty=True,
        list_webcams_fn=lambda: FAKE_WEBCAMS,
        prompt=lambda webcams: None,
    )

    assert result == SelectionCancelled()


class FakeQuestion:
    def __init__(self, answer: object) -> None:
        self._answer = answer

    def ask(self) -> object:
        return self._answer


def test_questionary_prompt_builds_choices_and_returns_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    captured: dict[str, object] = {}

    def fake_select(
        message: str, choices: list[questionary.Choice], **kwargs: object
    ) -> FakeQuestion:
        captured["message"] = message
        captured["choices"] = choices
        return FakeQuestion(answer=1)

    monkeypatch.setattr(questionary, "select", fake_select)

    assert questionary_prompt(FAKE_WEBCAMS) == 1
    assert captured["message"] == SELECT_MESSAGE
    choices = captured["choices"]
    assert isinstance(choices, list)
    assert [c.title for c in choices] == [
        "[0] Logitech StreamCam",
        "[1] FaceTime HD Camera",
    ]
    assert [c.value for c in choices] == [0, 1]


def test_questionary_prompt_none_means_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    def fake_select(
        message: str, choices: list[questionary.Choice], **kwargs: object
    ) -> FakeQuestion:
        return FakeQuestion(answer=None)

    monkeypatch.setattr(questionary, "select", fake_select)

    assert questionary_prompt(FAKE_WEBCAMS) is None


def test_questionary_prompt_rejects_non_int_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    def fake_select(
        message: str, choices: list[questionary.Choice], **kwargs: object
    ) -> FakeQuestion:
        return FakeQuestion(answer="oops")

    monkeypatch.setattr(questionary, "select", fake_select)

    with pytest.raises(TypeError):
        questionary_prompt(FAKE_WEBCAMS)
