"""引数なし起動時の対話的 webcam 選択。

純粋ロジック層（select_webcam とタグ付き結果）と、questionary を使った
実 prompt 実装の両方をこのモジュールに置く。両者の境界は WebcamPrompt Protocol。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import questionary

from web_cam_mask.core.capture import WebcamInfo, format_webcam_line


@dataclass(frozen=True, kw_only=True)
class CameraSelected:
    kind: Literal["selected"] = "selected"
    index: int


@dataclass(frozen=True, kw_only=True)
class SelectionCancelled:
    kind: Literal["cancelled"] = "cancelled"


@dataclass(frozen=True, kw_only=True)
class NoWebcamsAvailable:
    kind: Literal["no_webcams"] = "no_webcams"


@dataclass(frozen=True, kw_only=True)
class StdinNotInteractive:
    kind: Literal["not_interactive"] = "not_interactive"


type SelectionResult = (
    CameraSelected | SelectionCancelled | NoWebcamsAvailable | StdinNotInteractive
)


class WebcamPrompt(Protocol):
    def __call__(self, webcams: Sequence[WebcamInfo]) -> int | None:
        """選択された camera index を返す。ユーザーがキャンセルしたら None。"""
        ...


def select_webcam(
    *,
    stdin_is_tty: bool,
    list_webcams_fn: Callable[[], list[WebcamInfo]],
    prompt: WebcamPrompt,
) -> SelectionResult:
    """対話選択の前提条件を検査し、prompt の結果を SelectionResult に写像する。"""
    if not stdin_is_tty:
        return StdinNotInteractive()
    webcams = list_webcams_fn()
    if len(webcams) == 0:
        return NoWebcamsAvailable()
    selected = prompt(webcams)
    if selected is None:
        return SelectionCancelled()
    return CameraSelected(index=selected)


SELECT_MESSAGE = "使用する webcam を選択してください (↑↓ + Enter)"


def questionary_prompt(webcams: Sequence[WebcamInfo]) -> int | None:
    """questionary の select UI で webcam を選ばせる。Ctrl+C は None（キャンセル）。"""
    choices = [
        questionary.Choice(title=format_webcam_line(info), value=info.index) for info in webcams
    ]
    answer: object = questionary.select(SELECT_MESSAGE, choices=choices).ask()
    if answer is None:
        return None
    if not isinstance(answer, int):
        raise TypeError(f"unexpected selection value from questionary: {answer!r}")
    return answer
