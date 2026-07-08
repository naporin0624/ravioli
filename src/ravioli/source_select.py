"""引数なし起動時の対話的 Syphon 入力ソース選択。

純粋ロジック層（select_source とタグ付き結果）と questionary の実 prompt を同居させる。
境界は SourcePrompt Protocol。選択の値は index ではなくサーバー名(str)。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import questionary

from ravioli.core.capture import SyphonServerInfo, format_source_line


@dataclass(frozen=True, kw_only=True)
class SourceSelected:
    kind: Literal["selected"] = "selected"
    name: str


@dataclass(frozen=True, kw_only=True)
class SelectionCancelled:
    kind: Literal["cancelled"] = "cancelled"


@dataclass(frozen=True, kw_only=True)
class NoSourcesAvailable:
    kind: Literal["no_sources"] = "no_sources"


@dataclass(frozen=True, kw_only=True)
class StdinNotInteractive:
    kind: Literal["not_interactive"] = "not_interactive"


type SourceSelectionResult = (
    SourceSelected | SelectionCancelled | NoSourcesAvailable | StdinNotInteractive
)


class SourcePrompt(Protocol):
    def __call__(self, servers: Sequence[SyphonServerInfo]) -> str | None:
        """選択されたサーバー名を返す。キャンセルは None。"""
        ...


def select_source(
    *,
    stdin_is_tty: bool,
    list_servers_fn: Callable[[], list[SyphonServerInfo]],
    prompt: SourcePrompt,
) -> SourceSelectionResult:
    """対話選択の前提条件を検査し、prompt の結果を SourceSelectionResult に写像する。"""
    if not stdin_is_tty:
        return StdinNotInteractive()
    servers = list_servers_fn()
    if len(servers) == 0:
        return NoSourcesAvailable()
    selected = prompt(servers)
    if selected is None:
        return SelectionCancelled()
    return SourceSelected(name=selected)


SELECT_MESSAGE = "使用する Syphon 入力ソースを選択してください (↑↓ + Enter)"


def questionary_prompt(servers: Sequence[SyphonServerInfo]) -> str | None:
    """questionary の select UI でソースを選ばせる。Ctrl+C は None（キャンセル）。"""
    choices = [
        questionary.Choice(title=format_source_line(info), value=info.name) for info in servers
    ]
    answer: object = questionary.select(SELECT_MESSAGE, choices=choices).ask()
    if answer is None:
        return None
    if not isinstance(answer, str):
        raise TypeError(f"unexpected selection value from questionary: {answer!r}")
    return answer
