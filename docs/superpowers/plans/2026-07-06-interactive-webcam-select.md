# Interactive Webcam Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 引数なしで `web-cam-mask` を起動したとき、矢印キーで webcam を選ぶ対話UIを表示し、選択された camera index でパイプラインを起動する。

**Architecture:** 純粋な選択ロジック（tagged union を返す）を新モジュール `webcam_select.py` に置き、questionary 呼び出しは `Protocol` 準拠の prompt 関数として注入する。`cli.py` は `camera_id is None` のとき選択結果を `match` で分岐して exit code に写像する。

**Tech Stack:** Python 3.12 / typer / questionary 2.x（新規依存）/ pytest / pyright strict

**Spec:** `docs/superpowers/specs/2026-07-06-interactive-webcam-select-design.md`

## Global Constraints

- pyright strict を通すこと。`Any` / `cast()` / type-ignore 禁止（`precise-type-modeling`）
- tagged union の分岐は `match` + 末尾 `case _ as unreachable: assert_never(unreachable)`（`branching-modeled-state-with-match`）
- questionary `.ask()` の戻り値（`Any` 相当）は境界で `isinstance` により即パース（`explicit-primitive-conversion`）。bare `if x:` 禁止、`is None` を明示
- 依存追加は `uv add`。テスト実行は `uv run pytest`、型チェックは `uv run pyright`
- 非TTY エラーと 0台エラーは stderr・exit 1。キャンセルは exit 130。`camera_id` 明示時と `--web-cam-list` は挙動変更なし
- コミットメッセージは既存リポジトリの慣習（`feat:` / `test:` プレフィックス、英語1行）に合わせる

---

### Task 1: 選択結果の型と純粋ロジック `select_webcam`

**Files:**
- Create: `src/web_cam_mask/webcam_select.py`
- Test: `tests/test_webcam_select.py`

**Interfaces:**
- Consumes: `web_cam_mask.core.capture` の `WebcamInfo`（`WebcamInfoNamed | WebcamInfoProbed`、`kind` タグ付き frozen dataclass）
- Produces（Task 2, 3 が依存）:
  - `CameraSelected(index: int)` / `SelectionCancelled()` / `NoWebcamsAvailable()` / `StdinNotInteractive()`（すべて frozen dataclass）
  - `type SelectionResult = CameraSelected | SelectionCancelled | NoWebcamsAvailable | StdinNotInteractive`
  - `class WebcamPrompt(Protocol): def __call__(self, webcams: Sequence[WebcamInfo]) -> int | None: ...`
  - `def select_webcam(*, stdin_is_tty: bool, list_webcams_fn: Callable[[], list[WebcamInfo]], prompt: WebcamPrompt) -> SelectionResult`

**注意:** `list_webcams_fn` を callable で受けるのは、非TTY のとき AVFoundation/probe の列挙コストを払わない（遅延評価する）ため。

- [ ] **Step 1: Write the failing tests**

`tests/test_webcam_select.py`:

```python
from web_cam_mask.core.capture import WebcamInfo, WebcamInfoNamed
from web_cam_mask.webcam_select import (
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

    def recording_prompt(webcams) -> int | None:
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_webcam_select.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'web_cam_mask.webcam_select'`

- [ ] **Step 3: Write minimal implementation**

`src/web_cam_mask/webcam_select.py`:

```python
"""引数なし起動時の対話的 webcam 選択（純粋ロジック層）。

questionary 等の実 prompt は WebcamPrompt Protocol として注入する。
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from web_cam_mask.core.capture import WebcamInfo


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


type SelectionResult = CameraSelected | SelectionCancelled | NoWebcamsAvailable | StdinNotInteractive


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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_webcam_select.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Type check**

Run: `uv run pyright src/web_cam_mask/webcam_select.py tests/test_webcam_select.py`
Expected: 0 errors

- [ ] **Step 6: Commit**

```bash
git add src/web_cam_mask/webcam_select.py tests/test_webcam_select.py
git commit -m "feat: add select_webcam pure selection logic with tagged results"
```

---

### Task 2: questionary adapter（実 prompt 実装 + 依存追加）

**Files:**
- Modify: `pyproject.toml`（`uv add questionary` 経由。手編集しない）
- Modify: `src/web_cam_mask/webcam_select.py`（`questionary_prompt` を追加）
- Test: `tests/test_webcam_select.py`（追記）

**Interfaces:**
- Consumes: Task 1 の `WebcamPrompt` 契約、`web_cam_mask.core.capture.format_webcam_line(info: WebcamInfo) -> str`
- Produces（Task 3 が依存）: `def questionary_prompt(webcams: Sequence[WebcamInfo]) -> int | None`

- [ ] **Step 1: Add dependency**

Run: `uv add questionary`
Expected: `questionary` が `pyproject.toml` の `dependencies` に追加され、`uv.lock` が更新される

- [ ] **Step 2: Write the failing tests**

`tests/test_webcam_select.py` に追記:

```python
class FakeQuestion:
    def __init__(self, answer: object) -> None:
        self._answer = answer

    def ask(self) -> object:
        return self._answer


def test_questionary_prompt_builds_choices_and_returns_index(monkeypatch) -> None:
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    captured: dict[str, object] = {}

    def fake_select(message: str, choices: list[questionary.Choice], **kwargs: object) -> FakeQuestion:
        captured["message"] = message
        captured["choices"] = choices
        return FakeQuestion(answer=1)

    monkeypatch.setattr(questionary, "select", fake_select)

    assert questionary_prompt(FAKE_WEBCAMS) == 1
    choices = captured["choices"]
    assert isinstance(choices, list)
    assert [c.title for c in choices] == [
        "[0] Logitech StreamCam",
        "[1] FaceTime HD Camera",
    ]
    assert [c.value for c in choices] == [0, 1]


def test_questionary_prompt_none_means_cancelled(monkeypatch) -> None:
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    monkeypatch.setattr(
        questionary, "select", lambda message, choices, **kwargs: FakeQuestion(answer=None)
    )

    assert questionary_prompt(FAKE_WEBCAMS) is None


def test_questionary_prompt_rejects_non_int_answer(monkeypatch) -> None:
    import pytest
    import questionary

    from web_cam_mask.webcam_select import questionary_prompt

    monkeypatch.setattr(
        questionary, "select", lambda message, choices, **kwargs: FakeQuestion(answer="oops")
    )

    with pytest.raises(TypeError):
        questionary_prompt(FAKE_WEBCAMS)
```

（注: `questionary.Choice.title` は questionary 内部で `FormattedText` 化される場合があるため、
assert が落ちたら `c.title` の実体を確認し、文字列比較を `questionary.Choice(title=...)` に渡した
値の検証に合わせて調整してよい。契約として守るのは「表示ラベル = `format_webcam_line` の出力、
value = `info.index`」であること。）

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_webcam_select.py -v`
Expected: 新規 3 件が FAIL — `ImportError: cannot import name 'questionary_prompt'`

- [ ] **Step 4: Write minimal implementation**

`src/web_cam_mask/webcam_select.py` に追記（import は先頭に統合）:

```python
import questionary

from web_cam_mask.core.capture import WebcamInfo, format_webcam_line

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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_webcam_select.py -v`
Expected: PASS (8 passed)

- [ ] **Step 6: Type check**

Run: `uv run pyright src/web_cam_mask/webcam_select.py tests/test_webcam_select.py`
Expected: 0 errors（questionary は py.typed 同梱。エラーが出た場合は境界パースの範囲で対処し、type-ignore は使わない）

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock src/web_cam_mask/webcam_select.py tests/test_webcam_select.py
git commit -m "feat: add questionary-backed webcam prompt"
```

---

### Task 3: CLI 配線 — 引数なしで対話選択に入る

**Files:**
- Modify: `src/web_cam_mask/cli.py`
- Modify: `tests/test_cli.py`（既存 2 テストの更新 + 新規 4 テスト）

**Interfaces:**
- Consumes: Task 1 の `SelectionResult` 各 variant と `select_webcam`、Task 2 の `questionary_prompt`
- Produces: CLI 挙動 — `camera_id` なし & 非TTY → exit 1 / 0台 → exit 1 / キャンセル → exit 130 / 選択 → その index で起動

- [ ] **Step 1: Update the two existing tests that relied on no-arg launch**

`tests/test_cli.py` の `test_run_defaults` と `test_run_render_fps_option` は
「引数なし = camera 0 で即起動」に依存している。明示的に `"0"` を渡す形に更新する:

```python
    result = runner.invoke(app, ["0"])
```

```python
    result = runner.invoke(app, ["0", "--render-fps", "30"])
```

（`test_run_defaults` 内の `assert config.camera_index == 0` はそのまま生きる）

- [ ] **Step 2: Write the failing tests**

`tests/test_cli.py` に追記:

```python
from web_cam_mask.webcam_select import (
    CameraSelected,
    NoWebcamsAvailable,
    SelectionCancelled,
    StdinNotInteractive,
)


def _fake_selection(result):
    def fake_select_webcam(*, stdin_is_tty, list_webcams_fn, prompt):
        return result

    return fake_select_webcam


def test_no_args_non_tty_exits_with_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "web_cam_mask.cli.select_webcam", _fake_selection(StdinNotInteractive())
    )

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "camera" in result.output


def test_no_args_no_webcams_exits_with_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "web_cam_mask.cli.select_webcam", _fake_selection(NoWebcamsAvailable())
    )

    result = runner.invoke(app, [])

    assert result.exit_code == 1
    assert "No webcams found." in result.output


def test_no_args_cancel_exits_130(monkeypatch) -> None:
    monkeypatch.setattr(
        "web_cam_mask.cli.select_webcam", _fake_selection(SelectionCancelled())
    )

    result = runner.invoke(app, [])

    assert result.exit_code == 130
    assert "cancelled" in result.output


def test_no_args_selection_runs_pipeline_with_chosen_index(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    monkeypatch.setattr(
        "web_cam_mask.cli.select_webcam", _fake_selection(CameraSelected(index=1))
    )

    result = runner.invoke(app, [])

    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.camera_index == 1


def test_explicit_camera_id_skips_interactive_selection(monkeypatch) -> None:
    def must_not_be_called(**kwargs):
        raise AssertionError("select_webcam must not be called when camera_id is given")

    monkeypatch.setattr("web_cam_mask.cli.select_webcam", must_not_be_called)
    monkeypatch.setattr("web_cam_mask.cli._run_headless", lambda config, camera_fps: 0)

    result = runner.invoke(app, ["2"])

    assert result.exit_code == 0


def test_web_cam_list_skips_interactive_selection(monkeypatch) -> None:
    def must_not_be_called(**kwargs):
        raise AssertionError("select_webcam must not be called with --web-cam-list")

    monkeypatch.setattr("web_cam_mask.cli.select_webcam", must_not_be_called)
    monkeypatch.setattr("web_cam_mask.cli.list_webcams", lambda: [])

    result = runner.invoke(app, ["--web-cam-list"])

    assert result.exit_code == 0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 新規テストが FAIL（`ImportError` または `AttributeError: web_cam_mask.cli has no attribute 'select_webcam'`）。更新済みの既存テスト 2 件は PASS のまま

- [ ] **Step 4: Wire the CLI**

`src/web_cam_mask/cli.py` — import 追加:

```python
from web_cam_mask.webcam_select import (
    CameraSelected,
    NoWebcamsAvailable,
    SelectionCancelled,
    StdinNotInteractive,
    questionary_prompt,
    select_webcam,
)
```

`main()` の本文で、`--web-cam-list` の早期 return の直後に camera index の解決を入れる:

```python
    if web_cam_list:
        _print_webcam_list()
        return
    if camera_id is None:
        selection = select_webcam(
            stdin_is_tty=sys.stdin.isatty(),
            list_webcams_fn=list_webcams,
            prompt=questionary_prompt,
        )
        match selection:
            case StdinNotInteractive():
                typer.echo(
                    "no camera_id given and stdin is not a terminal; "
                    "pass a camera index (see --web-cam-list)",
                    err=True,
                )
                raise typer.Exit(code=1)
            case NoWebcamsAvailable():
                typer.echo("No webcams found.", err=True)
                raise typer.Exit(code=1)
            case SelectionCancelled():
                typer.echo("cancelled")
                raise typer.Exit(code=130)
            case CameraSelected(index=selected_index):
                resolved_camera_index = selected_index
            case _ as unreachable:
                assert_never(unreachable)
    else:
        resolved_camera_index = camera_id
```

`PipelineConfig` 構築の `camera_index=camera_id if camera_id is not None else 0` を
`camera_index=resolved_camera_index` に置き換える。

- [ ] **Step 5: Run the full test suite**

Run: `uv run pytest`
Expected: 全件 PASS（既存 249 + 新規 ≈ 260）

- [ ] **Step 6: Type check + lint**

Run: `uv run pyright src tests`
Expected: 0 errors

- [ ] **Step 7: Commit**

```bash
git add src/web_cam_mask/cli.py tests/test_cli.py
git commit -m "feat: interactive webcam selection when launched without camera_id"
```

---

### Task 4: 実機での動作確認

**Files:** なし（検証のみ）

- [ ] **Step 1: 対話UIの目視確認**

Run（実TTYで）: `uv run web-cam-mask`
Expected: カメラ名つきの選択UIが出て、↑↓ + Enter で選んだカメラでパイプラインが起動する（Ctrl+C で停止）

- [ ] **Step 2: キャンセル動作の確認**

Run: `uv run web-cam-mask` → 選択UIで Ctrl+C → `echo $?`
Expected: `cancelled` が表示され exit code `130`

- [ ] **Step 3: 非TTY の確認**

Run: `echo "" | uv run web-cam-mask; echo $?`
Expected: stderr にメッセージ、exit code `1`

- [ ] **Step 4: 回帰確認**

Run: `uv run web-cam-mask --web-cam-list` と `uv run web-cam-mask 0 --render-fps 30`（数秒で Ctrl+C）
Expected: 一覧表示 / 即起動とも従来どおり
