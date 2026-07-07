# Windows Spout 出力 sink Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Windows で `create_sink()` が Syphon の代わりに動作する `SpoutSink` を返し、同じ RGBA フレームを Spout で共有出力できるようにする（macOS の Syphon 挙動は不変）。

**Architecture:** 既存の `FrameSink` Protocol / `create_sink` ファクトリ抽象を流用する。プラットフォーム固有ライブラリ（syphon / SpoutGL）は各コードパス内で遅延 import し、モジュールがどちらの OS でも import できるようにする。`SpoutSink` は `SpoutGL.SpoutSender` を薄くラップし、組み込みの `createOpenGL()`（非表示ウィンドウ WGL コンテキスト）でメインスレッド上にコンテキストを持ち、`sendImage` でピクセルバッファを送る。

**Tech Stack:** Python 3.12, uv, SpoutGL 0.1.1 (win32-only wheel, 導入済み), OpenCV, pytest, pyright(strict), ruff。検証は OBS + Spout2 plugin。

## Global Constraints

- t-wada TDD（red → green → refactor）。各タスクはテスト先行。
- SpoutGL は型スタブ・`py.typed` 非同梱、かつ win32-only（macOS 未インストール）。`import SpoutGL` には `# pyright: ignore[reportMissingTypeStubs, reportMissingImports]` を付ける（Windows ではスタブ無し=reportMissingTypeStubs、macOS では未解決=reportMissingImports が出るため、両方 ignore して両 OS で pyright green にする。`reportUnnecessaryTypeIgnoreComment` は off なので不要側の ignore は警告にならない — 実測確認済み）。ローカル .pyi は作らない（ステークホルダー決定）。macOS CI が pyright の source of truth。既存 syphon コードの Windows 上での未解決エラーは pre-existing で本 feature の対象外。
- SpoutGL 未バインドにつき参照禁止: `setSenderFormat`, `holdFps`。
- `sendImage` の引数は位置順 `(pixels, width, height, glFormat, invert, hostFbo)`。`glFormat=SpoutGL.enums.GL_RGBA`（=6408）、`hostFbo=0`。RGBA/uint8/C-contiguous フレームをそのまま渡す（チャネル入替・flipud 不要）。
- WGL コンテキストはスレッドアフィニティを持つ: `createOpenGL` / `sendImage` / `closeOpenGL` は同一スレッド（= render loop のメインスレッド）で呼ぶ。
- 命名は 3 単語以内（`three-word-naming` skill）。外部 API のメソッド名（camelCase の setSenderName 等）は SpoutGL を構造的にミラーするため例外。
- 分岐は `match` + 末尾 `case _ as unreachable: assert_never(unreachable)` を維持（`branching-modeled-state-with-match` skill）。
- 勝手に commit しない方針だが、本計画では各タスク末尾の commit はステークホルダー承認済み（実装完了後 difit レビュー）。
- 検証コマンド: テスト `uv run pytest`、型 `uv run pyright`、lint `uv run ruff check`。

## File Structure

- `pocs/poc6_camera_to_spout.py` — **新規**。実機検証用スタンドアロン PoC。`core` に依存しない。SpoutGL 直叩き。
- `src/ravioli/core/sink.py` — **改修**。(a) syphon import を遅延化、(b) `SpoutSenderLike` Protocol と `SpoutSink` を追加、(c) `create_sink` に win32 分岐と union 拡張。
- `src/ravioli/cli.py` — **改修**。`match sink_result` に `SpoutSink` ケースを追加、import 追加。
- `tests/core/test_sink.py` — **改修**。import 可能性テスト・`SpoutSink`・win32 dispatch のテストを追加。

---

## Task 1: PoC で SpoutGL 実機挙動と向きを確定する

PoC ファースト（プロジェクト規約）。`core` を触る前に、SpoutGL の送信が動くこと・`invert` の正しい値を OBS で目視確認する。これは pytest ではなく手動検証タスク。

**Files:**
- Create: `pocs/poc6_camera_to_spout.py`

**Interfaces:**
- Consumes: SpoutGL 0.1.1（導入済み）, OpenCV。
- Produces: 実機確定値 — 正立表示となる `invert` 値（bool）と、`sendImage` の戻り挙動。この結果を Task 3/4 の既定 `invert` マッピングへ反映する。

- [ ] **Step 1: PoC スクリプトを作成**

```python
"""PoC 6: webcam capture published to Spout via SpoutGL sendImage (no ML).

検証項目:
  1. createOpenGL() + sendImage ループが動き、sendImage が False を返し続けない。
  2. OBS + Spout2 plugin の Spout source で映像が正立表示される（invert 値の確定）。
  3. 解像度が変わっても送信が継続する。
実行: uv run python pocs/poc6_camera_to_spout.py --camera-index 0 --invert/--no-invert
Ctrl+C で終了。OBS 側は Spout2 Capture source を追加し、Sender を "poc6-spout" に。
"""

import sys
import time
from typing import Annotated

import cv2
import numpy as np
import SpoutGL  # pyright: ignore[reportMissingTypeStubs]
import typer

SENDER_NAME = "poc6-spout"
FPS_REPORT_INTERVAL_S = 2.0

app = typer.Typer(add_completion=False)


@app.command()
def main(
    camera_index: Annotated[int, typer.Option(help="cv2 camera index")] = 0,
    invert: Annotated[bool, typer.Option(help="sendImage bInvert flag")] = False,
) -> int:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        typer.echo(f"failed to open camera {camera_index}", err=True)
        return 1
    sender = SpoutGL.SpoutSender()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    created = sender.createOpenGL()  # pyright: ignore[reportUnknownMemberType]
    typer.echo(f"createOpenGL -> {created}")
    sender.setSenderName(SENDER_NAME)  # pyright: ignore[reportUnknownMemberType]
    frames = 0
    ok_sends = 0
    last_report = time.monotonic()
    try:
        while True:
            read_ok, frame_bgr = capture.read()
            if not read_ok:
                continue
            rgba = np.ascontiguousarray(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA), dtype=np.uint8
            )
            height, width = rgba.shape[0], rgba.shape[1]
            sent = sender.sendImage(  # pyright: ignore[reportUnknownMemberType]
                rgba, width, height, SpoutGL.enums.GL_RGBA, invert, 0
            )
            frames += 1
            if sent:
                ok_sends += 1
            now = time.monotonic()
            if now - last_report >= FPS_REPORT_INTERVAL_S:
                typer.echo(
                    f"frames={frames} ok_sends={ok_sends} "
                    f"size={width}x{height} invert={invert}"
                )
                last_report = now
    except KeyboardInterrupt:
        typer.echo("interrupted")
    finally:
        sender.releaseSender()  # pyright: ignore[reportUnknownMemberType]
        sender.closeOpenGL()  # pyright: ignore[reportUnknownMemberType]
        capture.release()
    return 0


if __name__ == "__main__":
    sys.exit(app())
```

- [ ] **Step 2: 型・lint を通す**

Run: `uv run pyright pocs/poc6_camera_to_spout.py` および `uv run ruff check pocs/poc6_camera_to_spout.py`
Expected: エラーなし（`pyright: ignore` で SpoutGL 未型付けを抑制済み）。

- [ ] **Step 3: 実機で実行し OBS で確認**

Run: `uv run python pocs/poc6_camera_to_spout.py --camera-index 0 --no-invert`
OBS で Spout2 Capture source（Sender: `poc6-spout`）を追加。
Expected:
- コンソールに `createOpenGL -> True` と `ok_sends` が毎レポート増加（False で張り付かない）。
- OBS に webcam 映像が表示される。**上下の向きを記録する**。
- 上下反転していたら `--invert` を付けて再実行し、正立になる方の値を確定。

- [ ] **Step 4: 確定値を記録**

正立となる `invert` 値をこの計画のメモとして残す（Task 3/4 で使用）。既定の仮説は
`--no-invert`（`invert=False`）で正立。Ctrl+C で終了。

- [ ] **Step 5: Commit**

```bash
git add pocs/poc6_camera_to_spout.py
git commit -m "poc: webcam を SpoutGL sendImage で Spout 送信し OBS で向きを検証"
```

---

## Task 2: sink.py の syphon import を遅延化して Windows で import 可能にする

現状 `sink.py:7` の module-top `from syphon import ...` が Windows で `ModuleNotFoundError` を起こし、`core` パッケージ全体が import できない。syphon の import を各コードパスへ移し、型参照は `TYPE_CHECKING` 下に置く。macOS の実行時挙動は不変。

**Files:**
- Modify: `src/ravioli/core/sink.py`
- Test: `tests/core/test_sink.py`

**Interfaces:**
- Consumes: なし（既存 API 維持）。
- Produces: `import ravioli.core.sink` が syphon 非導入環境（Windows）でも成功する。`create_sink` / `SyphonSink` / `UnsupportedPlatform` / `_should_recreate_texture` のシグネチャは不変。

- [ ] **Step 1: Windows で現状 import が失敗することを確認（red の起点）**

Run: `uv run python -c "import ravioli.core.sink"`
Expected: `ModuleNotFoundError: No module named 'syphon'`（この状態を解消するのが本タスク）。

- [ ] **Step 2: import 可能性テストを追加（失敗する）**

`tests/core/test_sink.py` の末尾に追記:

```python
class TestModuleImportsWithoutSyphon:
    def test_module_exposes_public_api(self) -> None:
        import ravioli.core.sink as sink_module

        assert hasattr(sink_module, "create_sink")
        assert hasattr(sink_module, "SyphonSink")
        assert hasattr(sink_module, "UnsupportedPlatform")
```

- [ ] **Step 3: テストが失敗することを確認**

Run: `uv run pytest tests/core/test_sink.py -q`
Expected: collection 段階で `ModuleNotFoundError: No module named 'syphon'`（import 自体が失敗）。

- [ ] **Step 4: sink.py を遅延 import へ改修**

`src/ravioli/core/sink.py` の冒頭（docstring 〜 import ブロック）を次に置換:

```python
"""Output sink: publishes RGBA frames to a platform texture-sharing server.

macOS は Syphon(Metal)、Windows は Spout(SpoutGL/OpenGL) を使う。両プラット
フォーム固有ライブラリは各コードパス内で遅延 import する — こうすることで、
どちらか一方しか入っていない OS でもこのモジュール自体は import できる。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ravioli.core.frames import RgbaFrame

if TYPE_CHECKING:
    from syphon import SyphonMetalServer, SyphonServerDirectory

RUN_LOOP_PUMP_INTERVAL_S = 0.001
```

`_ensure_texture` 内の `create_mtl_texture` を遅延 import に:

```python
def _ensure_texture(
    texture: MetalTexture | None, device: object, width: int, height: int
) -> MetalTexture:
    if texture is not None and not _should_recreate_texture(texture, width, height):
        return texture
    from syphon.utils.raw import create_mtl_texture  # pyright: ignore[reportMissingTypeStubs]

    created: MetalTexture = create_mtl_texture(device, width, height)
    return created
```

`_make_run_loop_pump` 内の `SyphonServerDirectory` を遅延 import に:

```python
def _make_run_loop_pump() -> SyphonServerDirectory:
    """Build a helper whose update_run_loop() briefly processes pending Cocoa events.

    Syphon discovery uses distributed notifications: without run-loop iterations the
    server never answers directory announce requests and stays invisible to clients.
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    pump = SyphonServerDirectory()
    pump.run_loop_interval = RUN_LOOP_PUMP_INTERVAL_S
    return pump
```

`SyphonSink.publish` 内の `copy_image_to_mtl_texture` を遅延 import に:

```python
    def publish(self, frame_rgba: RgbaFrame) -> None:
        from syphon.utils.numpy import copy_image_to_mtl_texture  # pyright: ignore[reportMissingTypeStubs]

        height, width = frame_rgba.shape[0], frame_rgba.shape[1]
        self._texture = _ensure_texture(
            self._texture,
            self._server.device,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            width,
            height,
        )
        copy_image_to_mtl_texture(frame_rgba, self._texture)
        self._server.publish_frame_texture(self._texture, is_flipped=self._flip)
        # Required every publish, not just on discovery: see _make_run_loop_pump.
        self._run_loop_pump.update_run_loop()
```

`create_sink` の darwin 分岐を遅延 import に（union / 他分岐は Task 4 で変更するので、ここでは darwin の import 位置のみ修正）:

```python
def create_sink(
    server_name: str, *, flip: bool = True, platform: str = sys.platform
) -> SinkCreateResult:
    if platform != "darwin":
        return UnsupportedPlatform(platform=platform)
    from syphon import SyphonMetalServer  # pyright: ignore[reportMissingTypeStubs]

    server = SyphonMetalServer(server_name)
    return SyphonSink(server=server, flip=flip)
```

（`SyphonSink.__init__` の `server: SyphonMetalServer` 注釈は `from __future__ import annotations` により文字列化され、`TYPE_CHECKING` import で pyright が解決する。実行時 import は不要。）

- [ ] **Step 5: テストが通ることを確認**

Run: `uv run pytest tests/core/test_sink.py -q`
Expected: PASS（import 成功 + 既存 dispatch テスト green）。

- [ ] **Step 6: 型・lint・全体テスト**

Run: `uv run pyright src/ravioli/core/sink.py` / `uv run ruff check src/ravioli/core/sink.py` / `uv run pytest -q`
Expected: すべて green。これで Windows でも `core` が import できる。

- [ ] **Step 7: Commit**

```bash
git add src/ravioli/core/sink.py tests/core/test_sink.py
git commit -m "refactor: sink の syphon import を遅延化し Windows で import 可能にする"
```

---

## Task 3: SpoutSenderLike Protocol と SpoutSink を追加する

`SpoutGL.SpoutSender` の使用面だけを Protocol で表し、`SpoutSink` をその Protocol に対して実装する。テストは fake sender で行い、SpoutGL 実体・WGL には触れない。

**Files:**
- Modify: `src/ravioli/core/sink.py`
- Test: `tests/core/test_sink.py`

**Interfaces:**
- Consumes: `RgbaFrame`（既存）。
- Produces:
  - `class SpoutSenderLike(Protocol)`: `setSenderName(name: str) -> None`, `createOpenGL() -> bool`, `sendImage(pixels: RgbaFrame, width: int, height: int, gl_format: int, invert: bool, host_fbo: int) -> bool`, `releaseSender() -> None`, `closeOpenGL() -> bool`。
  - `class SpoutSink`: `__init__(self, sender: SpoutSenderLike, *, gl_format: int, invert: bool = False)`, `publish(self, frame_rgba: RgbaFrame) -> None`, `close(self) -> None`。`FrameSink` Protocol を構造的に満たす。

- [ ] **Step 1: SpoutSink の publish/close テストを追加（失敗する）**

`tests/core/test_sink.py` の import 行を更新し、fake とテストを追加:

```python
import numpy as np

from ravioli.core.sink import (
    SpoutSink,
    UnsupportedPlatform,
    _should_recreate_texture,
    create_sink,
)


class FakeSpoutSender:
    def __init__(self) -> None:
        self.name: str | None = None
        self.created = False
        self.closed = False
        self.released = False
        self.calls: list[str] = []
        self.send_args: list[tuple[int, int, int, bool, int]] = []

    def setSenderName(self, name: str) -> None:
        self.name = name

    def createOpenGL(self) -> bool:
        self.created = True
        self.calls.append("createOpenGL")
        return True

    def sendImage(
        self,
        pixels: object,
        width: int,
        height: int,
        gl_format: int,
        invert: bool,
        host_fbo: int,
    ) -> bool:
        self.send_args.append((width, height, gl_format, invert, host_fbo))
        return True

    def releaseSender(self) -> None:
        self.released = True
        self.calls.append("releaseSender")

    def closeOpenGL(self) -> bool:
        self.closed = True
        self.calls.append("closeOpenGL")
        return True


class TestSpoutSink:
    def test_publish_sends_image_with_frame_dimensions(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408, invert=False)
        frame = np.zeros((50, 100, 4), dtype=np.uint8)  # H=50, W=100, RGBA

        sink.publish(frame)

        assert sender.send_args == [(100, 50, 6408, False, 0)]

    def test_publish_forwards_invert_flag(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408, invert=True)
        frame = np.zeros((8, 8, 4), dtype=np.uint8)

        sink.publish(frame)

        assert sender.send_args[0][3] is True

    def test_close_releases_then_closes_context(self) -> None:
        sender = FakeSpoutSender()
        sink = SpoutSink(sender=sender, gl_format=6408)

        sink.close()

        assert sender.calls == ["releaseSender", "closeOpenGL"]
```

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/core/test_sink.py -k SpoutSink -q`
Expected: FAIL（`ImportError: cannot import name 'SpoutSink'`）。

- [ ] **Step 3: SpoutSenderLike と SpoutSink を実装**

`src/ravioli/core/sink.py` の `UnsupportedPlatform` 定義の直前（`SyphonSink` の後）に追加:

```python
class SpoutSenderLike(Protocol):
    """The slice of SpoutGL.SpoutSender surface this module relies on.

    Method names mirror SpoutGL's pybind bindings (camelCase) so a real
    SpoutSender structurally satisfies this Protocol.
    """

    def setSenderName(self, name: str) -> None: ...

    def createOpenGL(self) -> bool: ...

    def sendImage(
        self,
        pixels: RgbaFrame,
        width: int,
        height: int,
        gl_format: int,
        invert: bool,
        host_fbo: int,
    ) -> bool: ...

    def releaseSender(self) -> None: ...

    def closeOpenGL(self) -> bool: ...


class SpoutSink:
    """Publishes RGBA frames to a Spout sender via SpoutGL sendImage.

    The WGL context (created by the caller via createOpenGL) has thread
    affinity, so publish() must run on the same thread that built the sender.
    gl_format is resolved once at construction to avoid importing SpoutGL per
    frame; invert is the sendImage bInvert flag (see PoC-confirmed value).
    """

    def __init__(
        self, sender: SpoutSenderLike, *, gl_format: int, invert: bool = False
    ) -> None:
        self._sender = sender
        self._gl_format = gl_format
        self._invert = invert

    def publish(self, frame_rgba: RgbaFrame) -> None:
        height, width = frame_rgba.shape[0], frame_rgba.shape[1]
        self._sender.sendImage(
            frame_rgba, width, height, self._gl_format, self._invert, 0
        )

    def close(self) -> None:
        self._sender.releaseSender()
        self._sender.closeOpenGL()
```

- [ ] **Step 4: テストが通ることを確認**

Run: `uv run pytest tests/core/test_sink.py -k SpoutSink -q`
Expected: PASS（3 件）。

- [ ] **Step 5: 型・lint**

Run: `uv run pyright src/ravioli/core/sink.py tests/core/test_sink.py` / `uv run ruff check src/ravioli/core/sink.py tests/core/test_sink.py`
Expected: エラーなし。

- [ ] **Step 6: Commit**

```bash
git add src/ravioli/core/sink.py tests/core/test_sink.py
git commit -m "feat: SpoutSink と SpoutSenderLike Protocol を追加(sendImage 送信)"
```

---

## Task 4: create_sink に win32 分岐を追加し union を拡張する

`create_sink` を darwin / win32 / その他 の 3 分岐にし、win32 は実 SpoutSender を組み立てて `SpoutSink` を返す。実体組み立ては `_open_spout_sink` に切り出し、dispatch テストは monkeypatch で SpoutGL/WGL に触れずに検証する。`invert = not flip`（flip=True → invert=False → 正立、PoC で確定した値に合わせる）。

**Files:**
- Modify: `src/ravioli/core/sink.py`
- Test: `tests/core/test_sink.py`

**Interfaces:**
- Consumes: `SpoutSink`, `SpoutSenderLike`（Task 3）。
- Produces:
  - `type SinkCreateResult = SyphonSink | SpoutSink | UnsupportedPlatform`。
  - `_open_spout_sink(server_name: str, *, invert: bool) -> SpoutSink`（実 SpoutGL を生成）。
  - `create_sink(server_name, *, flip=True, platform=sys.platform) -> SinkCreateResult`。win32 で `SpoutSink` を返す。

- [ ] **Step 1: win32 dispatch テストを追加（失敗する）**

`tests/core/test_sink.py` の `TestCreateSink` に追記:

```python
    def test_win32_platform_creates_spout_sink(self, monkeypatch) -> None:  # noqa: ANN001
        import ravioli.core.sink as sink_module

        captured: dict[str, object] = {}

        def fake_open(server_name: str, *, invert: bool) -> SpoutSink:
            captured["server_name"] = server_name
            captured["invert"] = invert
            return SpoutSink(sender=FakeSpoutSender(), gl_format=6408, invert=invert)

        monkeypatch.setattr(sink_module, "_open_spout_sink", fake_open)

        result = create_sink("test-server", platform="win32", flip=True)

        assert isinstance(result, SpoutSink)
        assert captured == {"server_name": "test-server", "invert": False}

    def test_other_platform_still_unsupported(self) -> None:
        result = create_sink("test-server", platform="linux")

        assert isinstance(result, UnsupportedPlatform)
        assert result.platform == "linux"
```

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/core/test_sink.py -k "win32 or other_platform" -q`
Expected: FAIL（`AttributeError: ... has no attribute '_open_spout_sink'`）。

- [ ] **Step 3: _open_spout_sink と 3 分岐 create_sink を実装**

`src/ravioli/core/sink.py` の `SinkCreateResult` の型定義を更新:

```python
type SinkCreateResult = SyphonSink | SpoutSink | UnsupportedPlatform
```

`create_sink` を次に置換し、`_open_spout_sink` を直前に追加:

```python
# SpoutGL は win32-only。macOS では未インストールなので import に reportMissingImports、
# Windows では resolve するがスタブ無しで reportMissingTypeStubs が出る。両方を ignore して
# どちらの OS でも pyright green にする（reportUnnecessaryTypeIgnoreComment は off なので、
# 片方の rule が発火しないプラットフォームでも unnecessary 警告は出ない — 実測確認済み）。
def _open_spout_sink(server_name: str, *, invert: bool) -> SpoutSink:
    import SpoutGL  # pyright: ignore[reportMissingTypeStubs, reportMissingImports]

    sender = SpoutGL.SpoutSender()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    # createOpenGL は sendImage の前に、publish と同じスレッド上で呼ぶ必要がある。
    sender.createOpenGL()  # pyright: ignore[reportUnknownMemberType]
    sender.setSenderName(server_name)  # pyright: ignore[reportUnknownMemberType]
    gl_rgba: int = SpoutGL.enums.GL_RGBA  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    return SpoutSink(sender=sender, gl_format=gl_rgba, invert=invert)


def create_sink(
    server_name: str, *, flip: bool = True, platform: str = sys.platform
) -> SinkCreateResult:
    if platform == "darwin":
        from syphon import SyphonMetalServer  # pyright: ignore[reportMissingTypeStubs]

        server = SyphonMetalServer(server_name)
        return SyphonSink(server=server, flip=flip)
    if platform == "win32":
        # flip(=Syphon 基準の「正立にする」) を Spout の bInvert 意味へ変換。
        # PoC6 で invert=False が正立と確定 → flip=True を invert=False に対応させる。
        return _open_spout_sink(server_name, invert=not flip)
    return UnsupportedPlatform(platform=platform)
```

- [ ] **Step 4: テストが通ることを確認**

Run: `uv run pytest tests/core/test_sink.py -q`
Expected: PASS（全件）。

- [ ] **Step 5: 型・lint**

Run: `uv run pyright src/ravioli/core/sink.py tests/core/test_sink.py` / `uv run ruff check src/ravioli/core/sink.py tests/core/test_sink.py`
Expected: エラーなし。

- [ ] **Step 6: Commit**

```bash
git add src/ravioli/core/sink.py tests/core/test_sink.py
git commit -m "feat: create_sink に win32(Spout) 分岐を追加し union を拡張"
```

---

## Task 5: cli.py の match に SpoutSink ケースを追加する

`create_sink` の union が `SpoutSink` を含むようになったため、`cli.py` の `match sink_result` に `SpoutSink` ケースを追加して網羅性（`assert_never`）を保つ。

**Files:**
- Modify: `src/ravioli/cli.py`

**Interfaces:**
- Consumes: `SpoutSink`（Task 4 で union に追加）。
- Produces: Windows 実行時、`create_sink` が返す `SpoutSink` を pipeline に渡し、`finally` で `sink.close()` する（既存フロー流用）。

- [ ] **Step 1: pyright で網羅性エラーを確認（red の起点）**

Run: `uv run pyright src/ravioli/cli.py`
Expected: `match` の対象に `SpoutSink` があるが対応 case がなく、`_ as unreachable` に `SpoutSink` が流れて `assert_never` の引数型が `SpoutSink` になる旨のエラー。

- [ ] **Step 2: import に SpoutSink を追加**

`src/ravioli/cli.py` の sink 関連 import（`from ravioli.core.sink import ...`）に `SpoutSink` を追加する。例:

```python
from ravioli.core.sink import (
    SpoutSink,
    SyphonSink,
    UnsupportedPlatform,
    create_sink,
)
```

（既存の import 形に合わせる。単一行 import なら `SpoutSink` を足すだけ。）

- [ ] **Step 3: match に SpoutSink ケースを追加**

`cli.py:92-99` の `match sink_result` を次に置換:

```python
        match sink_result:
            case UnsupportedPlatform(platform=platform):
                typer.echo(f"unsupported platform: {platform}", err=True)
                return 1
            case SyphonSink() | SpoutSink() as sink:
                pass
            case _ as unreachable:
                assert_never(unreachable)
```

- [ ] **Step 4: 型・lint で網羅性 green を確認**

Run: `uv run pyright src/ravioli/cli.py` / `uv run ruff check src/ravioli/cli.py`
Expected: エラーなし（`SyphonSink | SpoutSink` を束ねたため `unreachable` は `Never`）。

- [ ] **Step 5: 全体テスト**

Run: `uv run pytest -q`
Expected: 全 green。

- [ ] **Step 6: 実機スモーク（任意・手動）**

Run: `uv run ravioli <camera-index>`（実カメラ + OBS Spout2 source: sender `ravioli`）
Expected: `unsupported platform: win32` で落ちず、OBS にマスク済み映像が正立表示。

- [ ] **Step 7: Commit**

```bash
git add src/ravioli/cli.py
git commit -m "feat: cli の sink match に SpoutSink ケースを追加(Windows 対応完了)"
```

---

## Self-Review

**Spec coverage:**
- SpoutSink 実装（sendImage/createOpenGL/close） → Task 3。
- create_sink win32 分岐 + union 拡張 → Task 4。
- cli match ケース → Task 5。
- PoC ファースト + OBS 検証 + invert 確定 → Task 1。
- pyright:ignore 方針・SpoutGL 未バインド回避 → Global Constraints / 各 import。
- 単一スレッド WGL 所有（render loop = main） → 設計前提として Global Constraints + Task 3 docstring。
- **spec に無かったが実装に必須**: Windows で `sink.py` が import すら不可 → syphon 遅延 import（Task 2）。spec のリスク欄未記載だったため計画で明示タスク化。
- GUI 経路: spec でスコープ外 → 計画でも対象外（タスクなし）。

**Placeholder scan:** TBD/TODO なし。全コードステップに実コードを記載。

**Type consistency:** `SpoutSink(sender, *, gl_format: int, invert: bool)` は Task 3 定義 / Task 4 `_open_spout_sink` 生成 / テスト fake で一致。`sendImage` 引数順 `(pixels,width,height,gl_format,invert,host_fbo)` は Protocol / SpoutSink.publish / PoC / fake で一致。`SinkCreateResult` union は Task 4 で `SyphonSink | SpoutSink | UnsupportedPlatform` に更新し、cli の match（Task 5）と整合。

**注記:** Task 1 の PoC で `invert` の正立値が `False` 以外だった場合、Task 4 Step 3 の `invert=not flip` マッピングを PoC 実測に合わせて調整し、コメントを更新すること。
