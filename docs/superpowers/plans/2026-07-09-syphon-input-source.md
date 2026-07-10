# Syphon Input Source Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ravioli の映像入力を webcam から Syphon 受信に全面的に置き換える（macOS 優先、Windows Spout 受信は後続）。

**Architecture:** `FrameSource` tagged union に `SyphonSource` を追加し、poll 型の受信（`has_new_frame` ポーリング + `FrameIdle` 状態）を capture worker が扱えるようにする。発見(`SyphonServerDirectory`)→ 名前で選択 → `SyphonMetalClient` で受信、という流れ。追加は additive-first（既存 CameraSource を残したまま Syphon 経路を足す）、削除は最後にまとめる。

**Tech Stack:** Python 3.12 / uv / syphon-python(受信 API 同梱・追加依存なし) / cv2 / typer / questionary / pytest / pyright(strict on src) / ruff

## Global Constraints

- t-wada の TDD（red → green → refactor）。各タスクは PoC を除き失敗テスト先行。
- コードを書く前に該当 skill を invoke: `precise-type-modeling`, `branching-modeled-state-with-match`, `explicit-primitive-conversion`, `early-return-guards`, `three-word-naming`。
- `Any` / `dict[str, Any]` / `cast()` 禁止。全状態は Literal タグ付き / frozen dataclass の union。境界で `str()` 変換して純粋型に落とす。
- tagged union の分岐は `match` + 末尾 `case _ as unreachable: assert_never(unreachable)`。fallback return / dict lookup 禁止。
- 関数・メソッド・クラス名は3単語以内。
- 各タスク完了時に `uv run pytest` / `uv run pyright` / `uv run ruff check` が緑。husky pre-commit が lint+typecheck を回すのでコミットは緑必須。
- 勝手にコミットしない指示があるが、本プランは TDD の各ステップでコミットする設計。実行時にステークホルダーがコミット可否を管理する。
- 受信 API 確定事実:
  - `SyphonServerDirectory().servers -> list[SyphonServerDescription]`（dataclass: `uuid, name, app_name, icon, raw`）。`.servers` は内部で run-loop pump（`run_loop_interval` 既定 1.0s）。
  - `SyphonMetalClient(description, device=None)`。`is_valid` / `has_new_frame` / `new_frame_image` は **すべて @property**、`stop()` のみメソッド。
  - `syphon.utils.numpy.copy_mtl_texture_to_image(texture) -> np.ndarray`（RGBA）。
  - 発見・受信・送信すべて Cocoa run-loop pump 依存。`sink.py:_make_run_loop_pump` と同型。

---

### Task 0: PoC — Syphon 受信の実測検証

**Files:**
- Create: `pocs/poc_syphon_receive.py`
- Create: `pocs/POC_SYPHON_RECEIVE.md`（実測結果メモ）

**Interfaces:**
- Produces: 実装判断の根拠（run-loop pump が受信に必須か / 受信 FPS / RGBA→BGR 整合 / retire 時 `is_valid` 挙動）。後続タスクの前提。

これは PoC のため TDD 対象外（プロジェクトルールの PoC 例外）。送信元は既存 `SyphonSink` を別プロセス/別スレッドで立てて自給自足する。

- [ ] **Step 1: PoC スクリプトを書く**

```python
"""PoC: 自前の SyphonSink でテスト映像を送信しつつ、SyphonMetalClient で受信して実測する。

検証:
- (a) client.has_new_frame を新フレームとして検出するのに run-loop pump が要るか
- (b) 受信 FPS
- (c) copy_mtl_texture_to_image の RGBA が送信内容と一致するか（RGBA→BGR 整合）
- (d) 送信を止めた（サーバー retire）後に client.is_valid が False になるか
実行は時間制限付き（既定 8 秒）。
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ravioli.core.frames import RgbaFrame
from ravioli.core.sink import create_sink, SyphonSink

SERVER_NAME = "ravioli-poc-src"
DURATION_S = 8.0


def _solid_rgba(width: int, height: int, rgb: tuple[int, int, int]) -> RgbaFrame:
    frame = np.zeros((height, width, 4), dtype=np.uint8)
    frame[:, :, 0] = rgb[0]
    frame[:, :, 1] = rgb[1]
    frame[:, :, 2] = rgb[2]
    frame[:, :, 3] = 255
    return frame


def _run_sender(stop: threading.Event) -> None:
    result = create_sink(SERVER_NAME, platform="darwin")
    assert isinstance(result, SyphonSink)
    try:
        i = 0
        while not stop.is_set():
            frame = _solid_rgba(320, 240, (255, 0, 0) if i % 2 == 0 else (0, 255, 0))
            result.publish(frame)
            i += 1
            time.sleep(1.0 / 30.0)
    finally:
        result.close()


def main() -> None:
    from syphon import SyphonMetalClient, SyphonServerDirectory
    from syphon.utils.numpy import copy_mtl_texture_to_image

    stop = threading.Event()
    sender = threading.Thread(target=_run_sender, args=(stop,), daemon=True)
    sender.start()
    time.sleep(1.0)  # let the server announce

    directory = SyphonServerDirectory()
    directory.run_loop_interval = 0.05
    servers = [d for d in directory.servers if d.name == SERVER_NAME]
    print(f"discovered servers matching {SERVER_NAME!r}: {len(servers)}")
    assert len(servers) >= 1, "sender server was not discovered"

    client = SyphonMetalClient(servers[0])
    pump = SyphonServerDirectory()
    pump.run_loop_interval = 0.001

    started = time.monotonic()
    received = 0
    last_colors: list[tuple[int, int, int]] = []
    while time.monotonic() - started < DURATION_S:
        pump.update_run_loop()
        if not client.is_valid:
            print("client became invalid (server retired)")
            break
        if not client.has_new_frame:
            continue
        texture = client.new_frame_image
        rgba = copy_mtl_texture_to_image(texture)
        received += 1
        if received <= 4:
            px = tuple(int(c) for c in rgba[0, 0, :3])
            last_colors.append(px)
    elapsed = max(time.monotonic() - started, 1e-6)
    print(f"received={received} fps={received / elapsed:.1f} first_colors={last_colors}")

    # retire 検証: 送信を止めて is_valid の遷移を観察
    stop.set()
    sender.join(timeout=2.0)
    for _ in range(200):
        pump.update_run_loop()
        if not client.is_valid:
            print("is_valid went False after sender stop")
            break
        time.sleep(0.01)
    client.stop()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: PoC を実行して実測を取る**

Run: `uv run python pocs/poc_syphon_receive.py`
Expected: `discovered servers ... >= 1`、`received > 0`、`fps` 実数、`first_colors` が送信色に一致（RGBA 先頭が (255,0,0)/(0,255,0)）。retire で `is_valid` が False になるか（ならない場合は後続タスクの EndOfStream 経路をその実挙動に合わせる）。

- [ ] **Step 3: 結果を POC_SYPHON_RECEIVE.md に記録**

以下を実測値で埋める:
```markdown
# PoC: Syphon 受信 実測（2026-07-09）
- run-loop pump: has_new_frame 検出に pump が必須だったか（yes/no と根拠）
- 受信 FPS: <実測>
- RGBA→BGR 整合: first_colors = <実測>（期待 (255,0,0)/(0,255,0)）
- retire: 送信停止後 is_valid が False になったか（yes/no、なる場合の遅延）
- syphon-python 0.1.1 バグ（メモリ記録）の受信側再現有無
- 後続実装への含意（EndOfStream をどの条件で出すか 等）
```

- [ ] **Step 4: コミット**

```bash
git add pocs/poc_syphon_receive.py pocs/POC_SYPHON_RECEIVE.md
git commit -m "poc: verify Syphon receive (fps, rgba, run-loop pump, retire)"
```

---

### Task 1: 共有 run-loop pump ヘルパを抽出

**Files:**
- Create: `src/ravioli/core/syphon_runtime.py`
- Modify: `src/ravioli/core/sink.py`（`_make_run_loop_pump` を新ヘルパ参照に置換）
- Test: `tests/core/test_syphon_runtime.py`

**Interfaces:**
- Produces: `make_run_loop_pump() -> RunLoopPump`（darwin 専用、`SyphonServerDirectory` を返す。lazy import）。`RunLoopPump` Protocol: `update_run_loop() -> None`。sink と source が共有。

- [ ] **Step 1: 失敗テストを書く**

`tests/core/test_syphon_runtime.py`:
```python
from ravioli.core.syphon_runtime import RunLoopPump, make_run_loop_pump


def test_make_run_loop_pump_returns_pumpable() -> None:
    pump = make_run_loop_pump()
    # 構造的に RunLoopPump を満たし、呼んでも例外を出さない（実 run-loop を1回回す）。
    assert isinstance(pump, RunLoopPump)
    pump.update_run_loop()
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_syphon_runtime.py -v`
Expected: FAIL（`ModuleNotFoundError: ravioli.core.syphon_runtime`）

- [ ] **Step 3: 実装**

`src/ravioli/core/syphon_runtime.py`:
```python
"""Shared Cocoa run-loop pump for Syphon discovery / receive / publish.

Syphon はサーバー発見・新フレーム通知を distributed notification で行うため、
run-loop を定期的に回さないとイベントが届かない。sink(送信) と source(受信) の
双方がこの pump を使う。darwin 専用 — syphon は各コードパス内で遅延 import する。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

RUN_LOOP_PUMP_INTERVAL_S = 0.001


@runtime_checkable
class RunLoopPump(Protocol):
    """1 回の呼び出しで保留中の Cocoa イベントを短時間処理する。"""

    def update_run_loop(self) -> None: ...


def make_run_loop_pump() -> RunLoopPump:
    """発見・受信・送信で共有する run-loop pump を作る。

    SyphonServerDirectory.update_run_loop() が run-loop を回す唯一の公開手段なので、
    ここでは discovery directory を pump として流用する（発見結果は使わない）。
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    pump = SyphonServerDirectory()
    pump.run_loop_interval = RUN_LOOP_PUMP_INTERVAL_S
    return pump
```

- [ ] **Step 4: sink.py を新ヘルパへ差し替え**

`src/ravioli/core/sink.py`:
- `_make_run_loop_pump` 関数定義（55-65行）と `RUN_LOOP_PUMP_INTERVAL_S` 定数（19行）を削除。
- `SyphonSink.__init__` の `self._run_loop_pump = _make_run_loop_pump()` を
  `self._run_loop_pump = make_run_loop_pump()` に変更。
- import を追加: `from ravioli.core.syphon_runtime import make_run_loop_pump`
- `if TYPE_CHECKING:` の `from syphon import ... SyphonServerDirectory` は不要になれば削除。

- [ ] **Step 5: 緑を確認**

Run: `uv run pytest tests/core/test_syphon_runtime.py tests/core/test_sink.py -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors

- [ ] **Step 6: コミット**

```bash
git add src/ravioli/core/syphon_runtime.py src/ravioli/core/sink.py tests/core/test_syphon_runtime.py
git commit -m "refactor: extract shared run-loop pump into syphon_runtime"
```

---

### Task 2: capture.py に SyphonSource 受信経路を追加（additive）

**Files:**
- Modify: `src/ravioli/core/capture.py`
- Modify: `src/ravioli/core/__init__.py`（新シンボルを追加エクスポート）
- Test: `tests/core/test_capture.py`（クラス追記）

**Interfaces:**
- Consumes: `RunLoopPump`（Task 1）。
- Produces:
  - `@dataclass(frozen=True) FrameIdle`（新フレーム未着。失敗ではない）
  - `SyphonClientLike`(Protocol): `is_valid: bool`(property) / `has_new_frame: bool`(property) / `new_frame_image: object`(property) / `stop() -> None`
  - `@dataclass(frozen=True, kw_only=True) SyphonSource`: `client: SyphonClientLike`, `pump: RunLoopPump`
  - `FrameSource = CameraSource | SyntheticSource | SyphonSource`
  - `FrameReadBgr` / `FrameRead` に `FrameIdle` を加える
  - `read_frame_bgr` / `read_frame` / `release_source` が `SyphonSource` を処理

- [ ] **Step 1: 失敗テストを書く**

`tests/core/test_capture.py` の末尾に追記:
```python
import numpy as np

from ravioli.core.capture import (
    FrameIdle,
    SyphonSource,
    read_frame,
    read_frame_bgr,
    release_source,
)


class FakeRunLoopPump:
    def __init__(self) -> None:
        self.pumped = 0

    def update_run_loop(self) -> None:
        self.pumped += 1


class FakeSyphonClient:
    """SyphonClientLike に構造的に一致するフェイク。new_frame_image は RGBA を返す。"""

    def __init__(
        self,
        *,
        frames: list[np.ndarray],
        valid: bool = True,
    ) -> None:
        self._frames = frames
        self._index = 0
        self._valid = valid
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._valid

    @property
    def has_new_frame(self) -> bool:
        return self._index < len(self._frames)

    @property
    def new_frame_image(self) -> object:
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def stop(self) -> None:
        self.stopped = True


def _bgra(bgr: tuple[int, int, int]) -> np.ndarray:
    """PoC0 実測: Syphon 受信テクスチャの readback は BGRA バイト順。フェイクもそれに倣う。"""
    frame = np.zeros((2, 2, 4), dtype=np.uint8)
    frame[:, :, 0], frame[:, :, 1], frame[:, :, 2] = bgr
    frame[:, :, 3] = 255
    return frame


def _identity_texture_to_bgra(monkeypatch) -> None:
    # 実 MTLTexture 変換の代わりに、フェイクが返す ndarray をそのまま BGRA とみなす。
    monkeypatch.setattr("ravioli.core.capture._texture_to_bgra", lambda texture: texture)


class TestReadFrameBgrSyphonSource:
    def test_new_frame_preserves_bgr_channels(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        # 受信 BGRA(B=0,G=0,R=255) → パイプライン BGR(0,0,255)。色反転しないこと。
        client = FakeSyphonClient(frames=[_bgra((0, 0, 255))])
        source = SyphonSource(client=client, pump=FakeRunLoopPump())

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        assert result.frame.shape == (2, 2, 3)
        assert tuple(int(c) for c in result.frame[0, 0]) == (0, 0, 255)

    def test_frame_is_vertically_flipped(self, monkeypatch) -> None:
        # PoC0/obs27042: Metal readback は上下反転。受信入口で戻すので、受信テクスチャの
        # 先頭行(top)は出力では末尾行(bottom)に来る。
        _identity_texture_to_bgra(monkeypatch)
        bgra = np.zeros((2, 2, 4), dtype=np.uint8)
        bgra[0, :] = (10, 10, 10, 255)  # top row
        bgra[1, :] = (200, 200, 200, 255)  # bottom row
        source = SyphonSource(client=FakeSyphonClient(frames=[bgra]), pump=FakeRunLoopPump())

        result = read_frame_bgr(source, frame_index=0)

        assert isinstance(result, FrameReadyBgr)
        # flip 後: 出力 top 行は受信 bottom 行(200)
        assert int(result.frame[0, 0, 0]) == 200
        assert int(result.frame[1, 0, 0]) == 10

    def test_no_new_frame_is_frame_idle(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=FakeRunLoopPump())

        assert isinstance(read_frame_bgr(source, frame_index=0), FrameIdle)

    def test_invalid_client_is_end_of_stream(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(
            client=FakeSyphonClient(frames=[], valid=False), pump=FakeRunLoopPump()
        )

        assert isinstance(read_frame_bgr(source, frame_index=0), EndOfStream)

    def test_pump_is_updated_each_read(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        pump = FakeRunLoopPump()
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=pump)

        read_frame_bgr(source, frame_index=0)

        assert pump.pumped == 1


class TestReadFrameSyphonSource:
    def test_new_frame_returns_rgba_frame_ready(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(client=FakeSyphonClient(frames=[_bgra((0, 255, 0))]), pump=FakeRunLoopPump())

        result = read_frame(source, frame_index=0)

        assert isinstance(result, FrameReady)
        assert result.frame.shape == (2, 2, 4)

    def test_no_new_frame_is_frame_idle(self, monkeypatch) -> None:
        _identity_texture_to_bgra(monkeypatch)
        source = SyphonSource(client=FakeSyphonClient(frames=[]), pump=FakeRunLoopPump())

        assert isinstance(read_frame(source, frame_index=0), FrameIdle)


class TestReleaseSyphonSource:
    def test_release_stops_client(self) -> None:
        client = FakeSyphonClient(frames=[])
        release_source(SyphonSource(client=client, pump=FakeRunLoopPump()))

        assert client.stopped
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_capture.py -k "Syphon" -v`
Expected: FAIL（`ImportError: cannot import name 'FrameIdle'` 等）

- [ ] **Step 3: 実装 — capture.py に型と分岐を追加**

`src/ravioli/core/capture.py`:

import に追加:
```python
from ravioli.core.frames import BgrFrame, RgbaFrame, bgr_to_rgba, synthetic_rgba_frame
from ravioli.core.syphon_runtime import RunLoopPump
```

`SyntheticSource` の直後に追加:
```python
class SyphonClientLike(Protocol):
    """The slice of syphon.SyphonMetalClient this module relies on (fakeable in tests).

    is_valid / has_new_frame / new_frame_image はすべて @property、stop のみメソッド。
    """

    @property
    def is_valid(self) -> bool: ...

    @property
    def has_new_frame(self) -> bool: ...

    @property
    def new_frame_image(self) -> object: ...

    def stop(self) -> None: ...


@dataclass(frozen=True, kw_only=True)
class SyphonSource:
    client: SyphonClientLike
    pump: RunLoopPump
```

`FrameSource` の型別名を更新:
```python
type FrameSource = CameraSource | SyntheticSource | SyphonSource
```

`FrameReady` / `FrameReadyBgr` 群に `FrameIdle` を追加（`ReadFailed` の隣）:
```python
@dataclass(frozen=True)
class FrameIdle:
    """ソースは生きているが新フレームがまだ届いていない — 失敗ではない。"""
```

union を更新:
```python
type FrameRead = FrameReady | EndOfStream | ReadFailed | FrameIdle
type FrameReadBgr = FrameReadyBgr | EndOfStream | ReadFailed | FrameIdle
```

`read_frame_bgr` の前に texture 変換ヘルパを追加（PoC0 実測: 受信 readback は **BGRA バイト順**）:
```python
def _texture_to_bgra(texture: object) -> BgraFrame:
    """MTLTexture を numpy に読み出す。Syphon の IOSurface 転送は受信側に BGRA を渡すので、
    copy_mtl_texture_to_image の生バイト reshape 出力は実質 BGRA(PoC0 で pixelFormat=BGRA8Unorm
    を確認)。実 syphon 変換はここでのみ遅延 import する。
    """
    from syphon.utils.numpy import (
        copy_mtl_texture_to_image,  # pyright: ignore[reportMissingTypeStubs]
    )

    bgra: BgraFrame = copy_mtl_texture_to_image(texture)
    return bgra
```

注: `BgraFrame` 型が frames.py に無ければ `RgbaFrame` と同じ `npt.NDArray[np.uint8]` 別名として
frames.py に足すか、ここでは `npt.NDArray[np.uint8]` を直接使う（`Any` は使わない）。

`read_frame_bgr` の `match` に `SyphonSource` case を追加（`_ as unreachable` の前）。受信は
**BGRA かつ Metal readback で上下反転**しているため、色は `COLOR_BGRA2BGR` で alpha を落とし、
向きは `cv2.flip(..., 0)` で戻す（PoC0 / obs27042）:
```python
        case SyphonSource(client=client, pump=pump):
            pump.update_run_loop()
            if not client.is_valid:
                return EndOfStream()
            if not client.has_new_frame:
                return FrameIdle()
            bgra = _texture_to_bgra(client.new_frame_image)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
            # Metal readback は top-left 原点で numpy(bottom-left)に対し上下反転する。
            return FrameReadyBgr(frame=cv2.flip(bgr, 0))
```

⚠️ 実装後の live 検証(T4)で上下・色を実映像で必ず確認すること。送信側の flip 設定次第で
上下が変わる可能性があるため、`cv2.flip` の要否は live で最終判断する。

`read_frame` の `match` を FrameIdle 素通しに更新:
```python
def read_frame(source: FrameSource, frame_index: int) -> FrameRead:
    result = read_frame_bgr(source, frame_index)
    match result:
        case FrameReadyBgr(frame=frame_bgr):
            return FrameReady(frame=bgr_to_rgba(frame_bgr))
        case EndOfStream() | ReadFailed() | FrameIdle():
            return result
        case _ as unreachable:
            assert_never(unreachable)
```

`release_source` の `match` に `SyphonSource` case を追加:
```python
        case SyphonSource(client=client):
            client.stop()
```

- [ ] **Step 4: 緑を確認**

Run: `uv run pytest tests/core/test_capture.py -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors（既存 Camera/Synthetic テストも維持）

- [ ] **Step 5: core/__init__.py に追加エクスポート**

`src/ravioli/core/__init__.py` の capture import ブロックと `__all__` に追加（webcam 系はまだ残す）:
`FrameIdle`, `SyphonClientLike`, `SyphonSource`。

- [ ] **Step 6: コミット**

```bash
git add src/ravioli/core/capture.py src/ravioli/core/__init__.py tests/core/test_capture.py
git commit -m "feat: add SyphonSource receive path with FrameIdle poll state"
```

---

### Task 3: 発見と接続（list_syphon_servers / open_syphon_source）

**Files:**
- Modify: `src/ravioli/core/capture.py`
- Modify: `src/ravioli/core/__init__.py`
- Test: `tests/core/test_capture.py`（クラス追記）

**Interfaces:**
- Consumes: `make_run_loop_pump`（Task 1）, `SyphonSource`（Task 2）。
- Produces:
  - `@dataclass(frozen=True, kw_only=True) SyphonServerInfo`: `index: int`, `uuid: str`, `name: str`, `app_name: str`
  - `RawServerDescription`(Protocol): `get(key: str) -> object`（poc1 と同型。生 ObjC description）
  - `format_source_line(info: SyphonServerInfo) -> str` → `"[i] app_name / name"`
  - `_descriptions_to_infos(raws: list[RawServerDescription]) -> list[SyphonServerInfo]`（純粋、テスト対象）
  - `_raw_server_descriptions() -> list[RawServerDescription]`（darwin 適応子、`.servers` KeyError 回避の生読み）
  - `list_syphon_servers() -> list[SyphonServerInfo]`
  - `_build_metal_client(raw: RawServerDescription) -> SyphonClientLike`（darwin 適応子）
  - `@dataclass(frozen=True, kw_only=True) SyphonNotFound`: `name: str`
  - `SyphonOpenResult = SyphonSource | SyphonNotFound`
  - `open_syphon_source(server_name: str) -> SyphonOpenResult`（先頭一致、なければ NotFound）
- 背景: syphon-python 0.1.1 の `SyphonServerDirectory.servers` は **icon 無しサーバー(Python 製 publisher)で KeyError**（obs 30062 / poc1 で確認）。よって `.servers` は使わず、`directory._syphonServerDirectoryObjC.sharedDirectory().servers()` で生 dict を読み `.get(key)` で名前等を取る。

- [ ] **Step 1: 失敗テストを書く**

`tests/core/test_capture.py` に追記（`FakeRunLoopPump` は Task 2 で追加済みを再利用）:
```python
from ravioli.core.capture import (
    SyphonServerInfo,
    SyphonNotFound,
    _descriptions_to_infos,
    format_source_line,
    list_syphon_servers,
    open_syphon_source,
)


class FakeRawDescription:
    """poc1 の RawServerDescription(.get(key)->object) に構造的に一致するフェイク生 dict。"""

    def __init__(self, *, uuid: str, name: str, app_name: str) -> None:
        self._data = {
            "SyphonServerDescriptionUUIDKey": uuid,
            "SyphonServerDescriptionNameKey": name,
            "SyphonServerDescriptionAppNameKey": app_name,
        }

    def get(self, key: str) -> object:
        return self._data.get(key)


class TestDescriptionsToInfos:
    def test_empty_returns_empty(self) -> None:
        assert _descriptions_to_infos([]) == []

    def test_maps_keys_with_sequential_indices(self) -> None:
        raws = [
            FakeRawDescription(uuid="u0", name="Main", app_name="OBS"),
            FakeRawDescription(uuid="u1", name="Cam", app_name="gemelli"),
        ]

        result = _descriptions_to_infos(raws)

        assert result == [
            SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS"),
            SyphonServerInfo(index=1, uuid="u1", name="Cam", app_name="gemelli"),
        ]

    def test_missing_key_becomes_empty_string(self) -> None:
        class Bare:
            def get(self, key: str) -> object:
                return None

        assert _descriptions_to_infos([Bare()]) == [
            SyphonServerInfo(index=0, uuid="", name="", app_name="")
        ]


class TestFormatSourceLine:
    def test_shows_index_app_and_name(self) -> None:
        info = SyphonServerInfo(index=2, uuid="u", name="Main", app_name="OBS")
        assert format_source_line(info) == "[2] OBS / Main"


class TestListSyphonServers:
    def test_maps_raw_descriptions_to_infos(self, monkeypatch) -> None:
        raws = [FakeRawDescription(uuid="u0", name="Main", app_name="OBS")]
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: raws)

        result = list_syphon_servers()

        assert result == [SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS")]


class TestOpenSyphonSource:
    def test_not_found_when_no_matching_name(self, monkeypatch) -> None:
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: [])

        assert open_syphon_source("nope") == SyphonNotFound(name="nope")

    def test_first_match_builds_source(self, monkeypatch) -> None:
        raws = [
            FakeRawDescription(uuid="u0", name="Main", app_name="A"),
            FakeRawDescription(uuid="u1", name="Main", app_name="B"),
        ]
        monkeypatch.setattr("ravioli.core.capture._raw_server_descriptions", lambda: raws)
        built: dict[str, object] = {}
        monkeypatch.setattr(
            "ravioli.core.capture._build_metal_client",
            lambda raw: built.setdefault("raw", raw) or object(),
        )
        monkeypatch.setattr("ravioli.core.capture.make_run_loop_pump", lambda: FakeRunLoopPump())

        result = open_syphon_source("Main")

        assert isinstance(result, SyphonSource)
        assert built["raw"] is raws[0]  # 先頭一致
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_capture.py -k "Descriptions or FormatSource or ListSyphon or OpenSyphon" -v`
Expected: FAIL（import エラー）

- [ ] **Step 3: 実装**

`src/ravioli/core/capture.py`:

import に追加:
```python
from ravioli.core.syphon_runtime import RunLoopPump, make_run_loop_pump
```

`SyphonSource` 定義の後あたりに追加:
```python
@dataclass(frozen=True, kw_only=True)
class SyphonServerInfo:
    """発見された Syphon サーバー1件を、表示・選択に要る純粋フィールドだけに落としたもの。"""

    index: int
    uuid: str
    name: str
    app_name: str


@dataclass(frozen=True, kw_only=True)
class SyphonNotFound:
    name: str


type SyphonOpenResult = SyphonSource | SyphonNotFound

SERVER_DISCOVERY_INTERVAL_S = 0.05
_UUID_KEY = "SyphonServerDescriptionUUIDKey"
_NAME_KEY = "SyphonServerDescriptionNameKey"
_APP_NAME_KEY = "SyphonServerDescriptionAppNameKey"


class RawServerDescription(Protocol):
    """発見結果の生 ObjC dict の、名前付けに使う `.get(key)` だけ（poc1 と同型）。"""

    def get(self, key: str) -> object: ...


def _description_string(raw: RawServerDescription, key: str) -> str:
    value = raw.get(key)
    return "" if value is None else str(value)


def _descriptions_to_infos(raws: list[RawServerDescription]) -> list[SyphonServerInfo]:
    return [
        SyphonServerInfo(
            index=index,
            uuid=_description_string(raw, _UUID_KEY),
            name=_description_string(raw, _NAME_KEY),
            app_name=_description_string(raw, _APP_NAME_KEY),
        )
        for index, raw in enumerate(raws)
    ]


def format_source_line(info: SyphonServerInfo) -> str:
    return f"[{info.index}] {info.app_name} / {info.name}"


def _raw_server_descriptions() -> list[RawServerDescription]:
    """darwin 専用: 実行中 Syphon サーバーの生 ObjC description を返す。

    syphon-python 0.1.1 の `.servers` は icon 無しサーバー(Python 製 publisher 等)で
    KeyError になる(obs 30062)。private ObjC ブリッジを直接読んで回避する(poc1 と同じ)。
    テストはこの関数を差し替えて syphon を触らずに検証する。
    """
    from syphon import SyphonServerDirectory  # pyright: ignore[reportMissingTypeStubs]

    directory = SyphonServerDirectory()
    directory.run_loop_interval = SERVER_DISCOVERY_INTERVAL_S
    directory.update_run_loop()
    raw_directory = directory._syphonServerDirectoryObjC.sharedDirectory()  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue]
    servers: list[RawServerDescription] = list(raw_directory.servers())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    return servers


def list_syphon_servers() -> list[SyphonServerInfo]:
    return _descriptions_to_infos(_raw_server_descriptions())


def _build_metal_client(raw: RawServerDescription) -> SyphonClientLike:
    """darwin 専用: 生 description から SyphonMetalClient を組み立てる。テストは差し替える。

    `.servers` KeyError を避けるため SyphonServerDescription を手組みする(icon=None、
    raw=生 dict)。SyphonMetalClient は description.raw のみ参照する(client.py 実装確認済み)。
    """
    from syphon import (  # pyright: ignore[reportMissingTypeStubs]
        SyphonMetalClient,
        SyphonServerDescription,
    )

    description = SyphonServerDescription(
        _description_string(raw, _UUID_KEY),
        _description_string(raw, _NAME_KEY),
        _description_string(raw, _APP_NAME_KEY),
        None,  # icon: 受信では不要
        raw,
    )
    client: SyphonClientLike = SyphonMetalClient(description)
    return client


def open_syphon_source(server_name: str) -> SyphonOpenResult:
    raws = _raw_server_descriptions()
    matches = [raw for raw in raws if _description_string(raw, _NAME_KEY) == server_name]
    if len(matches) == 0:
        return SyphonNotFound(name=server_name)
    return SyphonSource(client=_build_metal_client(matches[0]), pump=make_run_loop_pump())
```

注: pyright ignore は実際の firing 行・ルールに合わせて調整すること（private 属性 `_syphonServerDirectoryObjC` は `reportPrivateUsage`、syphon 無スタブ由来は `reportUnknownMemberType` 等）。`None` を icon に渡す箇所は syphon 無スタブで Unknown 扱いになり型エラーは出ない見込み。

- [ ] **Step 4: 緑を確認**

Run: `uv run pytest tests/core/test_capture.py -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors

- [ ] **Step 5: core/__init__.py に追加エクスポート**

`SyphonServerInfo`, `SyphonNotFound`, `SyphonOpenResult`, `list_syphon_servers`, `open_syphon_source`, `format_source_line` を import と `__all__` に追加。

- [ ] **Step 6: コミット**

```bash
git add src/ravioli/core/capture.py src/ravioli/core/__init__.py tests/core/test_capture.py
git commit -m "feat: discover and open Syphon servers by name"
```

---

### Task 4: pipeline が SyphonSource を駆動（FrameIdle 対応 + テスト移行）

**Files:**
- Modify: `src/ravioli/core/pipeline.py`
- Test: `tests/core/test_pipeline.py`（CameraSource 依存を SyphonSource フェイクへ全面移行）

**Interfaces:**
- Consumes: `SyphonSource`, `FrameIdle`（Task 2）。
- Produces: `_capture_worker` が `FrameIdle` を失敗カウントせず短 sleep して継続。`SYPHON_POLL_INTERVAL_S` 定数。`PipelineConfig.camera_index` は本タスクでは名称据え置き（Task 6 で改名）。

- [ ] **Step 1: 失敗テストを書く（idle が失敗カウントされないこと）**

`tests/core/test_pipeline.py` を、`CameraSource`/`FakeCaptureDevice`/`PacedCaptureDevice` の代わりに Syphon フェイクで駆動するよう書き換える。先頭の fake 群を次で置換:
```python
import threading
import time

import numpy as np

from ravioli.core.capture import FrameIdle, SyphonSource
from ravioli.core.pipeline import PipelineConfig, run_pipeline, should_publish


class FakeRunLoopPump:
    def update_run_loop(self) -> None:
        return None


def _frames(count: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i in range(count):
        frame = np.zeros((4, 4, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        frame[:, :, 0] = i % 256
        out.append(frame)
    return out


class PacedSyphonClient:
    """delay_s ごとに1フレーム。尽きたら is_valid=False（EndOfStream 相当）。"""

    def __init__(self, frames: list[np.ndarray], *, delay_s: float) -> None:
        self._frames = frames
        self._delay_s = delay_s
        self._index = 0
        self._last = time.monotonic()
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._index < len(self._frames)

    @property
    def has_new_frame(self) -> bool:
        if self._index >= len(self._frames):
            return False
        if time.monotonic() - self._last < self._delay_s:
            return False
        return True

    @property
    def new_frame_image(self) -> object:
        frame = self._frames[self._index]
        self._index += 1
        self._last = time.monotonic()
        return frame

    def stop(self) -> None:
        self.stopped = True


def _source(count: int, *, delay_s: float = 0.0) -> SyphonSource:
    return SyphonSource(client=PacedSyphonClient(_frames(count), delay_s=delay_s), pump=FakeRunLoopPump())
```

さらにテスト冒頭で texture 変換を identity 化する autouse フィクスチャを追加:
```python
import pytest


@pytest.fixture(autouse=True)
def _identity_texture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.core.capture._texture_to_rgba", lambda texture: texture)
```

既存テストの本文を `_source(...)` 使用に置換し、`PipelineConfig(camera_index=0, ...)` はそのまま（フィールド名は Task 6 まで維持）。加えて idle 特化テストを追加:
```python
class IdleThenEndClient:
    """最初の数 poll は idle、その後 is_valid=False で正常終了。フレームは出さない。"""

    def __init__(self, idle_polls: int) -> None:
        self._remaining = idle_polls
        self.stopped = False

    @property
    def is_valid(self) -> bool:
        return self._remaining > 0

    @property
    def has_new_frame(self) -> bool:
        self._remaining -= 1
        return False

    @property
    def new_frame_image(self) -> object:
        raise AssertionError("no frame should be read")

    def stop(self) -> None:
        self.stopped = True


def test_idle_polls_do_not_trigger_capture_failure() -> None:
    # idle が失敗カウントされるなら 30 未満で CaptureFailed になる。ここでは 50 回 idle
    # させてから EndOfStream に落ちるので、正常終了 (exit 0) になるはず。
    from ravioli.core.detection import PersonSegmenter  # noqa: F401 型合わせ用（未使用）

    source = SyphonSource(client=IdleThenEndClient(idle_polls=50), pump=FakeRunLoopPump())
    config = PipelineConfig(camera_index=0, gate_to_persons=False)

    from ravioli.core.sink import FrameSink  # noqa: F401

    class _NullSink:
        def publish(self, frame_rgba: np.ndarray) -> None:  # type: ignore[override]
            return None

        def close(self) -> None:
            return None

    exit_code = run_pipeline(config, source, _NullSink(), segmenter=None)
    assert exit_code == 0
```
（既存の `RecordingSink` があればそれを使ってよい。上の `_NullSink` は例示。）

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_pipeline.py::test_idle_polls_do_not_trigger_capture_failure -v`
Expected: FAIL（`_capture_worker` に FrameIdle case が無く `assert_never` で落ちる）

- [ ] **Step 3: 実装 — pipeline.py に FrameIdle 分岐を追加**

`src/ravioli/core/pipeline.py`:

import を更新:
```python
from ravioli.core.capture import (
    EndOfStream,
    FrameIdle,
    FrameReadyBgr,
    FrameSource,
    ReadFailed,
    read_frame_bgr,
)
```

定数を追加（`SEG_IDLE_WAIT_S` の近く）:
```python
SYPHON_POLL_INTERVAL_S = 0.001
```

`_capture_worker` の `match frame_read:` に `FrameIdle` case を追加（`ReadFailed` の隣）:
```python
                case FrameIdle():
                    # 新フレーム未着は失敗ではない。失敗カウントを触らず短く待って再 poll。
                    stop.wait(SYPHON_POLL_INTERVAL_S)
                    continue
```

- [ ] **Step 4: 緑を確認**

Run: `uv run pytest tests/core/test_pipeline.py -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors

- [ ] **Step 5: コミット**

```bash
git add src/ravioli/core/pipeline.py tests/core/test_pipeline.py
git commit -m "feat: pipeline drives SyphonSource, idle polls never fail capture"
```

---

### Task 5: source_select モジュール（発見サーバーの対話選択）

**Files:**
- Create: `src/ravioli/source_select.py`
- Test: `tests/test_source_select.py`

**Interfaces:**
- Consumes: `SyphonServerInfo`, `format_source_line`（Task 3）。
- Produces:
  - 結果 union: `SourceSelected(name: str)` / `SelectionCancelled` / `NoSourcesAvailable` / `StdinNotInteractive`（`kind` Literal タグ付き）
  - `type SourceSelectionResult`
  - `SourcePrompt`(Protocol): `__call__(servers: Sequence[SyphonServerInfo]) -> str | None`（選ばれたサーバー名、キャンセルは None）
  - `select_source(*, stdin_is_tty, list_servers_fn, prompt) -> SourceSelectionResult`
  - `questionary_prompt(servers) -> str | None`
  - `SELECT_MESSAGE`

選択は index ではなく **サーバー名(str)** を値にする（headless の位置引数と揃える）。

- [ ] **Step 1: 失敗テストを書く**

`tests/test_source_select.py`:
```python
from collections.abc import Sequence

from ravioli.core.capture import SyphonServerInfo
from ravioli.source_select import (
    NoSourcesAvailable,
    SelectionCancelled,
    SourceSelected,
    StdinNotInteractive,
    select_source,
)

FAKE_SERVERS: list[SyphonServerInfo] = [
    SyphonServerInfo(index=0, uuid="u0", name="Main", app_name="OBS"),
    SyphonServerInfo(index=1, uuid="u1", name="Cam", app_name="gemelli"),
]


def test_non_tty_returns_not_interactive_without_listing() -> None:
    def must_not_be_called() -> list[SyphonServerInfo]:
        raise AssertionError("list_servers_fn must not be called when stdin is not a TTY")

    result = select_source(
        stdin_is_tty=False, list_servers_fn=must_not_be_called, prompt=lambda servers: "Main"
    )
    assert result == StdinNotInteractive()


def test_no_servers_returns_no_sources_available() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: [], prompt=lambda servers: "Main"
    )
    assert result == NoSourcesAvailable()


def test_prompt_choice_returns_source_selected_with_name() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=lambda servers: "Cam"
    )
    assert result == SourceSelected(name="Cam")


def test_cancel_returns_selection_cancelled() -> None:
    result = select_source(
        stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=lambda servers: None
    )
    assert result == SelectionCancelled()


def test_prompt_receives_listed_servers() -> None:
    seen: list[SyphonServerInfo] = []

    def recording_prompt(servers: Sequence[SyphonServerInfo]) -> str | None:
        seen.extend(servers)
        return "Main"

    select_source(stdin_is_tty=True, list_servers_fn=lambda: FAKE_SERVERS, prompt=recording_prompt)
    assert list(seen) == FAKE_SERVERS
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/test_source_select.py -v`
Expected: FAIL（`ModuleNotFoundError: ravioli.source_select`）

- [ ] **Step 3: 実装**

`src/ravioli/source_select.py`:
```python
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
    choices = [
        questionary.Choice(title=format_source_line(info), value=info.name) for info in servers
    ]
    answer: object = questionary.select(SELECT_MESSAGE, choices=choices).ask()
    if answer is None:
        return None
    if not isinstance(answer, str):
        raise TypeError(f"unexpected selection value from questionary: {answer!r}")
    return answer
```

- [ ] **Step 4: 緑を確認**

Run: `uv run pytest tests/test_source_select.py -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors

- [ ] **Step 5: コミット**

```bash
git add src/ravioli/source_select.py tests/test_source_select.py
git commit -m "feat: add source_select for interactive Syphon source picking"
```

---

### Task 6: CLI カットオーバー（webcam → Syphon、camera_index → source_name）

**Files:**
- Modify: `src/ravioli/cli.py`
- Modify: `src/ravioli/core/pipeline.py`（`PipelineConfig.camera_index` → `source_name`）
- Modify: `tests/core/test_pipeline.py`（`camera_index=` → `source_name=`）
- Test: `tests/test_cli.py`（webcam 前提を Syphon 前提に全面書き換え）

**Interfaces:**
- Consumes: `list_syphon_servers`, `open_syphon_source`, `SyphonSource`, `SyphonNotFound`, `format_source_line`（Task 3）, `select_source` 群（Task 5）。
- Produces: 位置引数 `source: str | None`（受信サーバー名）、`--source-list`、`PipelineConfig.source_name: str`。`--camera-fps`/`camera_id`/`_log_actual_camera_fps` を撤去。

- [ ] **Step 1: PipelineConfig を改名（失敗を作る）**

`src/ravioli/core/pipeline.py` の `PipelineConfig`:
```python
@dataclass(frozen=True)
class PipelineConfig:
    source_name: str = ""
    server_name: str = "ravioli"
    params: PolytraceParams = field(default_factory=PolytraceParams)
    gate_to_persons: bool = True
    mask_dilate_px: int = DEFAULT_MASK_DILATE_PX
    render_fps: float = DEFAULT_RENDER_FPS
    rotation: Rotation = 0
```
`camera_index` を削除し `source_name: str = ""` を先頭に。

`tests/core/test_pipeline.py` の全 `PipelineConfig(camera_index=0, ...)` を `PipelineConfig(source_name="", ...)` に置換。

- [ ] **Step 2: cli.py テストを Syphon 前提に書き換える**

`tests/test_cli.py` を全面差し替え:
```python
from collections.abc import Callable

import pytest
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


def test_rotate_option_reaches_pipeline_config(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["Main", "--rotate", "90"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 90


def test_rotate_rejects_invalid_angle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ravioli.cli._run_headless", lambda config: 0)
    result = runner.invoke(app, ["Main", "--rotate", "45"])
    assert result.exit_code == 2
    assert "45" in result.output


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
```
（motion/seed/shade 系の既存アサーションは値だけ流用し、位置引数を `"Main"` に、`_run_headless` シグネチャを `(config)` 単引数に統一すること。）

- [ ] **Step 3: 失敗を確認**

Run: `uv run pytest tests/test_cli.py tests/core/test_pipeline.py -v`
Expected: FAIL（cli が旧 webcam API を参照）

- [ ] **Step 4: cli.py を実装**

`src/ravioli/cli.py` を書き換える:
- import を差し替え:
```python
from ravioli.core import (
    PersonSegmenter,
    PipelineConfig,
    SyphonNotFound,
    SyphonSource,
    UnsupportedPlatform,
    format_source_line,
    list_syphon_servers,
    open_syphon_source,
    release_source,
    run_pipeline,
)
from ravioli.source_select import (
    NoSourcesAvailable,
    SelectionCancelled,
    SourceSelected,
    StdinNotInteractive,
    questionary_prompt,
    select_source,
)
```
  （`create_sink` / `SyphonSink` / `SpoutSink` の import は出力側なので維持。`cv2` と `open_camera`/`list_webcams`/`format_webcam_line`/`CameraOpenFailed`/`CameraSource` は削除。）
- `DEFAULT_CAMERA_FPS_REQUEST`, `_log_actual_camera_fps` を削除。
- `_print_webcam_list` を差し替え:
```python
def _print_source_list() -> None:
    servers = list_syphon_servers()
    if len(servers) == 0:
        typer.echo("No Syphon sources found.")
        return
    for info in servers:
        typer.echo(format_source_line(info))
```
- `_run_headless` を差し替え（`camera_fps` 引数を撤去、単引数化）:
```python
def _run_headless(config: PipelineConfig) -> int:
    """実 I/O(Syphon 受信 / Syphon 送信 / YOLO)を構築して run_pipeline を回す。"""
    opened = open_syphon_source(config.source_name)
    match opened:
        case SyphonNotFound(name=name):
            typer.echo(f"Syphon source not found: {name}", err=True)
            return 1
        case SyphonSource() as source:
            pass
        case _ as unreachable:
            assert_never(unreachable)
    try:
        sink_result = create_sink(config.server_name, platform=sys.platform)
        match sink_result:
            case UnsupportedPlatform(platform=platform):
                typer.echo(f"unsupported platform: {platform}", err=True)
                return 1
            case SyphonSink() | SpoutSink() as sink:
                pass
            case _ as unreachable:
                assert_never(unreachable)
        try:
            segmenter = PersonSegmenter() if config.gate_to_persons else None
            return run_pipeline(config, source, sink, segmenter)
        finally:
            sink.close()
    finally:
        release_source(source)
```
- `main` の署名・本体を更新:
  - 位置引数を `source: Annotated[str | None, typer.Argument(help="Name of the Syphon source to receive.")] = None`
  - `--web-cam-list` を `--source-list`（変数 `source_list`）に。
  - `--camera-fps` オプションを削除。
  - `--server-name`（出力）は維持。
  - 分岐を Syphon 選択に:
```python
    if source_list:
        _print_source_list()
        return
    if source is None:
        selection = select_source(
            stdin_is_tty=sys.stdin.isatty(),
            list_servers_fn=list_syphon_servers,
            prompt=questionary_prompt,
        )
        match selection:
            case StdinNotInteractive():
                typer.echo(
                    "no source given and stdin is not a terminal; "
                    "pass a Syphon source name (see --source-list)",
                    err=True,
                )
                raise typer.Exit(code=1)
            case NoSourcesAvailable():
                typer.echo("No Syphon sources found.", err=True)
                raise typer.Exit(code=1)
            case SelectionCancelled():
                typer.echo("cancelled")
                raise typer.Exit(code=130)
            case SourceSelected(name=selected_name):
                resolved_source_name = selected_name
            case _ as unreachable:
                assert_never(unreachable)
    else:
        resolved_source_name = source
```
  - `PipelineConfig(source_name=resolved_source_name, ...)` を構築（`camera_index=` を削除）。
  - 末尾を `raise typer.Exit(code=_run_headless(config))` に。
  - docstring を「Run the person-masking pipeline headless, receiving from a Syphon source and publishing to Syphon until Ctrl+C.」に更新。

- [ ] **Step 5: 緑を確認**

Run: `uv run pytest -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors（この時点で webcam 系テストはまだ残るが緑）

- [ ] **Step 6: コミット**

```bash
git add src/ravioli/cli.py src/ravioli/core/pipeline.py tests/test_cli.py tests/core/test_pipeline.py
git commit -m "feat: CLI receives from a Syphon source instead of a webcam"
```

---

### Task 7: webcam コードの撤去

**Files:**
- Modify: `pyproject.toml`（pyright `include` から `pocs` を外す）
- Modify: `src/ravioli/core/capture.py`（Camera/webcam 一式を削除）
- Modify: `src/ravioli/core/__init__.py`（webcam エクスポート削除）
- Modify: `src/ravioli/gui.py`（stub 署名を `source: str` に）
- Delete: `src/ravioli/webcam_select.py`
- Delete: `tests/test_webcam_select.py`
- Modify: `tests/core/test_capture.py`（Camera/webcam テストを削除）

**Interfaces:**
- Produces: 入力は Syphon/Synthetic のみ。`FrameSource = SyntheticSource | SyphonSource`。

**背景（PoC の扱い — ステークホルダー決定 2026-07-09）:** `pocs/poc2_face_detection.py` /
`poc3_fewshot_recognition.py` / `poc4_wired_mask.py` / `poc5_polytrace.py` は core の
`open_camera`/`CameraSource` を参照しており、webcam 撤去で pyright が赤くなる。PoC は使い捨ての
検証スクリプトなので **pyright の解析対象から外す**（`src/` と `tests/` は厳密チェックを維持）。
`poc1_camera_to_syphon.py` は自前のローカル `CameraSource` を定義しており core 非依存なので無関係。

- [ ] **Step 1: pyright の include から pocs を外す**

`pyproject.toml` の `[tool.pyright]` を変更:
```toml
include = ["src", "tests"]
extraPaths = ["pocs"]
```
`include` から `"pocs"` を削除する（`extraPaths = ["pocs"]` は**残す** — `tests/test_poc*.py` が
PoC モジュールを import して解決できるようにするため。include 外なので PoC 自体の診断は報告されない）。

- [ ] **Step 2: 依存が無いことを確認（src / tests のみ対象）**

Run: `grep -rnE "CameraSource|open_camera|list_webcams|format_webcam_line|WebcamInfo|webcam_select|CameraOpenFailed|_capture_backend|_probe_index|AvfDeviceRecord|_avf_|_dshow_" src/ tests/`
Expected: 参照は capture.py / __init__.py / test_capture.py / webcam_select.py / test_webcam_select.py（これから消す箇所）のみ。cli.py・pipeline.py・gui 本体・tests/test_cli.py・tests/core/test_pipeline.py に無いこと。`pocs/` は grep 対象外（除外済み）。

- [ ] **Step 3: capture.py から webcam/Camera を削除**

`src/ravioli/core/capture.py` から次を削除:
- `CaptureDevice`(Protocol), `CameraSource`, `CameraOpenResult`, `CameraOpenFailed`
- `_capture_backend`, `open_camera`
- webcam 列挙: `MAX_PROBE_INDEX`, `AVFOUNDATION_BACKEND_NAME`, `DSHOW_BACKEND_NAME`,
  `WebcamInfoNamed`, `WebcamInfoProbed`, `WebcamInfo`, `_probe_index`, `_list_webcams_by_probe`,
  `AvfDeviceRecord`, `_avf_records_to_webcam_infos`, `_avf_device_records`,
  `_dshow_names_to_webcam_infos`, `_dshow_device_names`, `list_webcams`, `format_webcam_line`
- 未使用になった import（`sys`, `MatLike`, `Literal` 等）を削除。
- `FrameSource = SyntheticSource | SyphonSource` に更新。
- `read_frame_bgr` / `release_source` の `match` から `CameraSource` case を削除
  （`SyntheticSource` と `SyphonSource` の2 case + `_ as unreachable`）。

- [ ] **Step 4: 参照ファイルを更新**

- `src/ravioli/core/__init__.py`: `CameraSource`, `CameraOpenFailed`, `CameraOpenResult`,
  `WebcamInfo`, `WebcamInfoNamed`, `WebcamInfoProbed`, `format_webcam_line`, `list_webcams`,
  `open_camera` を import と `__all__` から削除。
- `src/ravioli/gui.py`:
```python
def launch_gui(source: str) -> None:
    print(f"GUI not implemented yet (source={source}).")
```
- `tests/core/test_capture.py`: `TestReadFrameCameraSource`, `TestReadFrameBgrCameraSource`,
  `TestReleaseSource` の camera 部分, `TestOpenCamera`, `TestWebcamListing`,
  `TestAvfRecordsToWebcamInfos`, `TestDshowNamesToWebcamInfos`, `TestOpenCameraFpsRequest`,
  `FakeCaptureDevice`, `FakeVideoCapture` と関連 import を削除。Synthetic/Syphon テストは残す。
- Delete: `src/ravioli/webcam_select.py`, `tests/test_webcam_select.py`。

- [ ] **Step 5: 緑を確認**

Run: `uv run pytest -v && uv run pyright && uv run ruff check`
Expected: PASS / 0 errors。webcam 参照ゼロ。

- [ ] **Step 6: 撤去の再確認**

Run: `grep -rnE "CameraSource|open_camera|list_webcams|WebcamInfo|webcam_select" src/ tests/`
Expected: 出力なし（0 件）。

- [ ] **Step 7: コミット**

```bash
git add -A
git commit -m "refactor: remove webcam capture, input is Syphon-only now"
```

---

## Self-Review 結果

- **Spec coverage**: capture 差し替え(T2/T3/T7)、FrameIdle(T2/T4)、run-loop pump 共有(T1)、
  発見リスト選択(T3/T5)、位置引数サーバー名(T6)、camera_index→source_name(T6)、
  webcam 全撤去(T7)、SyntheticSource 維持(全タスク)、core/__init__ 更新(T2/T3/T7)、
  gui stub 追従(T7)、PoC 先行(T0) — 全て対応タスクあり。
- **Placeholder scan**: 実コードを各ステップに記載済み。pyright ignore の位置調整のみ実行時裁量
  （Task 3 に明記）。
- **Type consistency**: `SyphonClientLike`(is_valid/has_new_frame/new_frame_image=property,
  stop=method) を T2 で定義し T3/T4/T6 のフェイク・呼び出しと一致。`SyphonSource(client, pump)`、
  `SourceSelected(name)`、`PipelineConfig.source_name` を全タスクで統一。`FrameIdle` は
  read_frame_bgr/read_frame/_capture_worker で一貫。
- **Windows Spout 受信**: 本プラン範囲外（spec のスコープ外宣言どおり）。
