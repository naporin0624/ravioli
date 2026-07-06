# Phase 1: core 統合 + CLI 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `web-cam-mask <id>` で「カメラ → 全人物 polytrace マスク → Syphon」が 30fps 必達(カメラ対応なら ~60fps)・無期限(Ctrl+C 終了)で回る headless アプリを core + CLI として完成させる。

**Architecture:** spec `docs/superpowers/specs/2026-07-06-phase1-core-cli-design.md` の 3 スレッド構成(capture / seg / render)。PoC 5(pocs/poc5_polytrace.py、**無変更で残す**)から effects/detection を core へ移植し、pipeline と CLI を新規実装。顔認識は作らない。duration パラメータは持たない。

**Tech Stack:** Python 3.12 / uv / OpenCV / numpy / mapbox-earcut / ultralytics yolo11n-seg / torch(明示宣言化)/ typer / web_cam_mask.core(capture/frames/sink 既存)

## Global Constraints

- パッケージ管理は uv。t-wada TDD(red を見てから green)
- Python を書く前に該当 skill を invoke: `precise-type-modeling` / `branching-modeled-state-with-match` / `explicit-primitive-conversion`
- `Any` / `dict[str, Any]` / `cast()` / `# type: ignore` 禁止。union 分岐は `match` + `case _ as unreachable: assert_never(unreachable)`
- 品質ゲート(各タスク完了時): `uv run ruff check src pocs tests` / `uv run pyright` / `uv run pytest`
- 行長 100。実装 subagent は sonnet5
- **移植の原則**: 「pocs/poc5_polytrace.py の行 X-Y を移す」と指定された関数は、import 文と明記された差分以外**一字も変えない**(検証済みコードの再設計禁止)
- **PoC ファイル(pocs/)は一切変更しない**
- 実行は常に無期限、Ctrl+C(KeyboardInterrupt)= 正常終了 exit 0。**duration という概念をコードに持ち込まない**(2026-07-06 ステークホルダー決定)
- マスク鮮度対策: dilate 既定 2(働き解像度 px)、初回マスク前は publish しない、seg スレッド死亡で exit 1(spec 準拠)

---

### Task 1: torch 明示宣言 + core/detection.py

**Files:**
- Modify: `pyproject.toml`(uv add 経由)
- Create: `src/web_cam_mask/core/detection.py`
- Create: `tests/core/test_detection.py`
- Modify: `src/web_cam_mask/core/__init__.py`

**Interfaces:**
- Consumes: なし
- Produces: `combine_person_masks(masks: npt.NDArray[np.float32], out_size: tuple[int, int]) -> npt.NDArray[np.uint8]`、`dilate_mask(mask: npt.NDArray[np.uint8], radius_px: int) -> npt.NDArray[np.uint8]`、`PersonSegmenter`(`.person_mask(frame_bgr: MatLike, out_size: tuple[int, int]) -> npt.NDArray[np.uint8]`)、定数 `PERSON_CLASS_ID` / `MASK_BINARY_THRESHOLD` / `SEG_MODEL_PATH` / `MASK_ASPECT_TOLERANCE`

- [ ] **Step 1: torch を明示依存に**

```bash
uv add torch
```

(ultralytics 経由で既にインストール済み — 宣言の明示化のみ。uv.lock の major 変動がないことを `git diff pyproject.toml` で確認)

- [ ] **Step 2: failing test を書く**

`tests/core/test_detection.py` を新規作成。`combine_person_masks` のテストは tests/test_poc5.py の `TestCombinePersonMasks`(3 ケース)を import 先だけ変えて移植し、`dilate_mask` の新規テストを足す:

```python
import numpy as np

from web_cam_mask.core.detection import combine_person_masks, dilate_mask


class TestCombinePersonMasks:
    def test_union_of_instances(self) -> None:
        masks = np.zeros((2, 4, 4), dtype=np.float32)
        masks[0, 0:2, 0:2] = 1.0
        masks[1, 2:4, 2:4] = 1.0
        out = combine_person_masks(masks, out_size=(4, 4))
        assert out.dtype == np.uint8
        assert int(out[0, 0]) == 255 and int(out[3, 3]) == 255
        assert int(out[0, 3]) == 0

    def test_resizes_to_out_size(self) -> None:
        masks = np.ones((1, 4, 4), dtype=np.float32)
        assert combine_person_masks(masks, out_size=(8, 6)).shape == (6, 8)

    def test_no_instances_gives_empty_mask(self) -> None:
        masks = np.zeros((0, 4, 4), dtype=np.float32)
        assert int(combine_person_masks(masks, out_size=(4, 4)).sum()) == 0


class TestDilateMask:
    def test_zero_radius_is_passthrough(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[4:6, 4:6] = 255
        np.testing.assert_array_equal(dilate_mask(mask, 0), mask)

    def test_dilation_grows_area(self) -> None:
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[8:12, 8:12] = 255
        grown = dilate_mask(mask, 2)
        assert int((grown > 0).sum()) > int((mask > 0).sum())
        # 元の領域は必ず包含される(隠し漏れ方向に縮まない)
        assert bool((grown[mask > 0] == 255).all())

    def test_dilation_stays_binary(self) -> None:
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[5, 5] = 255
        grown = dilate_mask(mask, 1)
        assert set(np.unique(grown).tolist()) <= {0, 255}
```

- [ ] **Step 3: red を確認**

Run: `uv run pytest tests/core/test_detection.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'web_cam_mask.core.detection'`

- [ ] **Step 4: 実装**

`src/web_cam_mask/core/detection.py` を新規作成:

1. pocs/poc5_polytrace.py の :272-275(定数 4 つ)、:278-287(`combine_person_masks`)、:298-331(`PersonSegmenter`、torch narrow・retina_masks・アスペクトガード込み)を**そのまま移す**。import は必要なもの(`cv2` / `numpy` / `numpy.typing` / `MatLike` / `torch` / `ultralytics.YOLO`)だけをこのモジュール先頭に置く。※ :290 の `gate_field` は移さない(Task 2 の effects 行き)
2. 新規追加:

```python
def dilate_mask(mask: npt.NDArray[np.uint8], radius_px: int) -> npt.NDArray[np.uint8]:
    """マスクを楕円カーネルで膨張させる(非同期セグの鮮度ズレを「隠しすぎ」側に倒す)。"""
    if radius_px <= 0:
        return mask
    size = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask, kernel)
```

3. モジュール docstring: `"""Person segmentation (yolo11n-seg) and mask utilities."""`
4. `core/__init__.py` の import / `__all__` に `PersonSegmenter` / `combine_person_masks` / `dilate_mask` を追加(既存のアルファベット順を守る)

- [ ] **Step 5: green + 品質ゲート**

Run: `uv run pytest tests/core/test_detection.py -v && uv run ruff check src pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/web_cam_mask/core/detection.py src/web_cam_mask/core/__init__.py tests/core/test_detection.py
git commit  # "Add core.detection: person segmentation and mask utilities"
```

---

### Task 2: core/effects/polytrace.py(純関数パイプライン移植)

**Files:**
- Create: `src/web_cam_mask/core/effects/__init__.py`
- Create: `src/web_cam_mask/core/effects/polytrace.py`
- Create: `tests/core/test_polytrace.py`

**Interfaces:**
- Consumes: なし(detection とは独立 — `gate_field` は field 側なのでここ)
- Produces: PoC 5 の effect 面すべて: `ColorBGR` `Loop` `Mode` `PolygonWithHoles` `PolytraceParams` `compute_thresholds` `seed_of` `fill_color` `video_color` `to_luminance` `band_polygons` `triangulate_band` `build_soup` `apply_shatter` `render_soup` `gate_field` `working_size` `process_frame` + 定数(`FLOATS_PER_VERTEX` `COLOR_FILL_BGR` `PALETTE_BGR` `DEFAULT_BANDS` `DEFAULT_SPREAD` `DEFAULT_LFO_RATE` `DEFAULT_LFO_DEPTH` `DEFAULT_TOLERANCE` `DEFAULT_WORKING_WIDTH` `DEFAULT_MODE` ほか内部定数)
- **設計変更(spec 準拠)**: `PolytraceParams` に `gate_to_persons` フィールドを**含めない**(gate の所有は Task 3 の `PipelineConfig`)

- [ ] **Step 1: failing test を書く**

`tests/core/test_polytrace.py` を新規作成: tests/test_poc5.py から effect 面のテストを移植する。対象クラス: `TestComputeThresholds` `TestSeedOf` `TestColors` `TestToLuminance` `TestBandPolygons` `TestTriangulateBand` `TestBuildSoup` `TestApplyShatter` `TestRenderSoup` `TestGateField` `TestWorkingSize` `TestProcessFrame` とモジュールレベル helper(`_square_field` `_square_poly` `_sample_soup` `_person_like_frame` `_full_canvas_soup`)。変更点は 3 つだけ:
1. import を `from web_cam_mask.core.effects.polytrace import (...)` に
2. `TestProcessFrame` 内の `PolytraceParams(mode=Mode.FILL, gate_to_persons=...)` → `PolytraceParams(mode=Mode.FILL)`(フィールド削除の反映。gate の区別は `person_mask_work` の None/非 None で既に表現されている)
3. `TestCombinePersonMasks` は移植しない(Task 1 で detection 側に移植済み)

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/core/test_polytrace.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'web_cam_mask.core.effects'`

- [ ] **Step 3: 実装(移植)**

1. `src/web_cam_mask/core/effects/__init__.py`:

```python
"""Mask effects. Each effect module exposes params + process_frame."""
```

2. `src/web_cam_mask/core/effects/polytrace.py`: pocs/poc5_polytrace.py の :1-269(型・定数・`compute_thresholds`〜`render_soup`)、:290-295(`gate_field`)、:334-342(`COLOR_FILL_BGR` と `DEFAULT_*`)、:350-395(`PolytraceParams` `working_size` `process_frame`)を**そのまま移す**。差分は以下のみ:
   - モジュール docstring を「PolyTrace effect — 輝度バンド輪郭の earcut シャードメッシュ(移植元: PoC 5)」に
   - `PolytraceParams` から `gate_to_persons: bool = True` の 1 行を削除
   - CLI 面(:344-346 の live 定数、:398 以降の argparse / live / preview)は移さない
   - import は移した関数が使うものだけに整理
3. `core/__init__.py` は触らない(effects はサブパッケージ経由 `from web_cam_mask.core.effects.polytrace import ...` で参照する。エフェクトが増える前提で名前空間を汚さない)

- [ ] **Step 4: green + 品質ゲート**

Run: `uv run pytest tests/core -v && uv run ruff check src pocs tests && uv run pyright`
Expected: 全 PASS(tests/test_poc5.py も無退行)

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/core/effects tests/core/test_polytrace.py
git commit  # "Add core.effects.polytrace: port PoC 5 effect pipeline"
```

---

### Task 3: core/pipeline.py(3スレッド: capture / seg / render)

**Files:**
- Create: `src/web_cam_mask/core/pipeline.py`
- Create: `tests/core/test_pipeline.py`
- Modify: `src/web_cam_mask/core/__init__.py`

**Interfaces:**
- Consumes: `core.capture`(`FrameSource` `read_frame` `FrameReady` `ReadFailed` `EndOfStream` — read_frame は `frame_index` kwarg 必須、`FrameReady.frame` は **RGBA**)、`core.frames`(`FpsMeter(report_interval_s)` / `.tick(now)` / `.summary().mean_fps`、`bgr_to_rgba`)、`core.sink.FrameSink`(publish のシグネチャは実装前に `src/web_cam_mask/core/sink.py` を読んで確認)、`core.detection.dilate_mask`、`core.effects.polytrace`(`PolytraceParams` `process_frame` `working_size`)
- Produces: `PipelineConfig`(frozen dataclass — **duration を持たない**)、`SegmenterLike`(Protocol)、`CaptureEnded` / `CaptureFailed`(frozen dataclass、`CaptureStopReason = CaptureEnded | CaptureFailed`)、`should_publish(gated: bool, mask: npt.NDArray[np.uint8] | None) -> bool`、`run_pipeline(config: PipelineConfig, source: FrameSource, sink: FrameSink, segmenter: SegmenterLike | None) -> int`、`MAX_CONSECUTIVE_READ_FAILURES = 30`、`DEFAULT_MASK_DILATE_PX = 2`

- [ ] **Step 1: 純関数の failing test を書く**

`tests/core/test_pipeline.py` を新規作成(まず純関数分):

```python
import numpy as np

from web_cam_mask.core.pipeline import should_publish


class TestShouldPublish:
    def test_ungated_always_publishes(self) -> None:
        assert should_publish(gated=False, mask=None) is True

    def test_gated_holds_until_first_mask(self) -> None:
        assert should_publish(gated=True, mask=None) is False

    def test_gated_publishes_with_mask(self) -> None:
        mask = np.zeros((4, 4), dtype=np.uint8)
        assert should_publish(gated=True, mask=mask) is True
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/core/test_pipeline.py -v`
Expected: FAIL — ModuleNotFoundError

- [ ] **Step 3: pipeline を実装**

`src/web_cam_mask/core/pipeline.py`(下記が仕様。`sink.publish` / `FpsMeter` の正確な呼び出しは core を読んで合わせること):

```python
"""Threaded mask pipeline: capture / segmentation / render, all latest-wins.

設計は docs/superpowers/specs/2026-07-06-phase1-core-cli-design.md。
- capture スレッド: ブロッキング read 専任。最新フレームスロットを更新して notify。
- seg スレッド: 最新フレームを自分のペースでセグメント(処理中に来たフレームは捨てる)。
- render loop(メインスレッド): 新フレームを待って fx + publish。read を待たないので
  上限は fx コスト — 60fps ストレッチの根拠。
実行は常に無期限。KeyboardInterrupt が唯一の正常な対話的終了。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Protocol, assert_never

import cv2
import numpy as np
import numpy.typing as npt
from cv2.typing import MatLike

from web_cam_mask.core.capture import (
    EndOfStream,
    FrameReady,
    FrameSource,
    ReadFailed,
    read_frame,
)
from web_cam_mask.core.detection import dilate_mask
from web_cam_mask.core.effects.polytrace import PolytraceParams, process_frame, working_size
from web_cam_mask.core.frames import FpsMeter, bgr_to_rgba
from web_cam_mask.core.sink import FrameSink

MAX_CONSECUTIVE_READ_FAILURES = 30
FPS_REPORT_INTERVAL_S = 2.0
SEG_IDLE_WAIT_S = 0.005
RENDER_WAIT_TIMEOUT_S = 0.5
WORKER_JOIN_TIMEOUT_S = 1.0
DEFAULT_MASK_DILATE_PX = 2


class SegmenterLike(Protocol):
    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]: ...


@dataclass(frozen=True)
class PipelineConfig:
    camera_index: int
    server_name: str = "web-cam-mask"
    params: PolytraceParams = field(default_factory=PolytraceParams)
    gate_to_persons: bool = True
    mask_dilate_px: int = DEFAULT_MASK_DILATE_PX


@dataclass(frozen=True)
class CaptureEnded:
    """ソースが尽きた(EndOfStream)— 正常終了。"""


@dataclass(frozen=True)
class CaptureFailed:
    """read 失敗が連続許容回数を超えた — 異常終了。"""


CaptureStopReason = CaptureEnded | CaptureFailed


def should_publish(gated: bool, mask: npt.NDArray[np.uint8] | None) -> bool:
    """gate 有効時は初回マスクが届くまで publish しない(素顔を 1 フレームも流さない)。"""
    return not gated or mask is not None


class _SharedState:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.latest_frame: MatLike | None = None  # BGR
        self.frame_seq = 0
        self.latest_mask: npt.NDArray[np.uint8] | None = None
        self.seg_count = 0
        self.seg_failed = False
        self.capture_stopped: CaptureStopReason | None = None


def _capture_worker(state: _SharedState, source: FrameSource, stop: threading.Event) -> None:
    failures = 0
    read_index = 0
    reason: CaptureStopReason | None = None
    try:
        while not stop.is_set():
            frame_read = read_frame(source, frame_index=read_index)
            read_index += 1
            match frame_read:
                case ReadFailed():
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        reason = CaptureFailed()
                        break
                    continue
                case EndOfStream():
                    reason = CaptureEnded()
                    break
                case FrameReady(frame=frame_rgba):
                    failures = 0
                case _ as unreachable:
                    assert_never(unreachable)
            frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
            with state.cond:
                state.latest_frame = frame_bgr
                state.frame_seq += 1
                state.cond.notify_all()
    except Exception:
        reason = CaptureFailed()
        raise
    finally:
        with state.cond:
            state.capture_stopped = reason if reason is not None else CaptureEnded()
            state.cond.notify_all()


def _segmentation_worker(
    state: _SharedState,
    segmenter: SegmenterLike,
    dilate_px: int,
    working_width: int,
    stop: threading.Event,
) -> None:
    last_seq = 0
    try:
        while not stop.is_set():
            with state.cond:
                frame = state.latest_frame
                seq = state.frame_seq
            if frame is None or seq == last_seq:
                stop.wait(SEG_IDLE_WAIT_S)
                continue
            last_seq = seq
            frame_h, frame_w = frame.shape[:2]
            mask = segmenter.person_mask(frame, working_size(frame_w, frame_h, working_width))
            mask = dilate_mask(mask, dilate_px)
            with state.cond:
                state.latest_mask = mask
                state.seg_count += 1
    except Exception:
        with state.cond:
            state.seg_failed = True
            state.cond.notify_all()
        raise


def run_pipeline(
    config: PipelineConfig,
    source: FrameSource,
    sink: FrameSink,
    segmenter: SegmenterLike | None,
) -> int:
    """capture/seg/render の 3 スレッドパイプライン。I/O は構築済みを受け取り、解放は呼び出し側の責務。

    戻り値: 0 = 正常終了(EndOfStream / Ctrl+C)、1 = 異常(read 失敗連続 / seg 死亡)。
    """
    if config.gate_to_persons and segmenter is None:
        raise ValueError("gate_to_persons=True requires a segmenter")

    state = _SharedState()
    stop = threading.Event()
    capture_thread = threading.Thread(
        target=_capture_worker, args=(state, source, stop), name="capture", daemon=True
    )
    seg_thread: threading.Thread | None = None
    if config.gate_to_persons and segmenter is not None:
        seg_thread = threading.Thread(
            target=_segmentation_worker,
            args=(state, segmenter, config.mask_dilate_px, config.params.working_width, stop),
            name="segmentation",
            daemon=True,
        )

    meter = FpsMeter(report_interval_s=FPS_REPORT_INTERVAL_S)
    started = time.monotonic()
    frames = 0
    fx_ms_total = 0.0
    exit_code = 0
    last_rendered_seq = 0
    capture_thread.start()
    if seg_thread is not None:
        seg_thread.start()
    try:
        while True:
            with state.cond:
                state.cond.wait_for(
                    lambda: state.frame_seq != last_rendered_seq
                    or state.capture_stopped is not None
                    or state.seg_failed,
                    timeout=RENDER_WAIT_TIMEOUT_S,
                )
                seg_failed = state.seg_failed
                stopped = state.capture_stopped
                frame = state.latest_frame
                seq = state.frame_seq
                mask = state.latest_mask
            if seg_failed:
                # マスクアプリが検出死亡のまま流し続けるのは事故 — 即終了する
                print("segmentation worker died; stopping")
                exit_code = 1
                break
            if seq == last_rendered_seq:
                if stopped is None:
                    continue  # wait timeout — まだ何も来ていない
                match stopped:
                    case CaptureEnded():
                        exit_code = 0
                    case CaptureFailed():
                        print("too many consecutive read failures")
                        exit_code = 1
                    case _ as unreachable:
                        assert_never(unreachable)
                break
            last_rendered_seq = seq
            if frame is None or not should_publish(config.gate_to_persons, mask):
                continue  # warm-up: 初回マスク待ち
            t0 = time.perf_counter()
            out = process_frame(
                frame,
                config.params,
                mask if config.gate_to_persons else None,
                time.monotonic() - started,
            )
            fx_ms_total += (time.perf_counter() - t0) * 1000.0
            sink.publish(bgr_to_rgba(out))
            frames += 1
            meter.tick(time.monotonic())
    except KeyboardInterrupt:
        print("interrupted, shutting down")
    finally:
        stop.set()
        capture_thread.join(timeout=WORKER_JOIN_TIMEOUT_S)
        if seg_thread is not None:
            seg_thread.join(timeout=WORKER_JOIN_TIMEOUT_S)

    if frames > 0:
        with state.cond:
            seg_count = state.seg_count
        elapsed = max(time.monotonic() - started, 1e-6)
        print(
            f"frames={frames} fps={meter.summary().mean_fps:.1f} "
            f"fx={fx_ms_total / frames:.1f}ms seg_hz={seg_count / elapsed:.1f}"
        )
    return exit_code
```

実装ノート:
- render loop 終了判定は「stopped かつ **未描画フレームが残っていない**(seq == last_rendered_seq)」— capture が止まっても最後のフレームは描き切る
- capture が止まった後に stopped 判定に到達させるため、`_capture_worker` の finally は必ず `capture_stopped` を set して notify する(正常 break でも例外でも)
- `frame` は capture スレッドがスロットを**差し替える**だけで既存配列を変異させないので、lock 外での `process_frame` は安全

- [ ] **Step 4: 純関数テストが green を確認**

Run: `uv run pytest tests/core/test_pipeline.py -v`
Expected: 3 PASS

- [ ] **Step 5: スレッド統合テスト(fake 依存)の failing test → green**

`tests/core/test_pipeline.py` に追記。fake source は **既存パターンを再利用**する: `CameraSource(capture=FakeCaptureDevice([...frames...], opened_after_exhausted=False))`(tests/core/test_capture.py:15-31 に定義あり — conftest 化するか pipeline テスト内に同型を定義。重複定義するなら docstring で出typ元を明記)。フレーム枯渇 → `EndOfStream` → `CaptureEnded` がテストの終端になる(duration は存在しない):

```python
import pytest

from web_cam_mask.core.capture import CameraSource
from web_cam_mask.core.pipeline import PipelineConfig, run_pipeline


class RecordingSink:
    """FrameSink protocol 実装: publish されたフレームを記録するだけ。"""

    def __init__(self) -> None:
        self.published: list[np.ndarray] = []

    def publish(self, frame_rgba: np.ndarray) -> None:
        self.published.append(frame_rgba)


class InstantSegmenter:
    """即座に全面マスクを返す fake。呼び出し回数を記録する。"""

    def __init__(self) -> None:
        self.calls = 0

    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]:
        self.calls += 1
        width, height = out_size
        return np.full((height, width), 255, dtype=np.uint8)


class FailingSegmenter:
    def person_mask(
        self, frame_bgr: MatLike, out_size: tuple[int, int]
    ) -> npt.NDArray[np.uint8]:
        raise RuntimeError("model exploded")


def _frames(count: int) -> list[np.ndarray]:
    return [np.full((36, 64, 3), 128, dtype=np.uint8) for _ in range(count)]


def _source(count: int) -> CameraSource:
    return CameraSource(capture=FakeCaptureDevice(_frames(count), opened_after_exhausted=False))


class TestRunPipeline:
    def test_ungated_publishes_and_exits_zero_on_end_of_stream(self) -> None:
        sink = RecordingSink()
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, _source(5), sink, segmenter=None)
        assert code == 0
        # capture と render は非同期(latest-wins)なので全フレーム描画は保証されない
        assert 1 <= len(sink.published) <= 5

    def test_gated_publishes_after_first_mask(self) -> None:
        sink = RecordingSink()
        seg = InstantSegmenter()
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        code = run_pipeline(config, _source(50), sink, seg)
        assert code == 0
        assert len(sink.published) >= 1
        assert 1 <= seg.calls <= 50  # latest-wins: フレーム毎に呼ばれるとは限らない

    def test_gated_requires_segmenter(self) -> None:
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        with pytest.raises(ValueError):
            run_pipeline(config, _source(1), RecordingSink(), None)

    def test_seg_worker_death_exits_nonzero_and_publishes_nothing(self) -> None:
        sink = RecordingSink()
        config = PipelineConfig(camera_index=0, gate_to_persons=True)
        code = run_pipeline(config, _source(300), sink, FailingSegmenter())
        assert code == 1
        assert sink.published == []  # マスクが一度も来ないので何も流れない

    def test_capture_failure_exits_nonzero(self) -> None:
        # 開いたまま read だけ失敗し続けるデバイス → ReadFailed が 30 連続 → CaptureFailed
        source = CameraSource(capture=FakeCaptureDevice([], opened_after_exhausted=True))
        config = PipelineConfig(camera_index=0, gate_to_persons=False)
        code = run_pipeline(config, source, RecordingSink(), None)
        assert code == 1
```

注:
- `FakeCaptureDevice([], opened_after_exhausted=True)` が「open のまま read 失敗し続ける」挙動になるかは tests/core/test_capture.py の定義を読んで確認し、違えば同等の fake をこのファイルに定義する
- red → green の順で 1 本ずつ。スレッドを含むが、終端はすべて EndOfStream / 失敗条件で決まるので flaky にならない(実時間待ちのテストは書かない)

Run(red 確認 → 実装調整 →): `uv run pytest tests/core/test_pipeline.py -v`
Expected: 全 PASS

- [ ] **Step 6: export + 品質ゲート**

`core/__init__.py` に `PipelineConfig` / `SegmenterLike` / `run_pipeline` / `CaptureEnded` / `CaptureFailed` を追加。

Run: `uv run pytest && uv run ruff check src pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 7: Commit**

```bash
git add src/web_cam_mask/core/pipeline.py src/web_cam_mask/core/__init__.py tests/core/test_pipeline.py
git commit  # "Add core.pipeline: capture/seg/render threads with latest-wins"
```

---

### Task 4: camera.py を core/capture.py へ統合 + open_camera の fps リクエスト

**Files:**
- Modify: `src/web_cam_mask/core/capture.py`
- Delete: `src/web_cam_mask/camera.py`
- Modify: `src/web_cam_mask/cli.py`(import の付け替えのみ — コマンド本体は Task 5)
- Modify: `src/web_cam_mask/core/__init__.py`
- Modify: `tests/test_cli.py`(import と monkeypatch 先の更新のみ)
- Modify: `tests/core/test_capture.py`

**Interfaces:**
- Produces: `core.capture` に `WebcamInfo`(frozen dataclass: `index: int`, `backend: str`)、`list_webcams() -> list[WebcamInfo]`、`format_webcam_line(info: WebcamInfo) -> str` が加わる
- Produces: `open_camera(index: int, fps_request: float | None = None) -> CameraOpenResult` — open 成功後に `capture.set(cv2.CAP_PROP_FPS, fps_request)`(ベストエフォート、戻り値は無視してよい)。`None` は従来挙動

- [ ] **Step 1: failing test を書く**

`tests/core/test_capture.py` に追記:

```python
from web_cam_mask.core.capture import WebcamInfo, format_webcam_line


class TestWebcamListing:
    def test_format_webcam_line(self) -> None:
        info = WebcamInfo(index=1, backend="AVFOUNDATION")
        assert format_webcam_line(info) == "[1] backend=AVFOUNDATION"
```

(期待文字列は現 `src/web_cam_mask/camera.py` の実装を読んで正とする — tests/test_cli.py が `[0] backend=AVFOUNDATION` 形式を検証済み)

`open_camera` の fps リクエストは、`cv2.VideoCapture` を monkeypatch した fake(`isOpened()->True`、`set(prop, value)` を記録、`release()` no-op)で検証する:

```python
class FakeVideoCapture:
    def __init__(self) -> None:
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return True

    def set(self, prop: int, value: float) -> bool:
        self.set_calls.append((prop, value))
        return True

    def release(self) -> None:
        pass


class TestOpenCameraFpsRequest:
    def test_fps_request_is_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeVideoCapture()
        monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend: fake)
        result = open_camera(0, fps_request=60.0)
        assert isinstance(result, CameraSource)
        assert (cv2.CAP_PROP_FPS, 60.0) in fake.set_calls

    def test_no_request_sets_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeVideoCapture()
        monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend: fake)
        open_camera(0)
        assert fake.set_calls == []
```

(既存テストの import 群・fixture 流儀に合わせて調整。`noqa` は既存ファイルが N802 で使っている場合のみ踏襲)

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/core/test_capture.py -v -k "Webcam or FpsRequest"`
Expected: FAIL — ImportError / TypeError(fps_request 未対応)

- [ ] **Step 3: 実装**

1. `src/web_cam_mask/camera.py` の全内容(`WebcamInfo` `_capture_backend` `_probe_index` `list_webcams` `format_webcam_line` `MAX_PROBE_INDEX`)を `core/capture.py` に**そのまま**移し、`camera.py` を削除(`_capture_backend` が capture.py 既存の backend 選択と重複するなら統合してよい — 挙動は不変で)
2. `open_camera` を拡張:

```python
def open_camera(index: int, fps_request: float | None = None) -> CameraOpenResult:
    backend = _capture_backend()
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return CameraOpenFailed(index=index)
    if fps_request is not None:
        # ベストエフォート: カメラが対応しなければ黙って既定 fps のまま
        capture.set(cv2.CAP_PROP_FPS, fps_request)
    return CameraSource(capture=capture)
```

3. `cli.py` の `from web_cam_mask import camera` / `from web_cam_mask.camera import ...` を `from web_cam_mask.core.capture import ...` に付け替え(`camera.list_webcams()` → `list_webcams()`)
4. `tests/test_cli.py` の monkeypatch を **cli が参照する名前空間**に当てる: `monkeypatch.setattr("web_cam_mask.cli.list_webcams", lambda: fake_webcams)` 形式
5. `core/__init__.py` に `WebcamInfo` / `list_webcams` / `format_webcam_line` を追加

- [ ] **Step 4: green + 品質ゲート**

Run: `uv run pytest && uv run ruff check src pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/web_cam_mask tests
git commit  # "Move webcam listing into core.capture and add fps request"
```

---

### Task 5: CLI 本実装(headless パイプライン起動)

**Files:**
- Modify: `src/web_cam_mask/cli.py`(全面書き換え)
- Modify: `tests/test_cli.py`(起動系テスト追加)

**Interfaces:**
- Consumes: `core`(`open_camera` `CameraOpenFailed` `CameraSource` `release_source` `create_sink` `SyphonSink` `UnsupportedPlatform` `PipelineConfig` `run_pipeline` `PersonSegmenter` `list_webcams` `format_webcam_line`)、`core.effects.polytrace`(`Mode` `PolytraceParams` と DEFAULT_*)、`core.pipeline.DEFAULT_MASK_DILATE_PX`
- Produces: `web-cam-mask --web-cam-list` / `web-cam-mask [CAMERA_ID] [--mode] [--bands] [--spread] [--tolerance] [--working-width] [--gate/--no-gate] [--dilate] [--server-name] [--camera-fps]`(**duration オプション無し**)

- [ ] **Step 1: failing test を書く**

`tests/test_cli.py` に追記(既存 2 テストは維持。`_run_headless(config: PipelineConfig, camera_fps: float) -> int` を monkeypatch する):

```python
from web_cam_mask.core.pipeline import PipelineConfig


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
```

- [ ] **Step 2: red を確認**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 新テスト FAIL(`_run_headless` 不在 / 旧 `launch_gui` 呼び出し)

- [ ] **Step 3: cli.py を書き換え**

```python
"""web-cam-mask CLI: webcam listing and the headless mask pipeline."""

import sys
from typing import Annotated, assert_never

import typer

from web_cam_mask.core import (
    CameraOpenFailed,
    CameraSource,
    PersonSegmenter,
    PipelineConfig,
    SyphonSink,
    UnsupportedPlatform,
    create_sink,
    format_webcam_line,
    list_webcams,
    open_camera,
    release_source,
    run_pipeline,
)
from web_cam_mask.core.effects.polytrace import (
    DEFAULT_BANDS,
    DEFAULT_MODE,
    DEFAULT_SPREAD,
    DEFAULT_TOLERANCE,
    DEFAULT_WORKING_WIDTH,
    Mode,
    PolytraceParams,
)
from web_cam_mask.core.pipeline import DEFAULT_MASK_DILATE_PX

app = typer.Typer(add_completion=False)

DEFAULT_SERVER_NAME = "web-cam-mask"
DEFAULT_CAMERA_FPS_REQUEST = 60.0  # ストレッチ目標。カメラ非対応なら黙って既定 fps


def _print_webcam_list() -> None:
    webcams = list_webcams()
    if not webcams:
        typer.echo("No webcams found.")
        return
    for info in webcams:
        typer.echo(format_webcam_line(info))


def _run_headless(config: PipelineConfig, camera_fps: float) -> int:
    """実 I/O(カメラ / Syphon / YOLO)を構築して run_pipeline を回す。解放もここが持つ。"""
    opened = open_camera(config.camera_index, fps_request=camera_fps)
    match opened:
        case CameraOpenFailed(index=index):
            typer.echo(f"failed to open camera {index}", err=True)
            return 1
        case CameraSource() as source:
            pass
        case _ as unreachable:
            assert_never(unreachable)
    try:
        actual_fps = source.capture.get(cv2.CAP_PROP_FPS)
        typer.echo(f"camera fps: {actual_fps:.0f} (requested {camera_fps:.0f})")
        sink_result = create_sink(config.server_name, platform=sys.platform)
        match sink_result:
            case UnsupportedPlatform(platform=platform):
                typer.echo(f"unsupported platform: {platform}", err=True)
                return 1
            case SyphonSink() as sink:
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


@app.command()
def main(
    camera_id: Annotated[int | None, typer.Argument(help="Index of the webcam to open.")] = None,
    web_cam_list: Annotated[
        bool, typer.Option("--web-cam-list", help="List available webcams and exit.")
    ] = False,
    mode: Annotated[Mode, typer.Option(help="Shard coloring: fill / wire / video.")] = DEFAULT_MODE,
    bands: Annotated[int, typer.Option(help="Luminance band count (1-8).")] = DEFAULT_BANDS,
    spread: Annotated[float, typer.Option(help="Threshold spread (0-2).")] = DEFAULT_SPREAD,
    tolerance: Annotated[float, typer.Option(help="Contour simplify px.")] = DEFAULT_TOLERANCE,
    working_width: Annotated[
        int, typer.Option(help="Analysis width in px.")
    ] = DEFAULT_WORKING_WIDTH,
    gate: Annotated[
        bool, typer.Option("--gate/--no-gate", help="Mask detected persons only / whole frame.")
    ] = True,
    dilate: Annotated[
        int, typer.Option(help="Mask dilation radius in working px (safety margin).")
    ] = DEFAULT_MASK_DILATE_PX,
    server_name: Annotated[str, typer.Option(help="Syphon server name.")] = DEFAULT_SERVER_NAME,
    camera_fps: Annotated[
        float, typer.Option(help="Requested camera fps (best effort).")
    ] = DEFAULT_CAMERA_FPS_REQUEST,
) -> None:
    """Run the person-masking pipeline headless, publishing to Syphon until Ctrl+C."""
    if web_cam_list:
        _print_webcam_list()
        return
    params = PolytraceParams(
        bands=bands,
        spread=spread,
        tolerance=tolerance,
        mode=mode,
        working_width=working_width,
    )
    config = PipelineConfig(
        camera_index=camera_id if camera_id is not None else 0,
        server_name=server_name,
        params=params,
        gate_to_persons=gate,
        mask_dilate_px=dilate,
    )
    raise typer.Exit(code=_run_headless(config, camera_fps))
```

注:
- `import cv2` が `_run_headless` の実 fps ログに必要 — モジュール先頭へ
- `gui.py` はもう import しない(ファイルは残す)。`launch_gui` 呼び出しは消える
- typer の `Mode`(StrEnum)オプションは choices を自動生成する。動かない場合は `str` 受けにして `Mode(value)` 変換
- `source.capture.get` が `CaptureDevice` Protocol に無い場合(Protocol は read/isOpened/release のみ)、`get` を Protocol に足すのではなく **`isinstance(source.capture, cv2.VideoCapture)` で narrow してからログ**(fake には無いメソッドを Protocol に足して全 fake を壊さない)

- [ ] **Step 4: green + 品質ゲート**

Run: `uv run pytest && uv run ruff check src pocs tests && uv run pyright`
Expected: 全 PASS

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/cli.py tests/test_cli.py
git commit  # "Wire CLI to the headless mask pipeline"
```

---

### Task 6: live 検証(30fps 必達 / 60fps ストレッチ実測)+ difit review

- [ ] **Step 1: カメラ列挙**

Run: `uv run web-cam-mask --web-cam-list`
Expected: `[0] backend=AVFOUNDATION` 形式で 1 台以上

- [ ] **Step 2: gated 実測(本命)**

duration オプションは無いので、SIGINT で止めて summary を取る(zsh は非対話シェルで `&` 起動すると SIGINT を無視するので `set -m` が必要 — PoC 5 で確認済みのパターン):

```bash
set -m
uv run web-cam-mask 0 &
PID=$!
sleep 30
kill -INT $PID
wait $PID; echo "EXIT=$?"
```

Expected: 起動時に `camera fps: N (requested 60)`、終了時に `frames= fps= fx= seg_hz=` summary、EXIT=0。
判定:
- **fps >= 28 で必達クリア**
- カメラが 60fps を受けた場合(`camera fps: 60`)は **fps 50 以上でストレッチ達成**。実測値を記録
- fps < 28 の場合: `--no-gate` で再計測して render 側か seg 側かを切り分け、数値を記録(このタスクでは最適化しない — difit review の議題にする)
- Syphon 出力を受け側で1回目視確認: 人物が polytrace 化されており、起動直後に素顔フレームが流れないこと(warm-up 中は無出力)

- [ ] **Step 3: 全品質ゲート + roadmap 更新**

Run: `uv run pytest && uv run ruff check src pocs tests && uv run pyright`

`docs/superpowers/plans/2026-07-06-implementation-roadmap.md` に追記(別コミット): 要件変更(顔認識削除・全員マスク・duration 廃止・60fps ストレッチ)、Phase 1+2 統合完了、実測値。決定事項 1-3 の置き換えを spec への参照付きで記録。

- [ ] **Step 4: difit でステークホルダー review 依頼**

```bash
pnpm dlx difit HEAD main   # ブランチ運用の場合
```

提示するもの: 実測 fps(要求 60 に対する実 camera fps 込み)/ fx / seg_hz、warm-up の体感、dilate 2px の見え方、残課題(seg 間引きの要否、60fps 未達ならボトルネック分析)。
**merge はステークホルダー承認後。**

---

## Self-Review 結果

- スコープ: spec 成功条件 1(--web-cam-list)= Task 4-5、2(headless + warm-up + Ctrl+C)= Task 3/5/6、3(30fps 必達 / 60fps ストレッチ)= Task 3(capture 分離)/ 4(fps リクエスト)/ 6(実測)、4(品質ゲート)= 全タスク。duration はコードにもテストにも CLI にも現れない — 決定と一致
- 型整合: `PipelineConfig` / `SegmenterLike` / `CaptureStopReason` / `run_pipeline` / `should_publish` / `_run_headless(config, camera_fps)` の名前とシグネチャは定義タスクと参照タスクで一貫。`gate_to_persons` は PolytraceParams から削除(Task 2)し PipelineConfig が所有(Task 3)
- 既知の見込み箇所: sink.publish / FpsMeter / FakeCaptureDevice の詳細は「実装前に core / 既存テストを読む」指示付き。CaptureDevice Protocol に `get` が無い問題は Task 5 の注で isinstance narrow を指定済み
