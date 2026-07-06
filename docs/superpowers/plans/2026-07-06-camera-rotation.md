# Camera Rotation (--rotate) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 物理的に 90°/180°/270° 回転して設置された webcam に `--rotate` CLI オプションで対応する。回転はキャプチャスレッドが YOLO 検出前に適用する。

**Architecture:** `core/frames.py` に `Rotation` 型（`Literal[0, 90, 180, 270]`、時計回り）と純関数 `rotate_bgr` を追加。`PipelineConfig` に `rotation` フィールドを追加し、`_capture_worker` がフレーム受信直後に回転してから共有スロットに格納する。下流（seg / render / sink)は回転を一切知らない。CLI は int で受けて境界で `Rotation` にパースする。

**Tech Stack:** Python 3.12, cv2.rotate, typer, pytest。新規依存なし。

**Spec:** `docs/superpowers/specs/2026-07-06-camera-rotation-design.md`

## Global Constraints

- worktree: `/Users/napochaan/ghq/github.com/naporin0624/web-cam-mask/.claude/worktrees/camera-rotation`（branch `worktree-camera-rotation`）。全コマンドはこの worktree で実行する
- pyright エラー 0 / ruff エラー 0 を維持（husky pre-commit が強制する）
- `Any` / `cast()` / type-ignore 禁止（precise-type-modeling）。union 分岐は `match` + `case _ as unreachable: assert_never(unreachable)`（branching-modeled-state-with-match）
- 回転角は**時計回り**の度数。`0` も `Rotation` union の正規メンバー（「回転なし」を boolean で表現しない）
- コメントはコードから読み取れない制約のみ。過去の文脈への言及禁止
- 各タスク完了時に commit（メッセージは既存リポジトリ慣行の `feat:` / `test:` プレフィクス）

---

### Task 1: `Rotation` 型と `rotate_bgr` 純関数

**Files:**
- Modify: `src/web_cam_mask/core/frames.py`（末尾に追加）
- Test: `tests/core/test_frames.py`（末尾に追加）

**Interfaces:**
- Consumes: なし（純関数）
- Produces: `type Rotation = Literal[0, 90, 180, 270]` と `def rotate_bgr(frame: BgrFrame, rotation: Rotation) -> BgrFrame`。Task 2 が `from web_cam_mask.core.frames import Rotation, rotate_bgr` で使う

- [ ] **Step 1: Write the failing tests**

`tests/core/test_frames.py` の末尾に追加。既存 import に `from web_cam_mask.core.frames import ...` があるので、そこに `Rotation, rotate_bgr` を足す（既存の import 形式に合わせること）。

```python
class TestRotateBgr:
    """2x3(h=2, w=3) の非対称フレームで 4 方向の画素位置を厳密に検証する。

    各画素の B チャンネルに一意な値を入れる:
        [[0, 1, 2],
         [3, 4, 5]]
    """

    @staticmethod
    def _asymmetric_frame() -> np.ndarray:
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        frame[:, :, 0] = np.arange(6, dtype=np.uint8).reshape(2, 3)
        return frame

    def test_rotate_0_returns_frame_unchanged(self) -> None:
        frame = self._asymmetric_frame()
        result = rotate_bgr(frame, 0)
        assert np.array_equal(result, frame)

    def test_rotate_90_clockwise_pixel_positions(self) -> None:
        # 時計回り 90°: (h=2, w=3) -> (h=3, w=2)。左下の画素が左上に来る。
        result = rotate_bgr(self._asymmetric_frame(), 90)
        assert result.shape == (3, 2, 3)
        expected = np.array([[3, 0], [4, 1], [5, 2]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_180_pixel_positions(self) -> None:
        result = rotate_bgr(self._asymmetric_frame(), 180)
        assert result.shape == (2, 3, 3)
        expected = np.array([[5, 4, 3], [2, 1, 0]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_270_clockwise_pixel_positions(self) -> None:
        # 時計回り 270° = 反時計回り 90°: 右上の画素が左上に来る。
        result = rotate_bgr(self._asymmetric_frame(), 270)
        assert result.shape == (3, 2, 3)
        expected = np.array([[2, 5], [1, 4], [0, 3]], dtype=np.uint8)
        assert np.array_equal(result[:, :, 0], expected)

    def test_rotate_90_then_270_is_identity(self) -> None:
        frame = self._asymmetric_frame()
        assert np.array_equal(rotate_bgr(rotate_bgr(frame, 90), 270), frame)

    def test_rotate_90_four_times_is_identity(self) -> None:
        frame = self._asymmetric_frame()
        result = frame
        for _ in range(4):
            result = rotate_bgr(result, 90)
        assert np.array_equal(result, frame)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/napochaan/ghq/github.com/naporin0624/web-cam-mask/.claude/worktrees/camera-rotation && uv run pytest tests/core/test_frames.py -v`
Expected: FAIL — `ImportError: cannot import name 'Rotation'`（または `rotate_bgr`）

- [ ] **Step 3: Write minimal implementation**

`src/web_cam_mask/core/frames.py` — import に `Literal, assert_never` を追加（`from typing import Literal, assert_never`）し、末尾に追加:

```python
type Rotation = Literal[0, 90, 180, 270]
"""カメラの物理設置向きを補正する時計回りの回転角(度)。0 = 補正なし。"""


def rotate_bgr(frame: BgrFrame, rotation: Rotation) -> BgrFrame:
    match rotation:
        case 0:
            return frame
        case 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        case 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        case 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        case _ as unreachable:
            assert_never(unreachable)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/core/test_frames.py -v`
Expected: PASS（既存テスト含め全件）

- [ ] **Step 5: Quality gate + commit**

```bash
uv run ruff check src tests && uv run pyright src tests
git add src/web_cam_mask/core/frames.py tests/core/test_frames.py
git commit -m "feat: add Rotation type and rotate_bgr for physically rotated cameras"
```

---

### Task 2: `PipelineConfig.rotation` とキャプチャワーカーでの適用

**Files:**
- Modify: `src/web_cam_mask/core/pipeline.py:50-57`（`PipelineConfig`）、`pipeline.py:93`（`_capture_worker` シグネチャと本体）、`pipeline.py:179-181`（Thread args）
- Test: `tests/core/test_pipeline.py`（末尾に追加）

**Interfaces:**
- Consumes: Task 1 の `Rotation`, `rotate_bgr`（`from web_cam_mask.core.frames import ...`）
- Produces: `PipelineConfig(rotation: Rotation = 0)` — Task 3 の CLI が `PipelineConfig(..., rotation=...)` で渡す

- [ ] **Step 1: Write the failing test**

`tests/core/test_pipeline.py` の末尾（`TestRunPipeline` クラス内）に追加。`_frames()` は (h=36, w=64) の横長フレームを返すので、90° 回転後に publish される RGBA は (h=64, w=36) になるはず:

```python
    def test_rotation_90_publishes_portrait_frames(self) -> None:
        sink = RecordingSink()
        source = CameraSource(capture=PacedCaptureDevice(_frames(5), delay_s=0.01))
        config = PipelineConfig(camera_index=0, gate_to_persons=False, rotation=90)
        code = run_pipeline(config, source, sink, segmenter=None)
        assert code == 0
        assert len(sink.published) >= 1
        # 入力 (h=36, w=64) の横長が、90° 回転で縦長 (h=64, w=36) として publish される
        assert all(frame.shape[:2] == (64, 36) for frame in sink.published)

    def test_default_rotation_is_zero(self) -> None:
        config = PipelineConfig(camera_index=0)
        assert config.rotation == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/core/test_pipeline.py -v -k rotation`
Expected: FAIL — `TypeError: PipelineConfig.__init__() got an unexpected keyword argument 'rotation'`

- [ ] **Step 3: Write minimal implementation**

`src/web_cam_mask/core/pipeline.py` に 4 箇所の変更:

(a) import を更新（既存の frames import 行に追加）:

```python
from web_cam_mask.core.frames import FpsMeter, Rotation, bgr_to_rgba, rotate_bgr
```

(b) `PipelineConfig` にフィールド追加（`render_fps` の後）:

```python
@dataclass(frozen=True)
class PipelineConfig:
    camera_index: int
    server_name: str = "web-cam-mask"
    params: PolytraceParams = field(default_factory=PolytraceParams)
    gate_to_persons: bool = True
    mask_dilate_px: int = DEFAULT_MASK_DILATE_PX
    render_fps: float = DEFAULT_RENDER_FPS
    rotation: Rotation = 0
```

(c) `_capture_worker` のシグネチャに `rotation` を追加し、`FrameReadyBgr` 受信直後に回転:

```python
def _capture_worker(
    state: _SharedState, source: FrameSource, rotation: Rotation, stop: threading.Event
) -> None:
```

`match frame_read:` 内の `FrameReadyBgr` case を変更:

```python
                case FrameReadyBgr(frame=frame_bgr):
                    failures = 0
                    # 回転はここ(検出より上流)で 1 回だけ。下流は回転を知らない。
                    frame_bgr = rotate_bgr(frame_bgr, rotation)
```

(d) `run_pipeline` 内の Thread 生成に `config.rotation` を渡す:

```python
    capture_thread = threading.Thread(
        target=_capture_worker,
        args=(state, source, config.rotation, stop),
        name="capture",
        daemon=True,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/core/test_pipeline.py -v`
Expected: PASS（既存テスト含め全件 — 既存テストは rotation 未指定なのでデフォルト 0 で挙動不変）

- [ ] **Step 5: Quality gate + commit**

```bash
uv run ruff check src tests && uv run pyright src tests
git add src/web_cam_mask/core/pipeline.py tests/core/test_pipeline.py
git commit -m "feat: rotate captured frames upstream of detection via PipelineConfig.rotation"
```

---

### Task 3: CLI `--rotate` オプション

**Files:**
- Modify: `src/web_cam_mask/cli.py`
- Test: `tests/test_cli.py`（末尾に追加）

**Interfaces:**
- Consumes: Task 1 の `Rotation`（`from web_cam_mask.core.frames import Rotation`）、Task 2 の `PipelineConfig(rotation=...)`
- Produces: CLI オプション `--rotate 0|90|180|270`（デフォルト 0）と `def parse_rotation(value: int) -> Rotation`

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py` の末尾に追加。既存の `test_run_invokes_pipeline_with_config`（61 行目付近）と同じ `_run_headless` monkeypatch パターンを使う。captured の型は既存テストのものをそのまま踏襲すること:

```python
def test_rotate_option_reaches_pipeline_config(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--rotate", "90"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 90


def test_rotate_defaults_to_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, PipelineConfig] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    assert captured["config"].rotation == 0


def test_rotate_rejects_invalid_angle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("web_cam_mask.cli._run_headless", lambda config, camera_fps: 0)
    result = runner.invoke(app, ["0", "--rotate", "45"])
    assert result.exit_code == 2
    assert "45" in result.output
```

注: 既存テストが `PipelineConfig` を import 済みか確認し、無ければ import に追加する。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v -k rotate`
Expected: FAIL — `--rotate` は未知のオプションなので 3 件すべて落ちる（前 2 件は exit_code 2 で、`test_rotate_rejects_invalid_angle` も出力に "45" が含まれず落ちる）

- [ ] **Step 3: Write minimal implementation**

`src/web_cam_mask/cli.py` に 3 箇所の変更:

(a) import 追加:

```python
from web_cam_mask.core.frames import Rotation
```

(b) パース関数を追加（`_print_webcam_list` の前あたり）。pyright は literal パターンの match で `int` を `Literal[0, 90, 180, 270]` に narrow するので `cast` 不要:

```python
def parse_rotation(value: int) -> Rotation:
    """CLI 境界で int を Rotation に狭める。不正値は typer の usage error (exit 2)。"""
    match value:
        case 0 | 90 | 180 | 270:
            return value
        case _:
            raise typer.BadParameter(f"{value} is not one of 0, 90, 180, 270")
```

(c) `main` にオプションを追加（`render_fps` パラメータの後）:

```python
    rotate: Annotated[
        int,
        typer.Option(help="Clockwise camera rotation in degrees: 0, 90, 180, or 270."),
    ] = 0,
```

`PipelineConfig` 構築の直前でパースし、`config` に渡す:

```python
    rotation = parse_rotation(rotate)
```

```python
    config = PipelineConfig(
        camera_index=resolved_camera_index,
        server_name=server_name,
        params=params,
        gate_to_persons=gate,
        mask_dilate_px=dilate,
        render_fps=render_fps,
        rotation=rotation,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS（既存テスト含め全件）

- [ ] **Step 5: Full quality gate + commit**

```bash
uv run pytest && uv run ruff check src tests && uv run pyright src tests
git add src/web_cam_mask/cli.py tests/test_cli.py
git commit -m "feat: add --rotate CLI option for portrait-mounted cameras"
```

---

## 完了確認（実機スモークテスト、実装後に手動）

縦向き設置したカメラで:

```bash
uv run web-cam-mask 0 --rotate 90 --no-gate
```

Syphon Recorder 等で受けて、出力が縦長かつ上下が正しいことを目視確認する。`--rotate 270` で逆向き設置もカバーできることを確認。
