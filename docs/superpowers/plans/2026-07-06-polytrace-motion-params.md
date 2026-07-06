# polytrace 動き抑制パラメータ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CLI パラメータ(`--lfo-rate` / `--lfo-depth` / `--smooth` / `--effect-fps`)で polytrace の脈動・震え・更新速度を抑えられるようにする。デフォルトは現状の見た目と完全一致。

**Architecture:** `process_frame` を pure なまま `PolytraceState`(frozen dataclass)を引数/戻り値で引き回す方式に拡張。EMA 平滑化はゲート前の生輝度フィールドに適用し、soup 再構築は effect-fps の tick でだけ行い間は前回 soup を保持。render loop(pipeline.py)はローカル変数で state を持つだけ。

**Tech Stack:** Python 3.12 / numpy / OpenCV / typer / pytest。pyright strict(src)+ ruff。

**Spec:** `docs/superpowers/specs/2026-07-06-polytrace-motion-params-design.md`

## Global Constraints

- デフォルト起動(新オプション未指定)の出力は現状とバイト単位で同一挙動(effect_fps=0.0 = 毎 tick 再構築、smooth=0.0 = EMA なし)
- `pyright`(strict, src)と `ruff check` を各タスクの最後に必ず green にする: `uv run pyright && uv run ruff check`
- `Any` / `cast()` / type-ignore 禁止。dataclass は frozen。タグ付き分岐は match + `assert_never`
- **Python を書く前に** リポジトリの `.claude/skills/` から `precise-type-modeling`・`explicit-primitive-conversion`・`branching-modeled-state-with-match`・`early-return-guards`・`three-word-naming` の各 `SKILL.md` を読むこと
- 関数名は 3 単語以内(three-word-naming)。分岐は早期 return / guard 優先で、return で終わる分岐の後の `else` を書かない(early-return-guards)
- テスト実行はすべて `uv run pytest ...`
- コミットは worktree ブランチ上でタスクごとに行う(ステークホルダー承認済みの範囲。main には触れない)
- コメントは「コードを見てもわからないこと」だけに書く。既存コメントの流儀(日本語、設計判断の理由)に合わせる

---

### Task 1: PolytraceState 導入 + process_frame シグネチャ変更(挙動変更なし)

**Files:**
- Modify: `src/web_cam_mask/core/effects/polytrace.py`(`PolytraceParams` の直後に `PolytraceState` を追加、`process_frame` の署名と戻り値を変更)
- Modify: `src/web_cam_mask/core/pipeline.py:259-265`(呼び出し部で state を引き回す)
- Test: `tests/core/test_polytrace.py`(`TestProcessFrame` の 2 テストを 3 要素 unpack に更新 + state pass-through テスト追加)

**Interfaces:**
- Consumes: 既存 `process_frame(frame_bgr, params, person_mask_work, time_sec) -> tuple[MatLike, int]`
- Produces: 後続タスクが依存する新署名:
  ```python
  @dataclass(frozen=True)
  class PolytraceState:
      smoothed_field: npt.NDArray[np.float32] | None = None
      held_soup: npt.NDArray[np.float32] | None = None
      next_effect_tick: float = 0.0

  def process_frame(
      frame_bgr: MatLike,
      params: PolytraceParams,
      person_mask_work: npt.NDArray[np.uint8] | None,
      time_sec: float,
      state: PolytraceState,
  ) -> tuple[MatLike, int, PolytraceState]: ...
  ```
  初期状態は `PolytraceState()`(全フィールドにデフォルトあり。専用定数は作らない)。
  `state` は必須引数にする — デフォルト引数 `= PolytraceState()` は ruff B008(関数呼び出しをデフォルトに置くな)に抵触する

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` の import に `PolytraceState` を追加し、`TestProcessFrame` の既存 2 テストの unpack を 3 要素に変え、新テストを追加:

```python
    def test_returns_state_with_rebuilt_soup(self) -> None:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL)
        out, triangle_count, state = process_frame(
            frame, params, person_mask_work=None, time_sec=0.0, state=PolytraceState()
        )
        assert isinstance(state, PolytraceState)
        # デフォルト(effect_fps=0)では毎回再構築し、その soup を state に保持する
        assert state.held_soup is not None
        assert len(state.held_soup) == triangle_count * 3
```

既存 2 テストの変更(該当行のみ):

```python
        out, triangle_count, _state = process_frame(
            frame, params, person_mask_work=mask, time_sec=0.0, state=PolytraceState()
        )
```

```python
        out, _triangle_count, _state = process_frame(
            frame, params, person_mask_work=None, time_sec=0.0, state=PolytraceState()
        )
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py::TestProcessFrame -v`
Expected: FAIL(`ImportError: cannot import name 'PolytraceState'`)

- [ ] **Step 3: 最小実装**

`polytrace.py` の `PolytraceParams` 定義の直後に追加:

```python
@dataclass(frozen=True)
class PolytraceState:
    """`process_frame` 呼び出し間で引き回す時系列状態。

    process_frame を pure に保つため、mutable なエフェクトクラスではなく
    frozen dataclass を引数/戻り値で受け渡す。render loop(メインスレッド)
    だけが読み書きするのでロックは不要。
    """

    smoothed_field: npt.NDArray[np.float32] | None = None
    held_soup: npt.NDArray[np.float32] | None = None
    next_effect_tick: float = 0.0
```

`process_frame` の署名・戻りを変更(soup 構築部はまだ毎回実行のまま):

```python
def process_frame(
    frame_bgr: MatLike,
    params: PolytraceParams,
    person_mask_work: npt.NDArray[np.uint8] | None,
    time_sec: float,
    state: PolytraceState,
) -> tuple[MatLike, int, PolytraceState]:
```

docstring の 1 行目を `"""1 フレームを処理し `(出力フレーム, 三角形数, 新 state)` を返す。` に更新。関数末尾を:

```python
    render_soup(canvas, soup, params.mode, frame_bgr)
    new_state = PolytraceState(
        smoothed_field=state.smoothed_field,
        held_soup=soup,
        next_effect_tick=state.next_effect_tick,
    )
    return canvas, triangle_count, new_state
```

`pipeline.py` の render loop(`run_pipeline` 内、`interval = 1.0 / config.render_fps` の直前あたり)にローカル state を追加し、呼び出しを更新:

```python
    fx_state = PolytraceState()
```

```python
            out, latest_triangle_count, fx_state = process_frame(
                frame,
                config.params,
                mask if config.gate_to_persons else None,
                time.monotonic() - started,
                fx_state,
            )
```

import 行を更新: `from web_cam_mask.core.effects.polytrace import PolytraceParams, PolytraceState, process_frame, working_size`(1 行が長ければ括弧改行)。

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/core/ -v && uv run pyright && uv run ruff check`
Expected: 全 PASS(pipeline のテストも 3 要素戻りに追従して green)

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/core/effects/polytrace.py src/web_cam_mask/core/pipeline.py tests/core/test_polytrace.py
git commit -m "refactor: process_frame に PolytraceState を導入(挙動変更なし)"
```

---

### Task 2: EMA 時間平滑化(`smooth` パラメータ)

**Files:**
- Modify: `src/web_cam_mask/core/effects/polytrace.py`(`smooth_field` 関数 + `PolytraceParams.smooth` + `process_frame` への組み込み)
- Test: `tests/core/test_polytrace.py`(`TestSmoothField` クラス追加)

**Interfaces:**
- Consumes: Task 1 の `PolytraceState`(`smoothed_field` フィールド)
- Produces:
  ```python
  DEFAULT_SMOOTH = 0.0

  def smooth_field(
      field: npt.NDArray[np.uint8],
      prev: npt.NDArray[np.float32] | None,
      smooth: float,
  ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32] | None]: ...
  ```
  戻りは `(下流に渡す uint8 フィールド, 次フレームに引き継ぐ float32 累積)`。`smooth=0.0` は `(field, None)` の恒等。`PolytraceParams` に `smooth: float = DEFAULT_SMOOTH` が増える

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` に追加(import に `smooth_field` を追加):

```python
class TestSmoothField:
    def test_zero_smooth_is_identity_and_stateless(self) -> None:
        field = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out, acc = smooth_field(field, prev=None, smooth=0.0)
        assert out is field
        assert acc is None

    def test_first_frame_seeds_accumulator(self) -> None:
        field = np.full((3, 4), 200, dtype=np.uint8)
        out, acc = smooth_field(field, prev=None, smooth=0.8)
        assert acc is not None
        np.testing.assert_array_equal(out, field)
        assert acc.dtype == np.float32

    def test_smoothing_damps_frame_to_frame_noise(self) -> None:
        rng = np.random.default_rng(42)
        base = np.full((20, 20), 128.0, dtype=np.float32)
        noisy_a = (base + rng.normal(0.0, 20.0, base.shape)).clip(0, 255).astype(np.uint8)
        noisy_b = (base + rng.normal(0.0, 20.0, base.shape)).clip(0, 255).astype(np.uint8)
        raw_diff = np.abs(noisy_b.astype(np.int32) - noisy_a.astype(np.int32)).mean()
        out_a, acc = smooth_field(noisy_a, prev=None, smooth=0.8)
        out_b, _acc = smooth_field(noisy_b, prev=acc, smooth=0.8)
        smoothed_diff = np.abs(out_b.astype(np.int32) - out_a.astype(np.int32)).mean()
        assert smoothed_diff < raw_diff * 0.5

    def test_shape_mismatch_resets_accumulator(self) -> None:
        prev = np.full((10, 10), 50.0, dtype=np.float32)
        field = np.full((20, 20), 200, dtype=np.uint8)
        out, acc = smooth_field(field, prev=prev, smooth=0.8)
        # 旧サイズの累積は捨てて新フィールドから再スタート
        np.testing.assert_array_equal(out, field)
        assert acc is not None and acc.shape == (20, 20)
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py::TestSmoothField -v`
Expected: FAIL(`ImportError: cannot import name 'smooth_field'`)

- [ ] **Step 3: 最小実装**

`polytrace.py` の `to_luminance` の直後に追加:

```python
DEFAULT_SMOOTH = 0.0


def smooth_field(
    field: npt.NDArray[np.uint8],
    prev: npt.NDArray[np.float32] | None,
    smooth: float,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32] | None]:
    """輝度フィールドの時間 EMA。カメラノイズ由来の輪郭の煮え立ちを抑える。

    ゲート前の生輝度に適用する前提(ゲート後に平滑化すると人物移動時に
    マスク外へシャードが残像として漏れる)。smooth=0 は完全な恒等で
    累積も持たない。累積サイズが合わない時(working_width 変更等)は捨てて
    新フィールドから再スタートする。
    """
    if smooth == 0.0:
        return field, None
    if prev is None or prev.shape != field.shape:
        acc = field.astype(np.float32)
    else:
        acc = smooth * prev + (1.0 - smooth) * field.astype(np.float32)
    return np.rint(acc).astype(np.uint8), acc
```

`PolytraceParams` にフィールド追加(`jitter: float = 0.0` の後):

```python
    smooth: float = DEFAULT_SMOOTH
```

`process_frame` の `field = to_luminance(small)` 直後に組み込み:

```python
    field = to_luminance(small)
    field, smoothed_acc = smooth_field(field, state.smoothed_field, params.smooth)
    if person_mask_work is not None:
        field = gate_field(field, person_mask_work)
```

末尾の `new_state` 生成で `smoothed_field=smoothed_acc` を渡すよう変更。

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/core/ -v && uv run pyright && uv run ruff check`
Expected: 全 PASS(smooth デフォルト 0.0 なので既存テストは不変)

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/core/effects/polytrace.py tests/core/test_polytrace.py
git commit -m "feat: 輝度フィールドの時間EMA平滑化 smooth パラメータを追加"
```

---

### Task 3: effect-fps(soup 再構築レート制御)

**Files:**
- Modify: `src/web_cam_mask/core/effects/polytrace.py`(`PolytraceParams.effect_fps` + `process_frame` の再構築ゲート)
- Test: `tests/core/test_polytrace.py`(`TestProcessFrameEffectFps` クラス追加)

**Interfaces:**
- Consumes: Task 1 の `PolytraceState.held_soup` / `next_effect_tick`
- Produces: `PolytraceParams` に `effect_fps: float = DEFAULT_EFFECT_FPS`(`DEFAULT_EFFECT_FPS = 0.0`)。`effect_fps > 0` のとき soup 再構築(thresholds + build_soup + apply_shatter)は `time_sec >= state.next_effect_tick` の tick でだけ実行、間は `state.held_soup` を再利用。canvas 合成(fill + render_soup)は毎呼び出し実行

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` に追加:

```python
class TestProcessFrameEffectFps:
    def _run(
        self, time_sec: float, state: PolytraceState, effect_fps: float = 5.0
    ) -> tuple[int, PolytraceState]:
        frame = _person_like_frame()
        params = PolytraceParams(mode=Mode.FILL, effect_fps=effect_fps)
        _out, triangle_count, new_state = process_frame(
            frame, params, person_mask_work=None, time_sec=time_sec, state=state
        )
        return triangle_count, new_state

    def test_holds_soup_between_ticks(self) -> None:
        # effect_fps=5 → interval 0.2s。0.05s 後はまだ tick 前なので同一 soup を保持
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=0.05, state=s1)
        assert s2.held_soup is s1.held_soup

    def test_rebuilds_at_tick(self) -> None:
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=0.25, state=s1)
        assert s2.held_soup is not s1.held_soup
        assert s2.next_effect_tick > s1.next_effect_tick

    def test_effect_fps_zero_rebuilds_every_call(self) -> None:
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState(), effect_fps=0.0)
        _tris, s2 = self._run(time_sec=0.001, state=s1, effect_fps=0.0)
        assert s2.held_soup is not s1.held_soup

    def test_triangle_count_comes_from_held_soup(self) -> None:
        tris1, s1 = self._run(time_sec=0.0, state=PolytraceState())
        tris2, s2 = self._run(time_sec=0.05, state=s1)
        assert s1.held_soup is not None
        assert tris2 == tris1 == len(s1.held_soup) // 3

    def test_long_stall_does_not_burst(self) -> None:
        # 大幅遅延後も next_effect_tick は現在時刻の 1 interval 以内に留まり、
        # 以降の tick が間隔ゼロで連続再構築(バースト)しない
        _tris, s1 = self._run(time_sec=0.0, state=PolytraceState())
        _tris, s2 = self._run(time_sec=10.0, state=s1)
        assert s2.next_effect_tick >= 10.0 - 0.2
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py::TestProcessFrameEffectFps -v`
Expected: FAIL(`TypeError: PolytraceParams.__init__() got an unexpected keyword argument 'effect_fps'`)

- [ ] **Step 3: 最小実装**

`polytrace.py` に定数とフィールドを追加:

```python
DEFAULT_EFFECT_FPS = 0.0  # 0 = 毎 render tick 再構築(従来挙動)
```

`PolytraceParams` の `smooth` の後に:

```python
    effect_fps: float = DEFAULT_EFFECT_FPS
```

`process_frame` の soup 構築部(`thresholds = ...` から `soup = apply_shatter(...)` まで)を再構築ゲートで包む:

```python
    rebuild = (
        params.effect_fps == 0.0
        or state.held_soup is None
        or time_sec >= state.next_effect_tick
    )
    if rebuild:
        thresholds = compute_thresholds(
            params.bands, params.spread, params.lfo_rate, params.lfo_depth, time_sec
        )
        soup = build_soup(field, thresholds, params.tolerance)
        soup = apply_shatter(soup, time_sec, params.explode, params.rotate, params.jitter)
        if params.effect_fps > 0.0:
            # render loop と同じスパイラル防止則: 遅延しても 1 interval 分しか
            # 巻き戻さない(ないと停滞後に間隔ゼロの再構築バーストが起こる)。
            interval = 1.0 / params.effect_fps
            next_effect_tick = max(state.next_effect_tick + interval, time_sec - interval)
        else:
            next_effect_tick = state.next_effect_tick
    else:
        soup = state.held_soup
        next_effect_tick = state.next_effect_tick
    triangle_count = len(soup) // 3
```

末尾の `new_state` 生成を `next_effect_tick=next_effect_tick` に更新。

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/core/ -v && uv run pyright && uv run ruff check`
Expected: 全 PASS

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/core/effects/polytrace.py tests/core/test_polytrace.py
git commit -m "feat: effect-fps で soup 再構築レートを制御(間は前回シャード保持)"
```

---

### Task 4: CLI 公開(--lfo-rate / --lfo-depth / --smooth / --effect-fps)+ README

**Files:**
- Modify: `src/web_cam_mask/cli.py:105-184`(新オプション 4 つ + `PolytraceParams` への配線)
- Modify: `README.md`(CLI オプション表に 4 行追加)
- Test: `tests/test_cli.py`(配線テスト + 範囲外拒否テスト)
- Test: `tests/core/test_polytrace.py`(`TestComputeThresholds` に lfo_depth=0 の時間非依存テストを 1 本追加)

**Interfaces:**
- Consumes: Task 2 の `PolytraceParams.smooth` / `DEFAULT_SMOOTH`、Task 3 の `PolytraceParams.effect_fps` / `DEFAULT_EFFECT_FPS`、既存 `DEFAULT_LFO_RATE` / `DEFAULT_LFO_DEPTH`
- Produces: CLI オプション。ヘルプ文言は下記コードの通り

- [ ] **Step 1: 失敗するテストを書く**

`tests/test_cli.py` に追加(既存 `test_run_invokes_pipeline_with_config` と同じ monkeypatch 流儀):

```python
def test_motion_params_reach_polytrace_params(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(
        app,
        [
            "0",
            "--lfo-rate", "0.5",
            "--lfo-depth", "0",
            "--smooth", "0.6",
            "--effect-fps", "15",
        ],
    )
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.lfo_rate == 0.5
    assert config.params.lfo_depth == 0.0
    assert config.params.smooth == 0.6
    assert config.params.effect_fps == 15.0


def test_motion_params_defaults_preserve_current_behavior(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("web_cam_mask.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.lfo_rate == 0.98
    assert config.params.lfo_depth == 0.21
    assert config.params.smooth == 0.0
    assert config.params.effect_fps == 0.0


def test_smooth_out_of_range_is_rejected() -> None:
    result = runner.invoke(app, ["0", "--smooth", "1.5"])
    assert result.exit_code != 0
```

`tests/core/test_polytrace.py` の `TestComputeThresholds` に追加(`--lfo-depth 0` で脈動が完全に止まることの根拠テスト):

```python
    def test_zero_depth_is_time_invariant(self) -> None:
        a = compute_thresholds(bands=3, spread=1.0, lfo_rate=0.98, lfo_depth=0.0, time_sec=0.0)
        b = compute_thresholds(bands=3, spread=1.0, lfo_rate=0.98, lfo_depth=0.0, time_sec=12.34)
        assert a == b
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/test_cli.py -v -k "motion_params or smooth_out"`
Expected: FAIL(`No such option: --lfo-rate`)。`test_zero_depth_is_time_invariant` は既存実装で最初から PASS する(公開の裏付けテストであり赤にはならない — それで正しい)

- [ ] **Step 3: 最小実装**

`cli.py` の import に追加: `DEFAULT_LFO_RATE, DEFAULT_LFO_DEPTH, DEFAULT_SMOOTH, DEFAULT_EFFECT_FPS`(既存の polytrace import 行に追記)。

`main()` の `working_width` パラメータの後に追加:

```python
    lfo_rate: Annotated[
        float, typer.Option(min=0.0, help="Threshold LFO rate in Hz.")
    ] = DEFAULT_LFO_RATE,
    lfo_depth: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Threshold LFO depth (0 = no pulsing).")
    ] = DEFAULT_LFO_DEPTH,
    smooth: Annotated[
        float,
        typer.Option(min=0.0, max=0.95, help="Temporal luminance smoothing (0 = off)."),
    ] = DEFAULT_SMOOTH,
    effect_fps: Annotated[
        float,
        typer.Option(min=0.0, help="Shard rebuild rate in Hz (0 = every render tick)."),
    ] = DEFAULT_EFFECT_FPS,
```

`PolytraceParams(...)` 生成に配線:

```python
    params = PolytraceParams(
        bands=bands,
        spread=spread,
        lfo_rate=lfo_rate,
        lfo_depth=lfo_depth,
        tolerance=tolerance,
        mode=mode,
        working_width=working_width,
        smooth=smooth,
        effect_fps=effect_fps,
    )
```

`README.md` の CLI オプション表(既存の表を探して同じ書式で)に 4 行追加:

```markdown
| `--lfo-rate` | 0.98 | しきい値 LFO の周波数 Hz。輪郭の脈動速度 |
| `--lfo-depth` | 0.21 | しきい値 LFO の深さ(0–1)。`0` で脈動停止 |
| `--smooth` | 0.0 | 輝度フィールドの時間平滑化(0–0.95)。輪郭の細かい震えを抑える |
| `--effect-fps` | 0 | シャード再構築レート Hz。`0` = 毎 render tick。下げるとコマ送りの見た目になる |
```

(表の列構成が実際の README と違う場合は README 側の書式に合わせて同内容を記載)

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/ -v && uv run pyright && uv run ruff check`
Expected: 全 PASS

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/cli.py tests/test_cli.py tests/core/test_polytrace.py README.md
git commit -m "feat: 動き抑制 CLI オプション --lfo-rate/--lfo-depth/--smooth/--effect-fps を公開"
```

---

### Task 5: live 実測検証(メインセッションで実施 — subagent には出さない)

**Files:** なし(検証のみ)

- [ ] **Step 1: デフォルト起動の回帰確認**

Run: `uv run web-cam-mask 0`(数秒観察して Ctrl+C)
Expected: 定期ログで `fps=55+` 維持、見た目が従来どおり(激しいまま = デフォルト不変の確認)

- [ ] **Step 2: 動き抑制の効果確認**

Run: `uv run web-cam-mask 0 --lfo-depth 0 --smooth 0.6 --effect-fps 15`
Expected: 脈動なし・輪郭の震えが目視で減少・シャードが約 15Hz のコマ送り。fps ログは 55+ のまま(soup 保持 tick は再構築より軽い)

- [ ] **Step 3: ステークホルダーレビュー**

difit を起動してブランチ全体の diff をレビュー依頼する。
