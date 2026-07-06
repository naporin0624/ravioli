# polytrace --seed / --shade パラメータ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `--seed`(明度パターンのグローバル切替、再現可能)と `--shade`(シャードごとの明暗バラつき強度、0 = 均一)を CLI に追加する。デフォルトは現状の見た目と完全一致。

**Architecture:** `seeds_at` の sin 引数に `seed·74.7` を加算(seed=0 で現行式と厳密一致)。明度係数を `1 − span·shade·(1 − seed)` に一般化(shade=1 で現行式と厳密一致)。全関数 keyword デフォルト付きで既存呼び出しを壊さない。

**Tech Stack:** Python 3.12 / numpy / typer / pytest。pyright strict(src)+ ruff。

**Spec:** `docs/superpowers/specs/2026-07-06-polytrace-seed-shade-params-design.md`

## Global Constraints

- パッケージ名は **ravioli**(`src/ravioli/`、import は `from ravioli...`、CLI コマンドも `ravioli`)。web_cam_mask は存在しない
- デフォルト(`seed=0`, `shade=1.0`)の出力は現状と同一挙動
- `pyright`(strict, src)と `ruff check` を green にする: `uv run pyright && uv run ruff check`
- `Any` / `cast()` / type-ignore 禁止
- **Python を書く前に** `.claude/skills/` から `precise-type-modeling`・`explicit-primitive-conversion`・`early-return-guards`・`three-word-naming` の各 `SKILL.md` を読むこと
- コメントは「コードを見てもわからないこと」だけ(日本語)
- TDD: 先にテストを書き、失敗を確認してから実装(RED/GREEN の証跡をレポートに残す)
- `pocs/` と `tests/test_poc5.py` は対象外 — 触らない

---

### Task 1: seeds_at のグローバルシード + 明度スパンの shade スケール + CLI 公開

**Files:**
- Modify: `src/ravioli/core/effects/polytrace.py`(`seeds_at` / `triangulate_band` / `build_soup` に `seed`、`fill_color` / `fill_color_quantized` / `video_color` / `_triangle_color` / `_render_soup_grouped` / `_render_soup_video` / `render_soup` に `shade`、`PolytraceParams` に両フィールド、`process_frame` の配線)
- Modify: `src/ravioli/cli.py`(`--seed` / `--shade` オプション + `PolytraceParams` 配線)
- Modify: `README.md`(オプション表に 2 行)
- Test: `tests/core/test_polytrace.py`、`tests/test_cli.py`

**Interfaces:**
- Consumes: 既存 `seeds_at(centroids)`、`fill_color(band, seed)`、`video_color(sample_bgr, seed)`、`render_soup(canvas, soup, mode, source_bgr)`
- Produces(すべて keyword デフォルト付き、既存呼び出しは無変更で通る):
  ```python
  DEFAULT_SEED = 0
  DEFAULT_SHADE = 1.0
  SEED_OFFSET_SCALE = 74.7

  def seeds_at(centroids: npt.NDArray[np.float32], seed: int = DEFAULT_SEED) -> npt.NDArray[np.float32]: ...
  def triangulate_band(polys, band, inv_w, inv_h, seed: int = DEFAULT_SEED) -> soup: ...
  def build_soup(field, thresholds, tolerance, seed: int = DEFAULT_SEED) -> soup: ...
  def fill_color(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR: ...
  def fill_color_quantized(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR: ...
  def video_color(sample_bgr: ColorBGR, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR: ...
  def render_soup(canvas, soup, mode, source_bgr, shade: float = DEFAULT_SHADE) -> None: ...
  # PolytraceParams に seed: int = DEFAULT_SEED / shade: float = DEFAULT_SHADE
  ```
  明度式: `factor = 1.0 - span * shade * (1.0 - seed)`(fill: span=FILL_BRIGHTNESS_SPAN=0.25 / video: VIDEO_BRIGHTNESS_SPAN=0.3)。`shade=1.0` で従来の `base + span·seed` と数値一致(fill: 0.75+0.25·seed)。FILL_BRIGHTNESS_BASE / VIDEO_BRIGHTNESS_BASE 定数は不要になるため削除してよい

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` の `TestSeedsAt` に追加:

```python
    def test_zero_seed_matches_base_formula(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c), seeds_at(c, seed=0))

    def test_seed_changes_pattern(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        assert float(seeds_at(c, seed=1)[0]) != float(seeds_at(c, seed=0)[0])

    def test_same_seed_reproduces(self) -> None:
        c = np.array([[3.3, 8.8]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c, seed=42), seeds_at(c, seed=42))
```

`TestColors` に追加(既存の shade なし呼び出しのテストはそのまま = デフォルト一致の回帰網):

```python
    def test_shade_zero_makes_fill_uniform(self) -> None:
        assert fill_color(0, 0.1, shade=0.0) == fill_color(0, 0.9, shade=0.0)
        assert fill_color(0, 0.5, shade=0.0) == PALETTE_BGR[0]

    def test_shade_one_matches_legacy_fill(self) -> None:
        b, g, r = PALETTE_BGR[0]
        expected = (int(b * 0.875), int(g * 0.875), int(r * 0.875))
        assert fill_color(0, 0.5, shade=1.0) == expected

    def test_shade_zero_makes_video_uniform(self) -> None:
        assert video_color((100, 150, 200), 0.1, shade=0.0) == (100, 150, 200)

    def test_half_shade_narrows_video_span(self) -> None:
        dark = video_color((100, 100, 100), 0.0, shade=0.5)
        light = video_color((100, 100, 100), 1.0, shade=0.5)
        assert dark == (85, 85, 85)  # 1 - 0.3*0.5*(1-0) = 0.85
        assert light == (100, 100, 100)
```

`tests/test_cli.py` に配線テスト(既存 `test_motion_params_reach_polytrace_params` と同じ monkeypatch 流儀、`monkeypatch: pytest.MonkeyPatch` 注釈):

```python
def test_seed_and_shade_reach_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--seed", "42", "--shade", "0.5"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 42
    assert config.params.shade == 0.5


def test_seed_and_shade_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed == 0
    assert config.params.shade == 1.0
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py -k "SeedsAt or Colors" -v` と `uv run pytest tests/test_cli.py -k "seed_and_shade" -v`
Expected: FAIL(`seeds_at() got an unexpected keyword argument 'seed'` / `fill_color() got an unexpected keyword argument 'shade'` / `No such option: --seed`)

- [ ] **Step 3: 最小実装**

`polytrace.py`:

```python
DEFAULT_SEED = 0
DEFAULT_SHADE = 1.0
SEED_OFFSET_SCALE = 74.7  # 既存係数 127.1/311.7 と周期が偶然重ならない無理数風の値


def seeds_at(
    centroids: npt.NDArray[np.float32], seed: int = DEFAULT_SEED
) -> npt.NDArray[np.float32]:
    # (docstring は既存を維持し、seed 段落を 1 行追記: seed はハッシュ位相への
    #  グローバルオフセット。同じ seed なら常に同じパターンを再現する)
    q = np.floor(centroids).astype(np.float64)
    s = np.sin(q[:, 0] * 127.1 + q[:, 1] * 311.7 + float(seed) * SEED_OFFSET_SCALE) * 43758.5453
    return (s - np.floor(s)).astype(np.float32)
```

(既存 `seeds_at` の float64 昇格実装の形は保つこと — 上記は概形。実装の float64 昇格位置・docstring は現行コードに従い、sin 引数に第 3 項を足すだけにする)

明度関数(`FILL_BRIGHTNESS_BASE` / `VIDEO_BRIGHTNESS_BASE` は削除):

```python
FILL_BRIGHTNESS_SPAN = 0.25
VIDEO_BRIGHTNESS_SPAN = 0.3


def fill_color(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    base = PALETTE_BGR[band % len(PALETTE_BGR)]
    return _scale_color(base, 1.0 - FILL_BRIGHTNESS_SPAN * shade * (1.0 - seed))


def video_color(sample_bgr: ColorBGR, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    return _scale_color(sample_bgr, 1.0 - VIDEO_BRIGHTNESS_SPAN * shade * (1.0 - seed))


def fill_color_quantized(band: int, seed: float, shade: float = DEFAULT_SHADE) -> ColorBGR:
    return fill_color(band, quantize_seed(seed), shade)
```

`triangulate_band(..., seed: int = DEFAULT_SEED)` は `seeds_at(centroids, seed)` を呼ぶ。`build_soup(..., seed: int = DEFAULT_SEED)` は `triangulate_band(polys, band, inv_w, inv_h, seed)`。`render_soup(..., shade: float = DEFAULT_SHADE)` は `_render_soup_grouped` / `_render_soup_video` / `_triangle_color` に shade を伝搬。`PolytraceParams` に `seed: int = DEFAULT_SEED` / `shade: float = DEFAULT_SHADE` を追加し、`process_frame` で `build_soup(field, thresholds, params.tolerance, params.seed)`、`render_soup(canvas, soup, params.mode, frame_bgr, params.shade)`。

`cli.py`(import に `DEFAULT_SEED, DEFAULT_SHADE` 追加、`effect_fps` オプションの後に):

```python
    seed: Annotated[
        int, typer.Option(help="Global pattern seed for shard brightness layout.")
    ] = DEFAULT_SEED,
    shade: Annotated[
        float,
        typer.Option(min=0.0, max=1.0, help="Per-shard brightness variation (0 = uniform)."),
    ] = DEFAULT_SHADE,
```

`PolytraceParams(...)` に `seed=seed, shade=shade` を配線。

`README.md` のオプション表(`--effect-fps` 行の後)に:

```markdown
| `--seed` | `0` | 明度パターンのグローバルシード。値を変えるとシャードの明暗配置が別パターンになる(同値で再現) |
| `--shade` | `1.0` | シャードごとの明暗バラつきの強さ(0–1)。`0` で完全均一 |
```

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/ -q && uv run pyright && uv run ruff check`
Expected: 全 PASS(デフォルト引数により既存テストは無変更で green)

- [ ] **Step 5: Commit**

```bash
git add src/ravioli/core/effects/polytrace.py src/ravioli/cli.py tests/core/test_polytrace.py tests/test_cli.py README.md
git commit -m "feat: --seed(明度パターン切替)と --shade(明暗バラつき強度)を追加"
```

---

### Task 2: live 実測(メインセッションで実施 — subagent には出さない)

- [ ] `uv run ravioli 0 --no-gate --seed 42 --shade 0.3` で fps ≥ 55、seed/shade の効果を目視
- [ ] difit 再起動してレビュー依頼
