# polytrace seed-source 切替 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** seed 導出を `--seed-source index | position`(StrEnum、デフォルト `index`)で切替可能にし、デフォルト起動の挙動を現行 main とビット同一に戻す。位置ベース安定化はオプトイン。

**Architecture:** `seed_of`(main の math ベース実装)を復元し、`triangle_seeds(source, centroids, start_index, seed)` が match で INDEX / POSITION を分岐。`triangulate_band` は `(soup, tri_count)` 戻りと `seed_base` 累積を復活(main と同じ)。`seeds_at` は不変。

**Tech Stack:** Python 3.12 / numpy / typer / pytest。pyright strict(src)+ ruff。

**Spec:** `docs/superpowers/specs/2026-07-07-polytrace-seed-source-design.md`

## Global Constraints

- パッケージは **ravioli**(`src/ravioli/`、CLI コマンド `ravioli`)
- **デフォルト(seed_source=index, seed=0)は main とビット同一の seed 系列**。INDEX モードは main と同じ per-triangle `math.sin` 経路(`seed_of`)を使うこと — np.sin への置換は libm の ULP 差リスクがあるため禁止
- `uv run pytest tests/ -q && uv run pyright && uv run ruff check` を green に
- `Any` / `cast()` / type-ignore 禁止。StrEnum 分岐は match + `case _ as unreachable: assert_never(unreachable)`
- **Python を書く前に** `.claude/skills/` から `precise-type-modeling`・`branching-modeled-state-with-match`・`explicit-primitive-conversion`・`early-return-guards`・`three-word-naming` の各 `SKILL.md` を読むこと
- コメントは「コードを見てもわからないこと」だけ(日本語)
- TDD: 先にテストを書き、失敗を確認してから実装(RED/GREEN の証跡をレポートに残す)
- `pocs/` / `tests/test_poc5.py` は触らない

---

### Task 1: SeedSource 切替の実装

**Files:**
- Modify: `src/ravioli/core/effects/polytrace.py`(`SeedSource` / `seed_of` 復元 / `triangle_seeds` / `triangulate_band` / `build_soup` / `PolytraceParams.seed_source` / `process_frame` 配線)
- Modify: `src/ravioli/cli.py`(`--seed-source` オプション + 配線)
- Modify: `README.md`(表 1 行追加 + `--seed` 説明微修正 + 動きセクションに 1 段落)
- Test: `tests/core/test_polytrace.py`、`tests/test_cli.py`

**Interfaces:**
- Consumes: 既存 `seeds_at(centroids, seed=0)`、`triangulate_band(polys, band, inv_w, inv_h, seed=0) -> soup`、`build_soup(field, thresholds, tolerance, seed=0)`
- Produces:
  ```python
  class SeedSource(StrEnum):
      INDEX = "index"
      POSITION = "position"

  DEFAULT_SEED_SOURCE = SeedSource.INDEX

  def seed_of(i: int) -> float: ...  # main の実装を verbatim 復元

  def triangle_seeds(
      source: SeedSource,
      centroids: npt.NDArray[np.float32],
      start_index: int,
      seed: int,
  ) -> npt.NDArray[np.float32]: ...

  def triangulate_band(
      polys: list[PolygonWithHoles],
      band: int,
      inv_w: float,
      inv_h: float,
      source: SeedSource = DEFAULT_SEED_SOURCE,
      seed: int = DEFAULT_SEED,
      seed_base: int = 0,
  ) -> tuple[npt.NDArray[np.float32], int]: ...

  def build_soup(
      field, thresholds, tolerance,
      source: SeedSource = DEFAULT_SEED_SOURCE,
      seed: int = DEFAULT_SEED,
  ) -> npt.NDArray[np.float32]: ...
  # PolytraceParams に seed_source: SeedSource = DEFAULT_SEED_SOURCE
  ```
  `triangulate_band` の戻り値がタプルに戻るため、position 系の既存テスト呼び出しも unpack 更新が必要

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` — 旧 main の `TestSeedOf` を復元(import に `seed_of`, `SeedSource`, `triangle_seeds` を追加):

```python
class TestSeedOf:
    def test_deterministic(self) -> None:
        assert seed_of(42) == seed_of(42)

    def test_in_unit_range(self) -> None:
        assert all(0.0 <= seed_of(i) < 1.0 for i in range(1000))

    def test_matches_demo_formula(self) -> None:
        s = math.sin(7 * 127.1 + 311.7) * 43758.5453
        assert seed_of(7) == pytest.approx(s - math.floor(s))


class TestTriangleSeeds:
    def test_index_source_matches_seed_of(self) -> None:
        c = np.zeros((3, 2), dtype=np.float32)
        got = triangle_seeds(SeedSource.INDEX, c, start_index=10, seed=0)
        expected = np.array([seed_of(10 + t) for t in range(3)], dtype=np.float32)
        np.testing.assert_array_equal(got, expected)

    def test_index_source_applies_seed_offset(self) -> None:
        c = np.zeros((2, 2), dtype=np.float32)
        got = triangle_seeds(SeedSource.INDEX, c, start_index=0, seed=5)
        expected = np.array([seed_of(5), seed_of(6)], dtype=np.float32)
        np.testing.assert_array_equal(got, expected)

    def test_position_source_matches_seeds_at(self) -> None:
        c = np.array([[12.9, 34.2], [3.3, 8.8]], dtype=np.float32)
        np.testing.assert_array_equal(
            triangle_seeds(SeedSource.POSITION, c, start_index=99, seed=42),
            seeds_at(c, seed=42),
        )
```

デフォルト = main 挙動の回帰網(`TestTriangulateBand` に追加。position 用の既存テストは `source=SeedSource.POSITION` を明示 + タプル unpack に更新):

```python
    def test_default_index_seeds_shift_with_filler(self) -> None:
        # デフォルト(INDEX)は main と同じ通し番号 seed: 前に別ポリゴンが入ると
        # 後続の seed 列がズレる(この挙動こそが main とビット同一である証拠)
        alone, alone_count = triangulate_band([_square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        far = PolygonWithHoles(
            outer=np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=np.float32),
            holes=(),
        )
        with_filler, _ = triangulate_band([far, _square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        alone_tris = alone.reshape(-1, 3, FLOATS_PER_VERTEX)
        both_tris = with_filler.reshape(-1, 3, FLOATS_PER_VERTEX)
        expected = np.array(
            [seed_of(t) for t in range(alone_count)], dtype=np.float32
        )
        np.testing.assert_array_equal(alone_tris[:, 0, 4], expected)
        assert not np.array_equal(both_tris[-len(alone_tris):, 0, 4], alone_tris[:, 0, 4])
```

`tests/test_cli.py`(既存流儀の monkeypatch + `pytest.MonkeyPatch` 注釈):

```python
def test_seed_source_reaches_params(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0", "--seed-source", "position"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.POSITION


def test_seed_source_defaults_to_index(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_headless(config: PipelineConfig, camera_fps: float) -> int:
        captured["config"] = config
        return 0

    monkeypatch.setattr("ravioli.cli._run_headless", fake_headless)
    result = runner.invoke(app, ["0"])
    assert result.exit_code == 0
    config = captured["config"]
    assert isinstance(config, PipelineConfig)
    assert config.params.seed_source == SeedSource.INDEX
```

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py -k "SeedOf or TriangleSeeds or TriangulateBand" -v` / `uv run pytest tests/test_cli.py -k seed_source -v`
Expected: FAIL(`ImportError: cannot import name 'seed_of'` 等)

- [ ] **Step 3: 最小実装**

`polytrace.py` — `seeds_at` の直前に main の `seed_of` を verbatim 復元:

```python
def seed_of(i: int) -> float:
    s = math.sin(i * 127.1 + 311.7) * 43758.5453
    return s - math.floor(s)
```

`SeedSource` / `DEFAULT_SEED_SOURCE`(`Mode` StrEnum と同じ流儀。定義位置は `seeds_at` 群の近く):

```python
class SeedSource(StrEnum):
    INDEX = "index"
    POSITION = "position"


DEFAULT_SEED_SOURCE = SeedSource.INDEX
```

`triangle_seeds`(match + assert_never):

```python
def triangle_seeds(
    source: SeedSource,
    centroids: npt.NDArray[np.float32],
    start_index: int,
    seed: int,
) -> npt.NDArray[np.float32]:
    """seed 導出の分岐。INDEX は main 従来の通し番号列(math.sin 経路のまま —
    np.sin に置き換えると libm の ULP 差で main とのビット同一性が壊れうる)。"""
    match source:
        case SeedSource.INDEX:
            return np.array(
                [seed_of(start_index + seed + t) for t in range(len(centroids))],
                dtype=np.float32,
            )
        case SeedSource.POSITION:
            return seeds_at(centroids, seed)
        case _ as unreachable:
            assert_never(unreachable)
```

`triangulate_band` — seed 生成を `triangle_seeds(source, centroids, seed_base + 累積, seed)` に差し替え、poly ループで tri_count を累積して `(soup, band 内の総三角形数)` を返す(main の旧実装と同じ構造。docstring の 1 行目も main のものに戻す)。`build_soup` — main と同様に band 横断で `seed_base` を累積:

```python
    seed_base = 0
    for band, threshold in enumerate(thresholds):
        polys = band_polygons(field, threshold, tolerance)
        soup, tri_count = triangulate_band(polys, band, inv_w, inv_h, source, seed, seed_base)
        seed_base += tri_count
        if soup.size > 0:
            chunks.append(soup)
```

(具体的な引数は Produces のシグネチャに従うこと。POSITION モードでは seed_base は使われないが累積コストは無視できるためモードで分岐しない)

`PolytraceParams` に `seed_source: SeedSource = DEFAULT_SEED_SOURCE` を追加し、`process_frame` の `build_soup(...)` 呼び出しへ `params.seed_source, params.seed` を配線。

`cli.py` — import に `SeedSource, DEFAULT_SEED_SOURCE` を追加し、`--seed` オプションの直前に:

```python
    seed_source: Annotated[
        SeedSource,
        typer.Option(
            help="Seed derivation: index = legacy (colors reshuffle as triangles change) / "
            "position = stable colors by location."
        ),
    ] = DEFAULT_SEED_SOURCE,
```

`PolytraceParams(...)` に `seed_source=seed_source` を配線。

`README.md` — オプション表の `--seed` 行の前に:

```markdown
| `--seed-source` | `index` | seed の導出方式: `index` = 従来(三角形数が変わると色が入れ替わる)/ `position` = 位置ベース(同じ場所のシャードが同じ色を保つ) |
```

「動きに関するパラメータの振る舞い」セクション末尾(組み合わせ例の前)に 1 小節:

```markdown
#### `--seed-source` — シャードの色が毎フレーム入れ替わるのを止める

既定の `index` では三角形の通し番号から明度を決めるため、三角形数が 1 つ変わるだけで以降のシャード全部の明暗が入れ替わります(従来の見た目)。`--seed-source position` にすると重心位置から明度を決めるので、同じ場所のシャードはフレームをまたいで同じ明暗を保ち、チラつきが大きく減ります。
```

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/ -q && uv run pyright && uv run ruff check`
Expected: 全 PASS(position 系既存テストは `source=SeedSource.POSITION` 明示 + unpack 更新済みであること)

- [ ] **Step 5: Commit**

```bash
git add src/ravioli/core/effects/polytrace.py src/ravioli/cli.py tests/core/test_polytrace.py tests/test_cli.py README.md
git commit -m "feat: --seed-source で seed 導出を切替(デフォルト index = main と同一挙動)"
```

---

### Task 2: live 実測(メインセッションで実施 — subagent には出さない)

- [ ] `uv run ravioli 0 --no-gate` デフォルトで fps ≥ 55(main 同一挙動)
- [ ] `uv run ravioli 0 --no-gate --seed-source position` で色安定を目視
- [ ] difit 再起動してレビュー依頼
