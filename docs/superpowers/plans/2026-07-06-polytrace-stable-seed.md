# polytrace 位置ベース seed 安定化 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 三角形の seed を通し番号ベースから重心位置ハッシュに置き換え、三角形数の増減で色が総入れ替えになるチラつきを解消する。

**Architecture:** `seeds_at(centroids)`(1 working px に floor 量子化 → 2D sin ハッシュ)を新設し、`triangulate_band` の `seed_base`/`tri_counter` 機構と `seed_of` を撤去。soup レイアウト・render 経路・state は不変。

**Tech Stack:** Python 3.12 / numpy / pytest。pyright strict(src)+ ruff。

**Spec:** `docs/superpowers/specs/2026-07-06-polytrace-stable-seed-design.md`

## Global Constraints

- fill/wire/video の見た目のスタイル(palette × 明度スケール、soup レイアウト、グループ化描画)は不変。変わるのは「明度が位置で決まる」ことだけ
- `pyright`(strict, src)と `ruff check` を green にする: `uv run pyright && uv run ruff check`
- `Any` / `cast()` / type-ignore 禁止
- **Python を書く前に** `.claude/skills/` から `precise-type-modeling`・`explicit-primitive-conversion`・`early-return-guards`・`three-word-naming` の各 `SKILL.md` を読むこと
- テスト実行はすべて `uv run pytest ...`
- コミットは worktree ブランチ上で行う。コメントは「コードを見てもわからないこと」だけ(日本語)
- `pocs/poc5_polytrace.py` と `tests/test_poc5.py` は別モジュールで対象外 — 触らない

---

### Task 1: seeds_at 導入 + seed_base 機構撤去

**Files:**
- Modify: `src/web_cam_mask/core/effects/polytrace.py`(`seed_of` 削除 → `seeds_at` 追加、`triangulate_band` シグネチャ変更、`build_soup` の累積削除)
- Test: `tests/core/test_polytrace.py`(`TestSeedOf` → `TestSeedsAt` 置換、`TestTriangulateBand` 更新、位置独立性の回帰テスト追加)

**Interfaces:**
- Consumes: 既存 `triangulate_band(polys, band, inv_w, inv_h, seed_base) -> tuple[soup, tri_count]`、`seed_of(i)`
- Produces:
  ```python
  def seeds_at(centroids: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...
  def triangulate_band(
      polys: list[PolygonWithHoles], band: int, inv_w: float, inv_h: float
  ) -> npt.NDArray[np.float32]: ...
  ```
  `seed_of` と `seed_base` 引数は core から消える。`build_soup` の外部シグネチャは不変

- [ ] **Step 1: 失敗するテストを書く**

`tests/core/test_polytrace.py` — import から `seed_of` を外し `seeds_at` を追加。`TestSeedOf` クラスを削除して置き換え:

```python
class TestSeedsAt:
    def test_deterministic(self) -> None:
        c = np.array([[5.3, 7.8]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(c), seeds_at(c.copy()))

    def test_in_unit_range(self) -> None:
        rng = np.random.default_rng(7)
        c = (rng.random((500, 2)) * 200.0).astype(np.float32)
        s = seeds_at(c)
        assert bool(np.all(s >= 0.0)) and bool(np.all(s < 1.0))

    def test_matches_hash_formula(self) -> None:
        c = np.array([[12.9, 34.2]], dtype=np.float32)
        raw = math.sin(12.0 * 127.1 + 34.0 * 311.7) * 43758.5453
        assert float(seeds_at(c)[0]) == pytest.approx(raw - math.floor(raw))

    def test_same_cell_perturbation_keeps_seed(self) -> None:
        a = np.array([[10.1, 20.1]], dtype=np.float32)
        b = np.array([[10.9, 20.9]], dtype=np.float32)
        np.testing.assert_array_equal(seeds_at(a), seeds_at(b))

    def test_different_cells_differ(self) -> None:
        a = np.array([[10.5, 20.5]], dtype=np.float32)
        b = np.array([[11.5, 20.5]], dtype=np.float32)
        assert float(seeds_at(a)[0]) != float(seeds_at(b)[0])
```

`TestTriangulateBand` を新シグネチャに更新(`seed_base=0` を全削除、戻り値の unpack を単一に)。`test_seed_base_changes_seeds` を削除し、回帰の本丸に置換:

```python
    def test_seed_ignores_other_polygons(self) -> None:
        # 通し番号 seed の退行防止: 前に別ポリゴンがあっても同じ場所の三角形は同じ seed
        alone = triangulate_band([_square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        far = PolygonWithHoles(
            outer=np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=np.float32),
            holes=(),
        )
        with_filler = triangulate_band([far, _square_poly()], band=0, inv_w=0.1, inv_h=0.1)
        alone_tris = alone.reshape(-1, 3, FLOATS_PER_VERTEX)
        both_tris = with_filler.reshape(-1, 3, FLOATS_PER_VERTEX)
        # filler の三角形の後ろに square の三角形が続く。square 部分の seed が単独時と一致
        square_seeds_alone = np.sort(alone_tris[:, 0, 4])
        square_seeds_with = np.sort(both_tris[-len(alone_tris):, 0, 4])
        np.testing.assert_array_equal(square_seeds_with, square_seeds_alone)
```

他に `triangulate_band(..., seed_base=0)` を使う既存テスト(`TestTriangulateBand` 内 3 箇所と `TestRenderSoup` のヘルパー 1 箇所、行番号は現状 193/199/215/249/289 付近)を新シグネチャに合わせて修正する。`test_vertex_layout_and_normalization` が seed 値そのものを assert している場合は位置ハッシュの期待値に更新。

- [ ] **Step 2: 失敗を確認**

Run: `uv run pytest tests/core/test_polytrace.py -v -k "SeedsAt or TriangulateBand"`
Expected: FAIL(`ImportError: cannot import name 'seeds_at'`)

- [ ] **Step 3: 最小実装**

`polytrace.py` の `seed_of` を削除し、同じ位置に:

```python
def seeds_at(centroids: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """(T, 2) の重心(working px)から位置ハッシュ seed (T,) を返す。

    1 working px に floor 量子化してからハッシュするため、輪郭の煮え立ちによる
    1px 未満の重心の揺れでは seed(= 色)が変わらない。三角形の通し番号に
    依存しないので、三角形数の増減が他の三角形の色に波及しない。
    式はデモ WGSL の fract(sin(dot(p, (127.1, 311.7))) * 43758.5453) の 2D 版。
    """
    q = np.floor(centroids)
    s = np.sin(q[:, 0] * 127.1 + q[:, 1] * 311.7) * 43758.5453
    return (s - np.floor(s)).astype(np.float32)
```

`triangulate_band` から `seed_base` 引数と `tri_counter` を削除し、seed 生成を差し替え:

```python
def triangulate_band(
    polys: list[PolygonWithHoles],
    band: int,
    inv_w: float,
    inv_h: float,
) -> npt.NDArray[np.float32]:
    """ポリゴン群を earcut し、[x, y, cx, cy, seed, band] × 頂点の soup を返す。"""
    chunks: list[npt.NDArray[np.float32]] = []
    for poly in polys:
        rings = [poly.outer, *poly.holes]
        verts = np.concatenate(rings)
        ring_ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        indices = mapbox_earcut.triangulate_float32(verts, ring_ends)
        if len(indices) == 0:
            continue
        tri = verts[indices].reshape(-1, 3, 2)  # (T, 3, 2) 働き解像度 px
        tri_count = len(tri)
        centroids = tri.mean(axis=1)  # (T, 2)
        seeds = seeds_at(centroids.astype(np.float32))
        scale = np.array([inv_w, inv_h], dtype=np.float32)
        chunk = np.empty((tri_count, 3, FLOATS_PER_VERTEX), dtype=np.float32)
        chunk[:, :, 0:2] = tri * scale
        chunk[:, :, 2:4] = (centroids * scale)[:, np.newaxis, :]
        chunk[:, :, 4] = seeds[:, np.newaxis]
        chunk[:, :, 5] = float(band)
        chunks.append(chunk.reshape(-1, FLOATS_PER_VERTEX))
    if not chunks:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    return np.concatenate(chunks)
```

`build_soup` の呼び出しを更新(`seed_base` 累積を削除):

```python
    for band, threshold in enumerate(thresholds):
        polys = band_polygons(field, threshold, tolerance)
        soup = triangulate_band(polys, band, inv_w, inv_h)
        if soup.size > 0:
            chunks.append(soup)
```

- [ ] **Step 4: 全テスト green を確認**

Run: `uv run pytest tests/ -q && uv run pyright && uv run ruff check`
Expected: 全 PASS(poc5 のテストは別モジュールなので不変)

- [ ] **Step 5: Commit**

```bash
git add src/web_cam_mask/core/effects/polytrace.py tests/core/test_polytrace.py
git commit -m "feat: seed を通し番号から重心位置ハッシュに変更(色の総入れ替えを解消)"
```

---

### Task 2: live 実測検証(メインセッションで実施 — subagent には出さない)

- [ ] `uv run web-cam-mask 0 --no-gate --smooth 0.6 --effect-fps 15` で色の安定を目視、fps ≥ 55
- [ ] difit でステークホルダーレビュー依頼
