# polytrace 位置ベース seed 安定化 設計(2026-07-06)

## 背景と決定

- 現状の seed は三角形の**通し番号**ベース(`seed_of(tri_counter + t)`、build_soup が band 横断で累積)。どこか 1 箇所で三角形数が 1 個増減すると、それ以降の全三角形の番号がずれて**色が総入れ替え**になり、「poly が毎回変わる」チラつきの最大要因になっている(動き抑制パラメータ導入時に将来課題として明記済み)
- ステークホルダー決定: **重心位置から seed を導出する位置ベース方式**に置き換える。同じ場所にできた三角形は、形や個数が多少変わっても同じ色を保つ

## ゴール

三角形数の増減が他の三角形の色に波及しない。静止シーン(+ `--smooth`)でシャードの色が安定する。fps 性能は不変。

## 設計

### `seeds_at`(core/effects/polytrace.py)

```python
def seeds_at(centroids: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """(T, 2) の重心(working px)から位置ハッシュ seed (T,) を返す。"""
    q = np.floor(centroids)
    s = np.sin(q[:, 0] * 127.1 + q[:, 1] * 311.7) * 43758.5453
    return (s - np.floor(s)).astype(np.float32)
```

- ハッシュ式はデモ WGSL / 既存 `seed_of` と同系の `fract(sin(dot(p, (127.1, 311.7))) * 43758.5453)` の 2D 版
- **1 working px グリッドに floor 量子化**してからハッシュする。重心の 1px 未満の揺れ(輪郭の煮え立ち)では seed が変わらない。セル境界をまたぐと変わるが、影響はその三角形 1 個に閉じる(従来の全体総入れ替えとは別次元)
- 量子化は working 解像度(既定 ww120)の px 単位 — 三角形の典型サイズ(数 px〜)より十分細かく、隣接三角形が同色に潰れすぎない

### seed_base / tri_counter 機構の撤去

seed が位置のみに依存するため通し番号は不要になる:

- `triangulate_band(polys, band, inv_w, inv_h, seed_base) -> (soup, tri_count)` → **`triangulate_band(polys, band, inv_w, inv_h) -> soup`**(tri_count は呼び出し側で不要になる)
- `build_soup` の `seed_base` 累積を削除
- `seed_of` は core から削除(位置ベース化で未使用。PoC の `poc5_polytrace` は別モジュールで対象外)

### 変わるもの / 変わらないもの

- **変わる**: fill/wire の明度パターンと video の明度が「位置で決まる」ようになる(見た目のデフォルト変更 — これが今回の目的)。色の分布・スタイル自体は同一(palette × 明度スケールの仕組みは不変)
- **変わらない**: soup レイアウト([x, y, cx, cy, seed, band] × 頂点)、render_soup のグループ化、quantize_seed、PolytraceState、CLI

## テスト戦略(t-wada TDD)

1. `seeds_at`: 決定的 / [0,1) / 同一セル内の摂動で不変 / 別セルで変化(代表点)/ 式の一致
2. **回帰の本丸**: 同じ正方形を「単独で三角形分割」した seed と「前に別ポリゴンを足して分割」した seed が一致する(従来はここがズレて総入れ替えになっていた)
3. 既存テスト更新: `triangulate_band` の新シグネチャ、`test_seed_base_changes_seeds` は目的が逆転したため削除して 2 に置換、`TestSeedOf` は `seeds_at` のテストに置換
4. live: `--smooth 0.6 --effect-fps 15 --no-gate` で色の安定を目視、fps ≥ 55 維持

## スコープ外

- フレーム間の三角形トラッキング(対応付け)— 位置ハッシュで十分
- poc5_polytrace の追従

## 成功条件

1. 回帰テスト 2 が green(三角形数の増減が他の seed に波及しない)
2. 全テスト / pyright strict / ruff green、live で fps ≥ 55
3. 目視で「色の総入れ替え」が消えている
