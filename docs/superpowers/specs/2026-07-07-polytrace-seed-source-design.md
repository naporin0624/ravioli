# polytrace seed-source 切替(デフォルト main 同一挙動)設計(2026-07-07)

## 背景と決定

- 同ブランチで seed を通し番号 → 重心位置ハッシュに置き換えたが、これは**デフォルトの見た目が main と変わる**変更だった
- ステークホルダー決定(2026-07-07): **デフォルトは現行 main と挙動が変わらない設定にする**。位置ベース安定化はオプトインに変更
- 方式: seed の導出元を Literal タグ付きで切り替える(project skill precise-type-modeling / branching-modeled-state-with-match に従い bool でなく StrEnum)

## ゴール

`uv run ravioli 0`(オプション無し)の出力が main とビット同一の seed 系列になる。`--seed-source position` で位置ベース安定化(色の総入れ替え解消)が有効になる。

## 設計

### SeedSource(core/effects/polytrace.py)

```python
class SeedSource(StrEnum):
    INDEX = "index"        # 通し番号(main の従来挙動)。三角形数の増減で色が総入れ替え
    POSITION = "position"  # 重心位置ハッシュ。同じ場所の三角形は同じ色を保つ

DEFAULT_SEED_SOURCE = SeedSource.INDEX
```

- `seed_of(i)`(main の実装そのまま: `fract(sin(i·127.1 + 311.7)·43758.5453)`、math ベース)を**復元**する。INDEX モードのビット同一性を保証するため、main と同じ per-triangle の `math.sin` 経路を使う(np.sin への置換は libm の ULP 差リスクがあるため不可)
- `seeds_at(centroids, seed)`(位置ハッシュ、float64 昇格)は現状のまま

### seed 生成の分岐

`triangulate_band` は INDEX モードのために通し番号の起点を再び受け取る(戻り値も `(soup, tri_count)` に戻す):

```python
def triangle_seeds(
    source: SeedSource,
    centroids: npt.NDArray[np.float32],
    start_index: int,
    seed: int,
) -> npt.NDArray[np.float32]:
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

- `seed = 0` の INDEX モードは main の `seed_of(tri_counter + t)` と**厳密同一**(加算 0)
- `--seed` は両モードで有効: INDEX では番号列のオフセット、POSITION ではハッシュ位相オフセット。どちらも同値で再現可能
- `triangulate_band(polys, band, inv_w, inv_h, source, seed, seed_base) -> tuple[soup, tri_count]`、`build_soup(field, thresholds, tolerance, source, seed)` が band 横断で `seed_base` を累積(main と同じ)
- keyword デフォルト: `source=DEFAULT_SEED_SOURCE, seed=DEFAULT_SEED, seed_base=0`

### CLI(cli.py)

| オプション | デフォルト | 選択肢 | help |
|---|---|---|---|
| `--seed-source` | `index` | `index` / `position` | Seed derivation: index = legacy (colors reshuffle as triangles change) / position = stable colors by location. |

`--seed` / `--shade` は既存のまま(デフォルト 0 / 1.0 = 挙動不変)。

### README

- オプション表に `--seed-source` 行を追加、`--seed` の説明を両モード対応に微修正
- 「動きに関するパラメータ」セクションに 1 段落: 色の総入れ替えが気になる場合は `--seed-source position`

## テスト戦略(t-wada TDD)

1. `triangle_seeds`: INDEX が `seed_of(start + seed + t)` と一致 / POSITION が `seeds_at` と一致 / match の網羅
2. **デフォルト = main 挙動の回帰網**: `seed_of` の main 期待値テスト(旧 TestSeedOf 相当)を復元。デフォルト params の `build_soup` で INDEX 系列(filler ポリゴン追加で後続 seed がズレる = main の挙動)を確認
3. POSITION モード: 既存の位置安定テスト(`test_seed_ignores_other_polygons` 等)を `source=SeedSource.POSITION` 指定に更新
4. CLI: `--seed-source position` が params へ届く / デフォルト `index`

## スコープ外

- pocs / GUI

## 成功条件

1. デフォルト起動の seed 系列が main とビット同一(INDEX + seed=0)
2. `--seed-source position` で位置安定、`--seed` が両モードでパターン切替
3. 全テスト / pyright strict / ruff green
