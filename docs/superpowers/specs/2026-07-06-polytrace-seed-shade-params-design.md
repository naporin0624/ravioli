# polytrace --seed / --shade パラメータ設計(2026-07-06)

## 背景と決定

- 位置ベース seed 化(同ブランチ先行実装)で明度パターンが時間安定になった。ステークホルダー要望: seed 由来の見た目を CLI から制御したい
- ステークホルダー決定(AskUserQuestion で確認済み): **両方**採用
  1. `--seed <整数>` — 明度パターン全体を別の配置に切り替える(同じ値なら常に同じパターン = 再現可能)
  2. `--shade <0–1>` — シャードごとの明暗バラつきの強さ。`0` で完全均一

## ゴール

`--seed 42 --shade 0.5` のように起動時にパターンと明暗差を指定できる。デフォルト(`--seed 0 --shade 1.0`)は現状の見た目と完全一致。

## 設計

### `--seed`: 位置ハッシュへのグローバルオフセット

`seeds_at` の sin 引数に第 3 項として混ぜる:

```
s = sin(qx·127.1 + qy·311.7 + seed·74.7) · 43758.5453
```

- `seed = 0` で現行式と厳密一致(加算項が 0)
- 定数 74.7 は既存係数と同系の無理数風マジックナンバー(周期性の偶然一致を避ける)
- 伝搬: `PolytraceParams.seed: int = 0` → `process_frame` → `build_soup(field, thresholds, tolerance, seed=0)` → `triangulate_band(polys, band, inv_w, inv_h, seed=0)` → `seeds_at(centroids, seed=0)`。既存呼び出しを壊さないよう全て keyword デフォルト付き

### `--shade`: 明度スパンのスケール

現行の明度係数(fill/wire: `0.75 + 0.25·seed`、video: `0.7 + 0.3·seed`)を「上端 1.0 固定でスパンだけ縮む」形に一般化:

```
factor = 1.0 − span · shade · (1.0 − seed)    (span は fill=0.25 / video=0.3)
```

- `shade = 1.0` → 現行式と厳密一致(fill: 0.75+0.25·seed)
- `shade = 0.0` → factor = 1.0 で完全均一(パレット素の明るさ)
- 伝搬: `PolytraceParams.shade: float = 1.0` → `render_soup(canvas, soup, mode, source_bgr, shade=1.0)` → `_render_soup_grouped` / `_render_soup_video` → `fill_color(band, seed, shade=1.0)` / `fill_color_quantized` / `video_color(sample, seed, shade=1.0)`。グループ化キー(band × 量子化 seed)は不変

### CLI(cli.py)

| オプション | デフォルト | 範囲 | help |
|---|---|---|---|
| `--seed` | 0 | 任意の整数 | Global pattern seed for shard brightness layout. |
| `--shade` | 1.0 | 0.0–1.0 | Per-shard brightness variation strength (0 = uniform). |

## テスト戦略(t-wada TDD)

1. `seeds_at`: `seed=0` が従来式と一致 / `seed` 違いで値が変わる / 同 seed で決定的
2. `fill_color` / `video_color`: `shade=1` が既存期待値と一致 / `shade=0` で seed 非依存(素のパレット色・素のサンプル色)
3. CLI 配線: `--seed 42 --shade 0.5` が `PolytraceParams` へ届く / デフォルト 0 / 1.0
4. README のオプション表に 2 行追加

## スコープ外

- GUI からの動的変更 / shatter 系の seed 利用の変更(explode 等はデフォルト 0 のまま)

## 成功条件

1. デフォルト起動の出力が現状と同一挙動(全テスト green)
2. `--seed` 違いで明度パターンが変わり、同値で再現する / `--shade 0` で均一
3. pyright strict / ruff green
