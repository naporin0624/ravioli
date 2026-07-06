# web-cam-mask

Webcam face masking with few-shot learned identities, output via Spout/Syphon.

## セットアップ

ツールのバージョン管理は [mise](https://mise.jdx.dev/)、Python 依存は [uv](https://docs.astral.sh/uv/) が管理します。

```sh
mise install   # uv / node / pnpm を導入し、postinstall で uv sync が走る
```

mise を使わない場合は uv 0.11 系を用意して直接同期します。

```sh
uv sync
```

Python 3.12 が必要です(`>=3.12,<3.13`)。Syphon 出力のため実行は macOS を想定しています(Windows は SpoutGL 依存のみ定義済みで未検証)。

## CLI の実行方法

エントリポイントは `web-cam-mask`(実体は `web_cam_mask.cli:app`)。`uv run` 経由で実行します。

### 利用可能な webcam の一覧

```sh
uv run web-cam-mask --web-cam-list
```

### カメラを指定して起動

```sh
uv run web-cam-mask 0
```

指定したカメラを開き、人物マスク処理をかけた映像を Syphon サーバー(既定名 `web-cam-mask`)へ publish し続けます。停止は `Ctrl+C`。

### カメラ指定なしで起動(対話選択)

```sh
uv run web-cam-mask
```

ターミナルが対話可能(TTY)なら、検出された webcam を矢印キーで選ぶプロンプトが出ます。非 TTY(パイプ実行など)の場合はエラーメッセージを出して終了コード 1 で終わります。

### オプション

| オプション | 既定値 | 説明 |
| --- | --- | --- |
| `--web-cam-list` | — | webcam を列挙して終了 |
| `--mode` | `video` | シャードの塗り: `fill` / `wire` / `video` |
| `--bands` | `8` | 輝度バンド数 (1-8) |
| `--spread` | `1.0` | 閾値スプレッド (0-2) |
| `--tolerance` | `3.0` | 輪郭の単純化量 (px) |
| `--working-width` | `120` | 解析解像度の幅 (px) |
| `--lfo-rate` | `0.98` | しきい値 LFO の周波数 Hz。輪郭の脈動速度 |
| `--lfo-depth` | `0.21` | しきい値 LFO の深さ(0–1)。`0` で脈動停止 |
| `--smooth` | `0.0` | 輝度フィールドの時間平滑化(0–0.95)。輪郭の細かい震えを抑える |
| `--effect-fps` | `0` | シャード再構築レート Hz。`0` = 毎 render tick。下げるとコマ送りの見た目になる |
| `--gate` / `--no-gate` | `--gate` | 検出した人物のみマスク / フレーム全体にエフェクト |
| `--dilate` | `0` | マスクの膨張半径 (working px、安全マージン) |
| `--server-name` | `web-cam-mask` | Syphon サーバー名 |
| `--camera-fps` | `60` | カメラへ要求する fps(ベストエフォート。非対応ならカメラ既定値) |
| `--render-fps` | `60` | レンダーループの固定 tick レート(カメラ fps とは独立) |

例: ワイヤーフレーム表示・フレーム全体・30fps 出力

```sh
uv run web-cam-mask 0 --mode wire --no-gate --render-fps 30
```

### 動きに関するパラメータの振る舞い

polytrace の「動き」は独立した 3 系統があり、それぞれ別のオプションで制御します。

#### `--lfo-rate` / `--lfo-depth` — 輪郭が引き伸ばされる・脈動する動き

polytrace は輝度を `--bands` 本のしきい値で輪切りにして輪郭(バンド)を作ります。LFO はこのしきい値全体を sin 波で上下させます: 振れ幅は `lfo_depth × 60` 輝度レベル、周期は `1 / lfo_rate` 秒。しきい値が下がった瞬間は各バンドの領域が外側へ膨らみ、上がると内側へ縮むため、**輪郭が引き伸ばされたり縮んだりを繰り返す**ように見えます。これが既定値(depth `0.21` × rate `0.98Hz` = 約 1 秒周期で ±12.6 レベル)で常時起きている脈動の正体です。

- `--lfo-depth 0` — 脈動が完全に停止し、輪郭は映像の輝度変化にだけ追従する
- `--lfo-rate 0.2` — 伸縮の周期が約 5 秒になり、ゆっくり呼吸するような動きになる
- `--lfo-depth 0.5` — 伸縮の幅が既定の 2 倍以上になり、バンドが大きくうねる

#### `--smooth` — 輪郭の細かい震え(煮え立ち)を抑える

カメラのセンサーノイズで輝度が毎フレーム微妙に揺れるため、輪郭・三角形が細かくチリチリと震えます。`--smooth` は輝度フィールドに時間方向の指数移動平均(`今回の値 × (1 − smooth) + 前回まで × smooth`)を掛けてこのノイズを均します。

- `0.0`(既定)— 平滑化なし。従来どおり
- `0.6` — 震えが目に見えて減る。動きへの追従がほんのわずかに遅れる(残像感はほぼなし)
- `0.9` — ほぼ静止画のように落ち着くが、体を動かした時に輪郭が追いつくまで数フレーム遅れる

#### `--effect-fps` — シャードの更新頻度(コマ送り化)

三角形シャードの再計算頻度です。既定の `0` は毎 render tick(既定 60Hz)再計算するので、シャードが常に流動します。正の値にすると、その頻度でだけ形を作り直し、**間は前回のシャードをそのまま保持**します。LFO の時計もこの tick でしか進みません。背景映像・`video` モードの色サンプルは毎 tick 追従し続けるため、映像は滑らかなままシャードだけがコマ送りになります。

- `--effect-fps 15` — シャードが 1/15 秒ごとにカクッと切り替わるストップモーション風
- `--effect-fps 5` — 強いコマ送り感。VJ 的な「保持 → 更新」のリズムが出る

#### 組み合わせ例: 動きを全体的に落ち着かせる

```sh
uv run web-cam-mask 0 --lfo-depth 0 --smooth 0.6 --effect-fps 15
```

脈動なし・震えなし・15Hz のコマ送りシャードになります。

### 出力の受け側

Syphon クライアント(OBS の Syphon ソース、Magic、TouchDesigner など)から `web-cam-mask` サーバーを選択すると映像を受け取れます。

### 終了コード

| コード | 意味 |
| --- | --- |
| `0` | 正常終了(Ctrl+C 含む) |
| `1` | カメラのオープン失敗 / 非対応プラットフォーム / 非 TTY でカメラ未指定 / webcam なし |
| `130` | 対話選択のキャンセル |

## 開発

```sh
uv run pytest          # テスト
uv run ruff check .    # lint
uv run pyright         # 型チェック
```
