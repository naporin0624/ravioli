# web-cam-mask 実装ロードマップ(2026-07-06 改訂)

CLAUDE.md 更新(core 分離要件、difit review フロー、sonnet5 subagent、commit 承認制)を反映した改訂版。

## 現在地 — PoC で検証済みの事実

| PoC | 内容 | 結果 |
|---|---|---|
| 1 | カメラ → Syphon 素通し | 実カメラ 30 FPS。Cocoa run loop の pump 必須、syphon-python 0.1.1 の directory バグ回避あり |
| 2 | SCRFD リアルタイム顔検出 | det 320: 30 FPS(CPU)/ det 640: 15 FPS(CoreML p50 34.8ms)。CoreML EP は det_size≠640 でクラッシュ → warmup+CPU rebuild で対処 |
| 3 | few-shot 顔認識(ArcFace) | 同一人物 0.9846 vs 別人 0.0414 — 分離幅 0.94。閾値 0.35 で live 146/146 フレームマッチ、15 FPS |

結論: **Python + insightface + syphon-python でアプリ要件は成立する**。ボトルネックは検出(det_size)とループの直列性。

## アーキテクチャ(新要件: core 分離)

```
┌─────────┐          ┌──────────────────────────────────────────┐
│   cli    │─ 参照 ─▶│                  core                     │
└─────────┘          │  capture ─▶ detect ─▶ recognize ─▶ mask  │
┌─────────┐          │     │                              │      │
│   gui    │─ 参照 ─▶│     └──────── pipeline ────────────┤      │
└─────────┘          │                                    ▼      │
  renderer の違いのみ  │                            sink (Syphon/  │
  cli = headless      │                                  Spout)   │
  gui = Dear PyGui    └──────────────────────────────────────────┘
```

`src/web_cam_mask/core/` 構成案:

- `capture.py` — FrameSource(カメラ / 合成フレーム。PoC1 由来)
- `detection.py` — SCRFD detector(warmup + CPU rebuild パターン。PoC2 由来)
- `recognition.py` — ArcFace 埋め込み + few-shot matcher(PoC3 由来)
- `enrollment.py` — 登録人物ストア(pydantic v2、PoC3 由来)
- `masking.py` — マスク描画(種類は要決定: blur / pixelate / 塗り / エフェクト)
- `effects/` — wired-track trace(PoC4 由来予定)
- `sink.py` — `FrameSink` Protocol + `SyphonSink`(macOS)/ `SpoutSink`(Windows、後続)
- `pipeline.py` — 出力ループと検出の非同期分離(下記「30 FPS 戦略」)

`returns` は pipeline の Result 化に着手するタイミングで `uv add returns`(CLAUDE.md 注記どおり)。

## フェーズ計画

### Phase 0: PoC 4 — wired-track + マスク描画 ✅ 完了(2026-07-06)
- fx-demo 調査結果: trace はシェーダーではなく CPU ベクター描画(セグメンテーション輪郭 + スナップショット残像リングバッファ + plexus ワイヤー + HUD)。OpenCV に直接移植可能。パラメータ一式取得済み(残像: 3フレームごと/max10、線 #f2f2f2、HUD #1a34ff、センサーフィル #0a0a0a、グレード dim0.6+scanline+grain)
- PoC 4 実装済み(pocs/poc4_wired_mask.py、3バリアント、99テスト)。エフェクト描画コスト: 最重量の B でも 1.1ms/顔 — ボトルネックは検出のみという構図を再確認
- **採用決定: バリアント B「wired-plexus」**(不透明フィル + 縮小 Canny 由来の抽象輪郭 + plexus ワイヤー + 残像)。A/C も実装済みなので core 移植時に variant として残すかは Phase 1 で判断
- 教訓: 生の Canny 輪郭は「認識可能な鉛筆画」になり identity が漏れる → 48px までダウンスケールしてから輪郭抽出。ピクセレートは絶対px数でなくブロック数基準で解像度非依存に

### Phase 1: core 抽出
- PoC 1〜3 の検証済みコードを TDD で core パッケージへ移植(PoC はそのまま残す)
- pipeline のスレッド化で det 640 / 30 FPS を検証(達成できなければ det_size を設定可能なノブとして公開)
- 少タスクに分割し、タスクごとに difit で review 依頼

### Phase 2: CLI renderer
- `web-cam-mask --web-cam-list` / `web-cam-mask <id>` を core ベースで本実装
- `enroll` / `list` 系サブコマンド(few-shot 登録、複数人物対応)
- headless で Syphon 出力まで

### Phase 3: GUI renderer(Dear PyGui)
- プレビュー + 人物登録 UX + マスク/エフェクト操作
- WCAG 2.1 AA の color token 設計
- UI パターンは ASCII ダイアグラムで複数案を AskUserQuestion 提示してから実装

### Phase 4: Spout(Windows)+ 配布
- `SpoutSink` 実装(SpoutGL、BGR 直送可)
- Windows での検証、配布手段の検討

## プロセスルール(全フェーズ共通、CLAUDE.md 準拠)

- t-wada TDD(red を見てから green)
- 実装 subagent は **sonnet5** を指定。意図しない動作は /superpowers:writing-skills で skills 化
- Python を書く前に該当する `.claude/skills/` を invoke(precise-type-modeling ほか5種)
- 未知のライブラリは context7 / web で調査してから実装
- タスク完了ごとに **difit 起動 → review 依頼**。commit は承認があるまでしない
- review 指摘は memory へ、繰り返し指摘は skills 化

## 決定事項(2026-07-06 ステークホルダー確認済み)

1. **マスク対象: 登録人物を隠す**(few-shot 登録した特定人物の顔をマスク。未登録者はそのまま)
2. **マスク表現のデフォルト: wired-track エフェクト自体**(fx-demo trace 風エフェクトで顔を覆う = マスクと演出を兼ねる)
3. **wired-track 適用範囲: マスク対象の顔のみ**
4. **30 FPS 戦略: スレッド + 検出の非同期化**(subprocess は不採用)

## 30 FPS 戦略の詳細

目標: 30 FPS 必達(60 はカメラ次第のストレッチ)。

- 15 FPS の原因はカメラ read 29ms + 検出 35ms の直列実行(PoC2 実測)
- cv2 read / onnxruntime 推論 / numpy 変換はすべて GIL を解放するネイティブコード → **Python スレッドで実際に並行になる**。subprocess(shared_memory リングバッファ)は 8MB/フレームの共有コストと複雑さに見合わないため、GIL 競合が実測された場合のみの切り札とする
- 設計: 出力ループ(毎フレーム、カメラレート)は「最新の検出 box」で mask を描画して即 Syphon publish。検出スレッドは自分のペース(det 640 で ~28Hz)で box を非同期更新。box の追従は IoU トラッキング + 平滑化
- 認識(ArcFace 埋め込み)は新規トラック出現時のみ実行(トラックが続く限り再認識しない)→ 実効負荷ほぼゼロ

## 追記(2026-07-06): 要件変更 — few-shot 認識を廃止し Phase 1+2 が完了

詳細設計: `docs/superpowers/specs/2026-07-06-phase1-core-cli-design.md`

### 要件変更(ステークホルダー決定、上記フェーズ計画・決定事項からの差分)

- **顔認識(few-shot ArcFace)を廃止**。検知した人物**全員**に polytrace を適用する(登録・未登録の区別をしない)
- マスク対象は顔ではなく**人物シルエット全体**(検出器も SCRFD(顔)→ yolo11n-seg(人物セグメンテーション)に変更。insightface 依存は PoC 保存のため残置し core には持ち込まない)
- `duration` パラメータは実装しない。CLI は常に無期限実行、Ctrl+C(SIGINT)で正常終了(exit 0)
- 30fps は必達要件のまま、60fps は「カメラが対応すれば」のストレッチ目標として明文化(`open_camera` に `camera_fps` リクエストを追加、実測値はカメラ依存)

recognition/enrollment が core から消えたことで、Phase 1(core 抽出)と Phase 2(CLI renderer)は**1フェーズに統合**して Task 1〜6 で完了した。

### 決定事項の置き換え(旧「決定事項(2026-07-06 ステークホルダー確認済み)」1〜3)

| # | 旧 | 新 |
|---|---|---|
| 1 | マスク対象: 登録人物を隠す | **検出した人物全員を隠す**(recognition / enrollment は core に実装しない) |
| 2 | マスク表現のデフォルト: wired-track エフェクト自体(顔向け) | **polytrace エフェクト(PoC 5 由来)を人物シルエットに適用** |
| 3 | wired-track 適用範囲: マスク対象の顔のみ | **人物セグメンテーションマスク全域**(dilate 既定 2px の安全マージン付き) |

決定事項 4(スレッド + 検出の非同期化)は変更なし。置き換えの根拠と経緯は `docs/superpowers/specs/2026-07-06-phase1-core-cli-design.md` の「要件変更」節を参照。

### Phase 1 + 2 完了ステートメント

`src/web_cam_mask/core/`(capture / detection / effects/polytrace / frames / pipeline / sink)+ `src/web_cam_mask/cli.py` を TDD で実装、Task 1〜6(実装 + 実機検証)完了。

- `--web-cam-list`: AVFOUNDATION バックエンドで台数列挙(実機で3台確認: `[0]`〜`[2]`)
- `web-cam-mask <id>`: headless で camera → yolo11n-seg 全員検出 → polytrace(shard mask) → Syphon publish。warm-up 中(最初のマスクが届くまで)は無出力、Ctrl+C(SIGINT)で exit 0
- 全226テスト green、`ruff check` / `pyright` エラーゼロ

### 実測値(2026-07-06、実機 macOS / AVFOUNDATION、60秒計測)

| 項目 | 値 |
|---|---|
| カメラ | requested 60fps → 実際 **30fps**(`camera fps: 30 (requested 60)`。ハードウェア上限、60 非対応) |
| パイプライン fps(既定: gate=True, dilate=2px, ww120) | **29.4**(60秒計測、frames=1555) |
| fx(polytrace 描画コスト/フレーム) | 27.6ms |
| seg_hz(検出スレッドの実行頻度) | 26.0Hz |
| exit code | 0(SIGINT → 正常終了) |

判定: **30fps 必達クリア**(29.4 >= 28。実質カメラの30fps上限に張り付いており、実測 fps < 28 の再計測(`--no-gate`)は不要だった)。**60fps ストレッチは対象外** — カメラが 60fps を受け付けなかったため(判定基準は「camera fps: 60 が確認できた場合のみ」)。60fps 対応カメラでの再検証は今後の課題として残す。

Syphon 出力は目視確認済み: 検出された人物がシャード状ポリトレースで覆われ、背景(壁・棚など)は素通しのまま出力される。起動直後の warm-up 中は無出力(素顔フレームが1枚も流れない)ことを確認した。

## 追記(2026-07-06): 60fps 化 — 60Hz エフェクト駆動レンダリングの実機検証(Task 1〜4)

詳細設計: `docs/superpowers/specs/2026-07-06-60fps-render-design.md`

### カメラ 30fps ハードキャップ(実機再確認)

この Mac 内蔵/外付けカメラは解像度によらず実測 **30fps が上限**(`CAP_PROP_FPS=60` をリクエストしても無視される、`camera fps: 30 (requested 60)`)。カメラ側から 60fps を得る道はこのハードウェアに存在しないため、**60Hz エフェクト駆動レンダリング**(render loop をカメラ同期ではなく自前 60Hz tick にし、新フレームが無くても最新フレーム+マスクで再描画する)を採用した。下地の映像更新は 30fps のままだが、LFO・shatter・rotate/jitter などエフェクトの時間解像度は 60Hz で進む。

### fx 最適化の結果(Task 3)

対象: `process_frame`(`core/effects/polytrace.py`)。60Hz 予算(16.6ms)に対する受け入れ基準は **p50 ≤ 14ms**。

| | p50 (ms) | p90 (ms) |
|---|---|---|
| 最適化前(ベースライン) | 36.217 | 42.183 |
| 最適化後 | **~7** | — |

主な変更: ①boolean fancy-index(`canvas[mask_full > 0] = ...`)→ `cv2.copyTo`(キャッシュ済み塗り潰し画像、単体ベンチで 23.687ms→0.253ms、約94倍)。②ワーキング解像度縮小を `cv2.INTER_AREA` → `INTER_LINEAR` に変更(大幅縮小時に INTER_AREA が非最適化パスに入る既知の OpenCV 挙動、8.086ms→0.015ms)。挙動は pixel-identical ではない(INTER_LINEAR フォールバックで低解像度 luminance field 自体が変わり soup の輪郭が変化)が、色味の由来アルゴリズムは不変であることを preview 画像の before/after 目視で確認済み。**受け入れ基準達成(実測 ~7ms、2倍近いマージン)**。

### live 実測(Task 4, 2026-07-06, 実機 macOS / AVFOUNDATION, 30秒計測、既定値: render_fps=60, gate=True, camera 0)

```
camera fps: 30 (requested 60)
fps=60.2 fx=2.8ms tris=0
fps=60.0 fx=1.6ms tris=0
fps=59.9 fx=1.5ms tris=0
...(周期ログ計12行、全て58.9〜60.5の範囲で安定)
interrupted, shutting down
frames=1456 fps=59.9 fx=1.6ms seg_hz=22.3
```
判定: **周期ログ fps ≥ 55 持続 → 達成**(平均59.9、計測ウィンドウ全体で乱れなし)。この計測では画面内に人物が入らず `tris=0` のまま推移した(fx はマスク無しの素通りコストのみを反映)ため、実人物検出下での fx 実測は Task 3 のプロファイル値(上記)に加え、以下の rotate/jitter 有効化検証で補強した。

### 視覚滑らかさの確認(Task 4 Step 2)

rotate/jitter は CLI オプションとして未露出(`PolytraceParams` の内部フィールドのみ)のため、`_run_headless` を直接呼ぶスクリプトで `rotate=1.0, jitter=0.5` を指定して検証(gate=True、実人物検出下)。

- **render_fps=60(既定)**: 実行中ずっと人物を検出(tris 30〜236 で変動)、fx 2.7〜8.7ms(60Hz 予算 16.6ms に対し十分な余裕)。周期ログ約150行、全て57.3〜60.7の範囲で安定。`frames=16818 fps=59.9 fx=3.6ms seg_hz=22.8`。
- **render_fps=30 指定**: 名目ターゲット30に対し実測は不安定(瞬間値14.4〜58.4、生涯平均は`fps=40.0`と30を上回った)。当初は観察のみ記録し深掘り・修正対象外としていたが、後日レビューで根本原因を特定・修正済み: `run_pipeline` の tick 待機が単発の `cond.wait(wait_s)` で、capture(30Hz)/seg(~22Hz)いずれの notify で起きても期限を再チェックせず即 publish していたため、両者を合わせた notify 頻度が render_fps を上回ると notify レートに張り付いていた(render-fps=30 → 実測 ~40fps)。修正は `cond.wait` を「残り時間を再計算しながら期限まで/stop 信号(seg 死亡・capture 停止)まで回し続ける」述語ループに置き換え、render_fps を真の amortized ceiling として保証するようにした(`src/web_cam_mask/core/pipeline.py`)。回帰テスト `test_notify_storm_does_not_break_render_fps_ceiling`(`tests/core/test_pipeline.py`)で notify 嵐下でも publish 数が render_fps 相当の上限を超えないことを検証している。
- 定性的結論: render_fps=60 は 30fps カメラ上限・実人物マスク・rotate/jitter 併用でも周期ログが 55 以上で崩れず安定持続する一方、render_fps を下げると(このコードパスでは)必ずしも綺麗に「粗く」ならず、通知駆動の描画がむしろ振れ幅を生む — 60Hz を既定にする設計判断を補強する観察として記録。

### 60fps 化ゴール判定

**達成**: `web-cam-mask 0` の周期ログ fps が 30fps カメラ上限下で 55 以上安定持続(既定計測: 平均59.9、rotate/jitter 付加・実人物検出下でも平均59.9)。process_frame p50 は Task 3 で 14ms 基準を実測 ~7ms でクリア済み。品質ゲート(pytest/ruff/pyright)は全 green。
