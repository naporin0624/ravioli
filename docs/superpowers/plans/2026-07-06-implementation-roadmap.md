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
