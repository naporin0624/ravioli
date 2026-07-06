# GUI フェーズ設計(Dear PyGui)(2026-07-06)

## 決定事項(2026-07-06 ステークホルダー確認)

1. **スコープ**: プレビュー内蔵 + フル操作。GUI 内にライブプレビュー(Dear PyGui raw texture)+ 全エフェクトパラメータの操作盤。Syphon 受けなしで完結する VJ コンソール
2. **リアルタイム反映**: スライダー操作は次の render tick から即反映。core に「パラメータのスレッドセーフな差し替え」を追加(latest-wins スロットの従兄弟)。shatter(explode/rotate/jitter)も操作対象
3. **起動導線**: `web-cam-mask`(bare)→ GUI 起動(CLAUDE.md 原要件の復元)。`web-cam-mask <id>` → headless(現行維持)。現行の bare 時対話選択(webcam_select)は `--headless`(id なし)の経路に移り、GUI 内はドロップダウンでカメラ選択
4. 人物登録 UX は要件から消滅済み(顔認識削除)。GUI の責務は「プレビュー + パイプライン制御 + エフェクト操作」のみ

## 最重要リスク(実装前に spike で潰す)

macOS では **UI は main thread 必須** → Dear PyGui が main thread を占有し、`run_pipeline`(Syphon publish 込み)は **worker thread** に移る。これまで Syphon publish は常に main thread で動いていた(PoC1 の run-loop pump は publish 内蔵)。**worker thread からの Syphon publish + dpg viewport の共存**が成立するかが本フェーズ最大の未知。Task 1 の spike で最初に検証し、成立しない場合は設計を差し戻す(例: Syphon を main thread 側 dpg フレームループから publish する構成への変更)。

副リスク: dpg raw texture の毎フレーム更新コスト(1080p RGBA float32)。60fps で回らなければプレビューは半解像度に落とす(Syphon 出力はフル解像度のまま)。

## アーキテクチャ

```
main thread                      worker thread            (既存スレッド)
┌──────────────────┐   start/stop   ┌──────────────┐   ┌─────────┐┌─────────┐
│ Dear PyGui loop   │──stop_event──▶│ run_pipeline │──▶│ capture ││ seg     │
│  - preview texture│◀─latest frame─│  (60Hz tick) │   └─────────┘└─────────┘
│  - sliders        │──ParamsControl▶│              │──▶ SyphonSink
│  - stats line     │◀─stats────────│              │        │
└──────────────────┘               └──────────────┘     TeeSink が GUI 用に
                                                        最新フレームを複製保持
```

- **ParamsControl(core/pipeline.py 追加)**: `set_params(PolytraceParams)` / `current() -> PolytraceParams` を Lock で守る小さなホルダー。render loop は毎 tick `current()` を読む(frozen dataclass の差し替えなので tick 内は一貫)。dilate も対象(seg worker が毎 iteration 読む)。**gate の on/off は起動時固定のまま**(seg スレッドの生成/破棄を伴うため v1 では扱わない)
- **stop_event(core/pipeline.py 追加)**: `run_pipeline(..., stop_event: threading.Event | None = None)`。tick の述語ループと各 wait に組み込み、set で exit 0。GUI の Stop ボタン / ウィンドウ close から使う(KeyboardInterrupt は worker thread に届かないため必須)
- **TeeSink(gui 側)**: `FrameSink` Protocol 実装。`publish` を実 sink(Syphon)へ委譲しつつ最新フレームを Lock 付きスロットに保持。GUI は dpg フレームごとに取り出して raw texture へ書く。core 変更不要
- **PipelineRunner(gui/bridge.py)**: カメラ/Syphon/YOLO の構築(cli の `_run_headless` と同じ leak-safe 構造)+ pipeline worker thread のライフサイクル(idle → starting → running → stopping → idle)+ ParamsControl / stop_event / TeeSink の束ね。状態遷移は Literal タグ union + match
- **gui/app.py**: dpg viewport・レイアウト・テーマ・コールバック。コールバックは「widget 値 → PolytraceParams 再構築 → ParamsControl.set_params」の純関数を呼ぶだけに保つ
- **stats**: pipeline の定期ログ(fps/fx/tris)を print のまま GUI に出せないため、`run_pipeline` に stats callback(`on_stats: Callable[[PipelineStats], None] | None`)を追加し、GUI は最新値を stats line に表示。CLI は従来どおり print(callback 未指定時のデフォルト動作を print に保つ)

## レイアウト(採用案。確定は Task 5 のレビュー時、代替案も併記)

```
┌─────────────────────────── web-cam-mask ────────────────────────────┐
│ ┌────────────────────────────┐ ┌───────────────────────────────────┐ │
│ │                            │ │ CAMERA  [FaceTime HD Camera    ▾] │ │
│ │                            │ │         [ ▶ Start ]  [ ■ Stop ]  │ │
│ │      live preview          │ │───────────────────────────────────│ │
│ │      (aspect-fit)          │ │ EFFECT  mode  (fill|wire|video)   │ │
│ │                            │ │  bands     ─────●──   8           │ │
│ │                            │ │  spread    ──●─────   1.00        │ │
│ │                            │ │  tolerance ───●────   3.0         │ │
│ │                            │ │  working   ──●─────   120 px      │ │
│ ├────────────────────────────┤ │  lfo rate/depth  ─●─ / ─●─        │ │
│ │ ● LIVE  fps 60.1  fx 7.2ms │ │ SHATTER explode/rotate/jitter     │ │
│ │   tris 213   Syphon: OK    │ │ MASK    dilate ●───── 0 px        │ │
│ └────────────────────────────┘ └───────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
```

代替案(Task 5 レビューで選択可): 操作盤を下部に横並べする「ミキサー卓」型(プレビューを最大化できるがスライダーの縦操作性が落ちる)。

- 情報設計の意図: 左 = 「いま出ているもの」(プレビュー + LIVE インジケータ + 実測値)、右 = 「これから変えるもの」(上から使用頻度順: カメラ/起動 → エフェクト → shatter → マスク)。VJ の視線移動が「見る→触る」の左→右で完結する
- ウィンドウ close = Stop + クリーン終了

## カラートークン(WCAG 2.1 AA)

ダーク基調(VJ ブースの暗所前提)。コントラスト比は WCAG relative luminance で算出し、テキスト 4.5:1 以上・UI 部品 3:1 以上を満たす:

| token | hex | 用途 | 対 BG コントラスト |
|---|---|---|---|
| `BG` | `#15171b` | viewport 背景 | — |
| `PANEL` | `#1f2229` | 操作盤・プレビュー枠 | 1.2:1(面) |
| `TEXT` | `#e9e7e2` | 本文・値表示 | 13.9:1 ✓ |
| `TEXT_DIM` | `#a8a49b` | ラベル・単位 | 7.0:1 ✓ |
| `ACCENT` | `#e0a95e` | スライダー grab・アクティブ状態 | 7.6:1 ✓(対 PANEL 6.6:1 ✓) |
| `LIVE` | `#7fd08a` | LIVE インジケータ・Start | 9.2:1 ✓ |
| `STOP` | `#e07a6a` | Stop・エラー表示 | 6.2:1 ✓ |

実装時に `gui/theme.py` の定数 + contrast 計算のユニットテスト(トークン表の比率をテストで固定)で永続化する。

## テスト戦略

- **core 拡張**(ParamsControl / stop_event / on_stats): 既存 fake 群で TDD。「実行中に set_params したら以降の publish に反映」「stop_event で exit 0」「on_stats が定期発火」
- **gui/bridge**: dpg 不要の純ロジック(状態遷移 union、TeeSink の tap、widget値→Params 構築、stats 整形、カメラ一覧→dropdown items)を TDD。dpg import はテスト対象外に隔離
- **theme**: コントラスト比計算のユニットテスト(表の値を固定)
- **cli**: bare→launch_gui / `--headless`→対話選択→headless / `<id>`→headless の導線を monkeypatch で
- **live 検証**: spike(Task 1)と最終検証(Task 6)は実機。GUI 起動→選択→Start→プレビュー 60fps→スライダー即反映(video↔fill、bands、shatter)→Stop→再 Start→close 終了、headless 無退行

## スコープ外

- gate on/off のライブ切替(起動時固定。v2 候補)
- プリセット保存/読込、MIDI 対応(Genovese の領分)
- Spout/Windows、録画
- enrollment / 顔認識(要件削除済み)

## 成功条件

1. `uv run web-cam-mask` で GUI が立ち上がり、カメラ選択 → Start → プレビューが表示される(Syphon にも同時出力)
2. スライダー操作が次 tick から出力に反映される(プレビューと Syphon の両方)
3. プレビュー表示中も Syphon 出力 55fps 以上を維持(spike で許容コストを確認)
4. Stop → 再 Start → ウィンドウ close がクリーン(リソースリークなし、exit 0)
5. `web-cam-mask <id>` の headless が無退行。品質ゲート全 green
6. カラートークンが WCAG 2.1 AA を満たす(テストで固定)
