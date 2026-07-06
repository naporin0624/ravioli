# Phase 1: core 統合 + CLI 設計(2026-07-06)

## 要件変更(ロードマップからの差分)

ステークホルダー決定(2026-07-06): **few-shot 顔認識は不要。検知した人物全員に polytrace を適用する。**

これによりロードマップ(`docs/superpowers/plans/2026-07-06-implementation-roadmap.md`)の以下が置き換わる:

- 決定事項 1「登録人物を隠す」→ **全員を隠す**(recognition / enrollment は core に作らない)
- 決定事項 2-3「wired-track を顔に」→ **polytrace を人物シルエットに**(PoC 5 で検証済み)
- Phase 1(core 抽出)+ Phase 2(CLI)→ **本フェーズで統合**(認識が消えて CLI が軽くなったため)
- 検出器も SCRFD(顔)→ **yolo11n-seg(人物セグメンテーション)**に置き換わる。PoC 2/3 と insightface 依存は PoC 保存のため残置し、core には持ち込まない

## ゴール

`web-cam-mask --web-cam-list` でカメラ列挙、`web-cam-mask <id>` で headless パイプライン(カメラ → 人物 polytrace マスク → Syphon)が **30fps 必達・カメラが対応すれば 60fps** で回る「使えるアプリ」。実行は常に無期限(Ctrl+C で終了。duration パラメータは持たない — 2026-07-06 ステークホルダー決定)。GUI は次フェーズ(Dear PyGui)、Spout は最終フェーズ。

## アーキテクチャ

```
cli ──▶ core
         [capture thread] ──latest frame──▶ [render loop] ──▶ effects.polytrace ──▶ sink (Syphon)
                │                               ▲ latest mask
                └────latest frame────▶ [seg thread ~24Hz] detection (yolo11n-seg)
```

スレッド構造は **3スレッド(capture / seg / render)**(2026-07-06 更新: 60fps ストレッチ目標のため、当初の「seg のみ分離」案Aから格上げ):

- **capture スレッド**: `read_frame`(ブロッキング read)専任。最新フレームスロットを更新し `Condition.notify`。read 失敗 30 連続 / EndOfStream は停止理由(`CaptureFailed` / `CaptureEnded` の union)として共有し終了。
- **render loop(メインスレッド)**: 新フレーム到着を `Condition.wait_for`(timeout 付き)で待ち、最新マスクで `process_frame` → `sink.publish`。read のブロッキングがループから消えるため、上限は fx コスト(12ms @ww120 → 理論 ~80fps)。60fps は fx 16.6ms 予算に収まる。
- **seg スレッド**: 最新フレームスロットから取り(latest-wins、キュー無し)、`PersonSegmenter.person_mask`(~41ms)→ dilate → 最新マスクスロットを更新。処理中に来たフレームは捨てる(Genovese の in-flight 1 と同じ)。
- 60fps の残り条件: カメラが 60fps モードを持つこと。`open_camera` に fps リクエスト(`CAP_PROP_FPS`、ベストエフォート)を追加し、CLI 既定で 60 を要求する。実際に出る値はカメラ依存(このためストレッチ扱い)。
- 根拠: cv2 read / onnx・torch 推論 / numpy は GIL を解放する(PoC 2 で確認済み)ため Python スレッドで実際に並行になる。

### マスク鮮度の扱い(privacy-first)

- マスクは最大 40〜80ms 古くなる。**dilate(膨張)で安全マージン**を取り、「隠し漏れ」方向のズレを吸収する。dilate 半径は働き解像度ピクセル単位、既定 **0px**(2026-07-06 ステークホルダー決定、PoC5 のタイトな輪郭を優先。安全マージンが要る場合は `--dilate` で正の値を指定)。楕円カーネル。
- **初回マスクが届くまで publish しない**(起動直後に素顔が 1 フレームも流れない)。gate 無効時は即 publish。
- seg スレッド停止(例外死)を render loop が検知したら、古いマスクで流し続けず**終了する**(exit 1)。マスクアプリとして「検出が死んだまま流し続ける」は事故。

## モジュール構成

### `core/detection.py`(新規)

PoC 5 から移植 + 新規 1 関数。

- `PERSON_CLASS_ID` / `MASK_BINARY_THRESHOLD` / `SEG_MODEL_PATH` / `MASK_ASPECT_TOLERANCE`(pocs/poc5_polytrace.py:272-275 から)
- `combine_person_masks(masks, out_size) -> uint8`(同 :278-287)
- `PersonSegmenter`(同 :298-331、`retina_masks=True` + アスペクトガード込み)
- **新規** `dilate_mask(mask: uint8, radius_px: int) -> uint8` — 楕円カーネル `cv2.dilate`。`radius_px <= 0` は素通し。

### `core/effects/`(新規パッケージ)+ `core/effects/polytrace.py`

PoC 5 の純関数パイプラインを移植(pocs/poc5_polytrace.py:1-395 の effect 部分)。対象: `ColorBGR`/`Loop` 型、定数群(LFO_AMPLITUDE〜VIDEO_BRIGHTNESS_SPAN、MIN_LOOP_POINTS、HIERARCHY_NO_PARENT、FLOATS_PER_VERTEX、WIRE_THICKNESS_PX、COLOR_FILL_BGR、DEFAULT_*)、`compute_thresholds` `seed_of` `fill_color` `video_color` `to_luminance` `PolygonWithHoles` `band_polygons` `triangulate_band` `build_soup` `apply_shatter` `Mode` `render_soup` `gate_field` `PolytraceParams` `working_size` `process_frame`。

**移植時の設計変更(final review 指摘 #10 の解消)**: `PolytraceParams` から `gate_to_persons` フィールドを**削除**する。gate の有無は pipeline(および CLI)が所有し、`process_frame` は従来どおり `person_mask_work: ... | None` の None 判定のみで動く。フラグとマスクの同期ズレという footgun を構造的に消す。

PoC ファイル(pocs/poc5_polytrace.py)は**無変更で残す**(ロードマップ「PoC はそのまま残す」)。重複は PoC 保存コストとして許容。

### `core/pipeline.py`(新規)

```python
@dataclass(frozen=True)
class PipelineConfig:
    camera_index: int
    server_name: str          # 既定 "web-cam-mask"
    params: PolytraceParams
    gate_to_persons: bool     # gate の所有はここ
    mask_dilate_px: int       # 働き解像度 px、既定 0(2026-07-06 ステークホルダー決定、--dilate で任意)
    # duration は持たない — 常に無期限、Ctrl+C(KeyboardInterrupt)で正常終了

class SegmenterLike(Protocol):
    def person_mask(self, frame_bgr, out_size) -> npt.NDArray[np.uint8]: ...

def run_pipeline(
    config, source: FrameSource, sink: FrameSink, segmenter: SegmenterLike | None
) -> int
```

- `run_pipeline` は I/O 構築済みの依存を受け取る(**カメラ・Syphon・YOLO を作らない**)→ fake で決定的にテスト可能。実物の構築と union dispatch(`CameraOpenResult` / `SinkCreateResult` の `match` + `assert_never`)は CLI 側。
- 共有状態は `threading.Condition` 1 本 + スロット(latest frame / latest mask / capture 停止理由 / seg 死亡フラグ)。capture・seg 両スレッドは `threading.Event` で停止指示、join(timeout 付き、daemon)。
- 終了条件: `KeyboardInterrupt` = 正常(exit 0)/ capture の `CaptureEnded`(EndOfStream)= exit 0 / `CaptureFailed`(read 失敗 30 連続)= exit 1 / seg スレッド死亡 = exit 1。
- 統計: 既存 `core.frames.FpsMeter` を利用し、`frames= fps= fx= seg_hz=` を定期ログ + 終了時 summary。

### `core/capture.py`(追記)

- `camera.py` の `WebcamInfo` / `list_webcams` / `format_webcam_line`(+ AVFoundation backend 選択)を core へ移動し、`src/web_cam_mask/camera.py` は**削除**。cli → core の依存一本化(CLAUDE.md 要件)。
- `open_camera(index, fps_request: float | None = None)` に拡張: open 成功後に `capture.set(cv2.CAP_PROP_FPS, fps_request)`(ベストエフォート。カメラ非対応なら黙って既定 fps)。実際の値は `capture.get(cv2.CAP_PROP_FPS)` で CLI がログする。

### `cli.py`(書き換え)

typer のまま:

- `web-cam-mask --web-cam-list` — 既存挙動(core.capture 参照に変更)
- `web-cam-mask [CAMERA_ID]` — headless パイプライン起動(bare は camera 0)。GUI 起動は本フェーズで外す(gui.py スタブは残置、Phase GUI で復帰)
- オプション: `--mode fill|wire|video`(既定 video)/ `--bands` / `--spread` / `--tolerance` / `--working-width` / `--gate/--no-gate`(既定 gate)/ `--dilate`(働き px、既定 0、2026-07-06 ステークホルダー決定、--dilate で任意)/ `--server-name`(既定 "web-cam-mask")/ `--camera-fps`(カメラへの fps リクエスト、既定 60、ベストエフォート)。**duration オプションは無し**(常に Ctrl+C 終了)
- 実物構築 → `run_pipeline` 呼び出し → exit code 透過

### 依存

新規依存なし。`torch` を `uv add torch` で明示宣言(final review 指摘 #12: detection.py が直接 import するため)。

## テスト戦略

- **effects**: tests/test_poc5.py の純関数テストを `tests/core/test_polytrace.py` へ移植(import 先変更 + `gate_to_persons` 削除の反映)。PoC 側テストは PoC とともに残す。
- **detection**: `combine_person_masks` テスト移植 + `dilate_mask` の TDD(半径 0 素通し / 膨張で面積増 / 形状維持)。YOLO 実推論はテストに入れない(既定方針)。
- **pipeline**: fake `FrameSource`(合成フレーム列)/ fake sink(publish 記録)/ fake segmenter(遅延・呼び出し記録可能)で TDD:
  - 初回マスク前は publish されない(gate 時)
  - マスク到達後は publish される。no-gate は即 publish
  - seg スレッド死亡 → exit 1 / capture の read 失敗 30 連続 → exit 1 / EndOfStream(ソース枯渇)→ exit 0
  - seg 呼び出し回数 ≤ フレーム数(latest-wins が効いている)
  - fake source は既存の `CameraSource(capture=FakeCaptureDevice([...]))` パターン(tests/core/test_capture.py)を使い、フレーム枯渇 → EndOfStream でテストを終端させる(duration が無いため)
- **cli**: 既存 CliRunner テストを core.capture 参照へ更新 + `<id>` 起動が `run_pipeline` に正しい config を渡すこと(内部の `_run_headless` を monkeypatch)。
- **live 実測**(最終検証): `web-cam-mask 0` で gated **30fps 以上**を確認し、`--camera-fps 60` でカメラの実 fps とパイプライン fps を記録(60fps はストレッチ — カメラ対応依存)。届かない場合は seg 間引き(N フレームに 1 回)を追加ノブとして検討する — が、これは実測後の判断。

## 明示的スコープ外

- GUI(Dear PyGui)、Spout/Windows、録画・スナップショット機能
- wired-plexus の全身向け再設計(PoC 4 のまま)
- 顔認識・登録(要件から削除)
- polytrace-motion(PoC 5 同様スコープ外のまま)
- `returns` 導入(Result パイプライン化はまだしない — 既存 core の union 流儀を踏襲)

## 成功条件

1. `uv run web-cam-mask --web-cam-list` がカメラを列挙する
2. `uv run web-cam-mask 0` が無期限で回り、Syphon "web-cam-mask" に人物全員が polytrace 化された映像が出る(初回マスク前に素顔が流れない)。Ctrl+C でクリーン終了
3. render loop 実測 **30fps 以上必達**(gated、この Mac)。ストレッチ: カメラが 60fps 対応なら **~60fps**(`--camera-fps 60` 既定)— 実測値を記録
4. 品質ゲート(ruff / pyright / pytest)全 green、既存テスト無退行
