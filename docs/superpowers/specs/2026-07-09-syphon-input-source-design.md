# Syphon 入力ソース化 設計

作成日: 2026-07-09

## 目的

ravioli の映像入力を **webcam から Syphon 受信に全面的に置き換える**。
これまで `webcam → mask → Syphon 送信` だったパイプラインを
`Syphon 受信 → mask → Syphon 送信` にする。これにより gemelli（webcam→Syphon 送信）等の
任意の Syphon サーバー出力を ravioli が受けてマスク処理できるようになる。

macOS(Syphon) を先に完成させ、Windows(Spout 受信) は後続で同じ形の case として追加する
(本設計のスコープ外)。

## 決定事項（ステークホルダー確認済み）

1. **webcam を完全撤去** — `CameraSource` と webcam 列挙/命名コード一式を削除する。
   直近 PR #1 の macOS(AVFoundation)/Windows(pygrabber) カメラ名前付き列挙も撤去対象
   （git 履歴には残る、破壊的変更である点を承知の上）。
2. **入力元は発見リストから選択** — `SyphonServerDirectory` で発見したサーバーを列挙し、
   webcam 選択と同じ UX で選ぶ。
3. **headless 指定は位置引数でサーバー名** — `ravioli "ServerName"`。同名サーバーは先頭一致。
   TTY なし & 引数なしはエラー(既存の webcam フローと同じ挙動)。
4. **SyntheticSource は残す** — テスト/フォールバック用途で有用。
5. **macOS Syphon 優先**、Windows Spout 受信は後続。

## 受信 API（syphon-python、実物で確定）

追加依存なし（`syphon-python` に受信側 API が同梱済み）。

- 発見: `SyphonServerDirectory().servers -> list[SyphonServerDescription]`
  - `SyphonServerDescription` は dataclass: `uuid, name, app_name, icon(NSImage), raw`
  - `servers` プロパティは内部で run-loop を pump する（`run_loop_interval` 既定 1.0s）
  - `servers_matching_name(name=..., app_name=...)` で絞り込み可
- 受信: `SyphonMetalClient(description, device=None)`
  - `has_new_frame: bool` / `new_frame_image() -> MTLTexture` / `is_valid: bool` / `stop()`
- テクスチャ→numpy: `syphon.utils.numpy.copy_mtl_texture_to_image(texture) -> np.ndarray`（RGBA）

### カメラとの非対称性（実装上の要注意点）

- **poll モデル**: カメラの blocking `read()` と違い、`has_new_frame` をポーリングする。
  「新フレーム未着」は失敗ではないので、capture worker の失敗カウント
  (`MAX_CONSECUTIVE_READ_FAILURES=30` で異常終了) に混ぜてはならない。
  → `FrameIdle` variant を新設して区別する。
- **run-loop pump 依存**: 発見も client の新フレーム検出も Cocoa run-loop の処理が要る
  （`sink.py:_make_run_loop_pump` と同じ仕組み）。source/sink で共有ヘルパに抽出する。
- **RGBA**: 受信は RGBA。パイプライン内部は BGR なので入口で `cv2.cvtColor` する。
- **retire**: サーバーが消えたら `is_valid` が False → `EndOfStream`（正常終了）に落とす。

## アーキテクチャ

```
   [ Syphon サーバー群 ]  (OBS / gemelli / 任意の Syphon 出力)
         │  SyphonServerDirectory().servers
         ▼
   選択（--source-list 一覧 / 対話 / 位置引数のサーバー名）
         │  SyphonMetalClient(desc)
         ▼
   capture worker ── poll: has_new_frame?
      ├ yes → new_frame_image → RGBA → BGR → FrameReadyBgr
      ├ no  → FrameIdle（失敗カウントせず短 sleep して継続）
      └ !is_valid → EndOfStream（正常終了）
         ▼
   seg / render（既存のまま）──▶ SyphonSink 送信（既存のまま）
```

## モジュール別変更

### `core/capture.py`

**削除**
- `CameraSource`, `CaptureDevice`(Protocol), `CameraOpenResult`, `CameraOpenFailed`
- `open_camera`, `_capture_backend`
- webcam 列挙: `list_webcams`, `_probe_index`, `_list_webcams_by_probe`,
  `_avf_*`, `_dshow_*`, `AvfDeviceRecord`, `WebcamInfo*`, `format_webcam_line`,
  関連定数(`MAX_PROBE_INDEX` 等)

**新設**
- `@dataclass(frozen=True) SyphonServerInfo`: `uuid: str, name: str, app_name: str`
  （NSImage/raw は持たない純粋型。境界で `str()` 変換して落とす）
- `SyphonClientLike`(Protocol): `has_new_frame`, `new_frame_image`, `is_valid`, `stop`
- `@dataclass(frozen=True) SyphonSource`: `client: SyphonClientLike`, `pump`（run-loop pump）
- `list_syphon_servers() -> list[SyphonServerInfo]`
- `open_syphon_source(info: SyphonServerInfo) -> SyphonSource`（darwin 専用アダプタ）
- `format_source_line(info: SyphonServerInfo) -> str` → `[i] app_name / name`

**変更**
- `FrameSource = SyphonSource | SyntheticSource`
- `FrameReadBgr` / `FrameRead` に `@dataclass(frozen=True) FrameIdle` を追加
- `read_frame_bgr` の `match`:
  - `SyphonSource`: pump → `is_valid` False なら `EndOfStream`；`has_new_frame` なら
    `new_frame_image` → `copy_mtl_texture_to_image`(RGBA) → `cvtColor` BGR → `FrameReadyBgr`；
    それ以外 `FrameIdle`
  - `SyntheticSource`: 既存のまま
- `read_frame` は `FrameIdle` を素通し（`FrameReady`/`EndOfStream`/`ReadFailed`/`FrameIdle`）
- `release_source` の `match` に `SyphonSource: client.stop()` を追加

### `core/pipeline.py`

- `_capture_worker` の `match` に `case FrameIdle(): stop.wait(SYPHON_POLL_INTERVAL_S); continue`
  を追加（失敗カウント非加算）。定数 `SYPHON_POLL_INTERVAL_S`(例 0.001) を追加。
- `PipelineConfig.camera_index: int` → `source_name: str` に変更。他は不変。

### `webcam_select.py` → `source_select.py`（リネーム）

- `CameraSelected`→`SourceSelected`, `NoWebcamsAvailable`→`NoSourcesAvailable` 等にリネーム。
- `select_webcam`→`select_source`。questionary 選択フロー・`StdinNotInteractive`/
  `SelectionCancelled` はそのまま。列挙関数を `list_syphon_servers` 差し替え。

### `cli.py`

- 位置引数 `camera_id: int|None` → `source: str|None`(受信サーバー名)
- `--web-cam-list` → `--source-list`（発見サーバー一覧を出力）
- `--camera-fps` 削除
- `_run_headless`: `open_camera` → `list_syphon_servers`+選択+`open_syphon_source`。
  同名は先頭一致、見つからなければエラー(exit 1)。
- 出力側 `--server-name`(SyphonSink) は不変
- `_log_actual_camera_fps` 削除

### `core/__init__.py`（再エクスポート更新）

- 削除: `CameraSource`, `open_camera`, `list_webcams`, `format_webcam_line`,
  `CameraOpenFailed` 等の webcam 系エクスポート。
- 追加: `SyphonSource`, `SyphonServerInfo`, `list_syphon_servers`, `open_syphon_source`,
  `format_source_line`, `FrameIdle`。
- `__all__` を同期。cli.py の import はこの新エクスポートに合わせる。

### `gui.py`（stub、追従のみ）

- 現状 `launch_gui(camera_id: int)` の print stub。core 依存はないため破壊はないが、
  一貫性のためシグネチャを `launch_gui(source: str)` に変更（本体は未実装のまま）。

### 共有 run-loop pump

`sink.py` の `_make_run_loop_pump()` を共有ヘルパ（例 `core/syphon_runtime.py` か
`frames.py`）へ抽出し、source/sink 双方から使う。sink 側の import はそのヘルパ参照に変更。

## エラーハンドリング

- サーバー未発見(`--source-list` 空) → "No Syphon sources found." を出して exit（既存 webcam と対称）
- 指定名が見つからない(headless) → エラー exit 1
- retire/接続断 → `is_valid` False → `EndOfStream` → 正常終了(exit 0)
- 受信例外 → 既存の capture worker crash 経路(`CaptureFailed`)に乗る

## テスト方針（t-wada TDD）

- **PoC 先行**（`pocs/`）: 送信元は既存 `SyphonSink` か gemelli。
  検証項目: (a) client の新フレーム検出に run-loop pump が必須か, (b) 受信 FPS,
  (c) RGBA→BGR 整合性, (d) server retire 時の `is_valid` 挙動,
  (e) メモリ記録の「syphon-python 0.1.1 バグ」が受信側で再現するか。
- **単体**: fake `SyphonClientLike`(has_new_frame/new_frame_image/is_valid/stop) で
  `read_frame_bgr` の `FrameReadyBgr` / `FrameIdle` / `EndOfStream` を赤→緑。
  `_capture_worker` が `FrameIdle` で失敗カウントしないことを検証。
- **SyntheticSource** の既存テストは維持。
- **pipeline** テストは fake source で `FrameIdle` 経路を含めて通す。

## スコープ外（YAGNI）

- Windows Spout 受信（後続タスク。`read_frame_bgr`/`create` に同型 case を足すだけの想定）
- 複数入力の同時受信・合成
- GUI 側の入力選択 UI（本設計は core + CLI。GUI は core を参照するので追従は別タスク）
```
