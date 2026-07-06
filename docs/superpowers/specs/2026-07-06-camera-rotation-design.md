# カメラ縦向き（回転）対応 設計

日付: 2026-07-06
ステータス: 承認待ち → 実装へ

## 目的

物理的に 90°/180°/270° 回転して設置された webcam（縦向き設置など）に対応する。
回転はキャプチャ直後・YOLO 検出前に適用するため、人物検出・マスク生成・polytrace
エフェクト・Syphon 出力のすべてが回転後の正しい向きで動作する。縦向きカメラでは
Syphon 出力が縦長解像度（例: 1080×1920）になる。

## 決定事項（ステークホルダー確認済み）

- 指定方法: CLI オプション `--rotate`（デフォルト 0 = 回転なし）
- 対応範囲: 90/180/270 の回転のみ。ミラー反転（flip）は対象外
- 配置層: `PipelineConfig` にフィールドを追加し `_capture_worker` で適用
  （approach A。`FrameSource` union への `RotatedSource` variant 追加案は
  match 箇所全部への波及が大きく見送り）

## 設計

### 1. 型と回転関数

配置: `core/frames.py`（フレーム変換の既存置き場。`bgr_to_rgba` らと同居）

```python
type Rotation = Literal[0, 90, 180, 270]  # 時計回り

def rotate_bgr(frame: MatLike, rotation: Rotation) -> MatLike:
    match rotation:
        case 0:
            return frame
        case 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        case 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        case 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        case _ as unreachable:
            assert_never(unreachable)
```

`0` を union に含めることで「回転なし」も同じコードパスになり、呼び出し側の
if 分岐が不要になる。

### 2. パイプライン統合（`core/pipeline.py`）

- `PipelineConfig` に `rotation: Rotation = 0` を追加
- `_capture_worker` が `FrameReadyBgr` を受け取った直後に `rotate_bgr` を適用し、
  回転済みフレームを `state.latest_frame` に格納

コスト: `cv2.rotate` は 1080p BGR で ~0.5ms（memcpy 相当）。キャプチャスレッドの
60fps 予算（16.6ms）に対して無視できる。`rotation=0` は早期 return で実質ゼロコスト。

### 3. CLI（`cli.py`）

```
--rotate [0|90|180|270]   時計回りの回転角（度）。デフォルト 0
```

typer は `Literal[int]` を直接受けられないため、境界でパースする
（precise-type-modeling 準拠）。`class RotateChoice(str, Enum)` か
callback validation で受け、`Rotation` に変換して `PipelineConfig` へ渡す。
不正値（例: 45）は typer の choice エラーで即 reject。

### 4. エラーハンドリング

- CLI 境界: 不正な回転角は typer が exit code 2 で reject
- core 側: `Rotation` 型で静的に保証されるため実行時チェック不要

### 5. テスト計画（t-wada TDD）

1. **`rotate_bgr` 単体**: 非対称な小画像（2×3 px、各画素が一意な値）で
   4 方向すべての画素位置を厳密検証。90° を 4 回で identity、
   90°+270° で identity などの性質も確認
2. **パイプライン統合**: 既存の `FakeCaptureDevice` パターンで横長フレームを流し、
   `rotation=90` の config で sink に縦長（幅と高さが入れ替わった）フレームが
   届くことを検証
3. **CLI パース**: `--rotate 90` → `PipelineConfig.rotation == 90`、
   `--rotate 45` → エラー exit

## スコープ外

- ミラー反転（`--flip`）
- カメラ向きの自動検出（webcam は向きを OS に報告しない）
- 設定ファイルでの per-camera 記憶
- GUI 側の回転 UI（Phase 2 以降、core の `PipelineConfig.rotation` をそのまま使える）
