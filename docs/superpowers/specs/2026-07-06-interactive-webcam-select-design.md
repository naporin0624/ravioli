# Interactive Webcam Selection on No-Arg Launch — Design

Date: 2026-07-06
Status: Approved by stakeholder (conversation)

## Goal

`web-cam-mask` を引数なしで起動したとき、camera 0 で即起動する現行挙動をやめ、
利用可能な webcam を矢印キーで選択する対話UIを表示してから、選択された
camera index でパイプラインを起動する。

## Requirements（確定事項）

| 項目 | 決定 |
|---|---|
| UI 形式 | 矢印キー選択（questionary の `select`、↑↓ + Enter） |
| 非TTY（パイプ / CI）で引数なし | stderr にメッセージを出して exit 1（意図しないカメラでの配信開始を防ぐ） |
| webcam 0 台 | stderr に `No webcams found.` で exit 1 |
| webcam 1 台 | スキップせず選択UIを出す（どのカメラで配信が始まるか必ず目視確認） |
| 選択キャンセル（Ctrl+C。questionary の `.ask()` が None を返す） | `cancelled` を表示して exit 130 |
| `camera_id` 明示指定時 | 従来どおり選択UIを経由せず即起動（回帰なし） |
| `--web-cam-list` | 従来どおり一覧表示のみ（対話UIより優先） |
| その他のフラグ（`--mode` 等） | 対話モードでもそのまま有効。変わるのは camera index の決め方だけ |

## Approach

**questionary を CLI 層に追加**（`uv add questionary`、2.1.1 / py.typed 同梱を確認済み）。
core は既存の `list_webcams()` を提供するだけで、対話UIは renderer の差分として
`cli.py` に閉じる（CLAUDE.md の「cli → core、違いは renderer」方針）。

却下した代替案:
- prompt_toolkit 直接自作 — キーハンドリング自前実装は Phase 1 に過剰
- 標準ライブラリ（curses/termios）— ターミナル差異対応とテスト容易性で劣る

## Design

### 選択結果の型（cli.py）

`precise-type-modeling` / `branching-modeled-state-with-match` 準拠の tagged union:

```python
@dataclass(frozen=True)
class CameraSelected:
    index: int

@dataclass(frozen=True)
class SelectionCancelled: ...

@dataclass(frozen=True)
class NoWebcamsAvailable: ...

@dataclass(frozen=True)
class StdinNotInteractive: ...

SelectionResult = CameraSelected | SelectionCancelled | NoWebcamsAvailable | StdinNotInteractive
```

### 選択ロジックの分離（テスト容易性）

questionary 呼び出しは `Protocol` で注入可能にする:

```python
class WebcamPrompt(Protocol):
    def __call__(self, webcams: Sequence[WebcamInfo]) -> int | None:
        """選択された camera index。キャンセル時は None。"""
```

- `select_webcam(webcams, *, prompt, stdin_is_tty) -> SelectionResult` が純粋な分岐ロジックを持つ
- 本番実装 `_questionary_prompt` は `questionary.select(...).ask()` を包み、
  `Any` 戻り値を境界で即 int にパース（`explicit-primitive-conversion` 準拠）
- 選択肢ラベルは既存の `format_webcam_line(info)` を流用（カメラ名つき）

### main() のフロー変更

```
camera_id is None かつ --web-cam-list なし
  → select_webcam(...) を match:
      StdinNotInteractive → stderr "no camera_id given and stdin is not a terminal; pass a camera index" → exit 1
      NoWebcamsAvailable  → stderr "No webcams found." → exit 1
      SelectionCancelled  → "cancelled" → exit 130
      CameraSelected(index) → PipelineConfig(camera_index=index, ...) で従来どおり起動
      case _ as unreachable: assert_never(unreachable)
```

TTY 判定は `sys.stdin.isatty()`。

## Testing（t-wada TDD）

fake prompt 注入で TTY なしに全分岐を検証（既存 249 tests に追加）:

1. 非TTY → `StdinNotInteractive` / CLI 経由で exit 1 + stderr メッセージ
2. `list_webcams()` 空 → `NoWebcamsAvailable` / exit 1
3. fake prompt が index を返す → `CameraSelected` / その index が `PipelineConfig.camera_index` に渡る
4. fake prompt が None（キャンセル）→ `SelectionCancelled` / exit 130
5. `camera_id` 明示指定時は prompt が呼ばれない（回帰確認）
6. `--web-cam-list` は対話UIを経由しない（回帰確認）

## Out of Scope

- GUI window での選択（Phase 2 の gui renderer で扱う）
- カメラのプレビュー表示・輝度/露出設定
- 選択結果の永続化（前回選んだカメラの記憶）
