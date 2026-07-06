# Windows Spout 出力 sink 設計

- 日付: 2026-07-06
- 状態: 承認待ち
- 対象: `src/web_cam_mask/core/sink.py`, `src/web_cam_mask/cli.py`, `pocs/`

## 背景 / 目的

現状、出力 sink は macOS の Syphon のみ実装されている。`create_sink()` は
`darwin` 以外では `UnsupportedPlatform` を返し、Windows では CLI が
`unsupported platform: win32` で終了する（`sink.py:98`, `cli.py:93-95`）。

Windows で Syphon の代わりに Spout で同じ RGBA フレームを共有出力できるように、
`SpoutGL`（`pyproject.toml:19` に win32 依存として宣言済み・未実装）を使った
`SpoutSink` を実装する。macOS の挙動は一切変更しない。

## 前提となる調査結果（確定事項）

- `SpoutGL.SpoutSender` は `sendImage`（ピクセルバッファ経路）でも **呼び出し
  スレッドに有効な OpenGL/WGL コンテキストが必須**。`OpenSpout()` が
  `wglGetCurrentDC()` を要求するため、コンテキストなしでは初期化に失敗する。
- ライブラリ組み込みの `sender.createOpenGL()` が非表示ウィンドウで WGL コンテキストを
  用意する。GLFW / pygame への追加依存は不要。使用後は `sender.closeOpenGL()`。
- WGL コンテキストはスレッドアフィニティを持つ。**コンテキストの作成・send・破棄は
  同一スレッドで行う**必要がある。
- 本アプリの render loop（`sink.publish` の呼び出し元）は **メインスレッド**で回る
  （`pipeline.py:5,179`）。`create_sink` / `publish` / `close` はいずれも
  cli.py のメインスレッド上（`cli.py:91,102→pipeline,104`）。→ 単一スレッド所有で
  完結し、キューや専用 GL スレッドは不要。
- `sendImage(pixels, width, height, glFormat, bInvert, hostFbo) -> bool`。
  引数は位置順。`glFormat=GL_RGBA` で RGBA/uint8/C-contiguous バッファをそのまま渡す
  （チャネル入れ替え不要）。バッファは pybind11 側で contiguous & サイズ検証され、
  不足なら例外を送出（サイレント失敗ではない）。
- 向き: 通常の左上原点 numpy フレーム + `bInvert=False` で受信側に正立表示される想定
  （Syphon の `is_flipped=True` と等価）。**要 PoC で実機目視確認**。
- `SpoutGL` は型スタブ・`py.typed` を同梱しない。Python 未バインド: `setSenderFormat`,
  `holdFps`（スタブや呼び出しで参照しないこと）。

## スコープ

- 対象: CLI（`typer`）経路の Windows Spout 出力。
- 対象外: GUI（Dear PyGui）経路。`gui.py` は現状スタブ（Phase 3）。DPG は自前の GL
  コンテキストを持つため別途検討が必要だが本設計には含めない。

## アーキテクチャ

既存の `FrameSink` Protocol / `create_sink` ファクトリ抽象をそのまま活かし、Syphon と
同じ形の Spout 実装を追加するだけ。呼び出し側の分岐は `match` に 1 ケース追加。

```
create_sink(server_name, flip, platform)
  ├ platform == "darwin" → SyphonSink  (現状のまま)
  ├ platform == "win32"  → SpoutSink   (新規)
  └ その他                → UnsupportedPlatform

SinkCreateResult = SyphonSink | SpoutSink | UnsupportedPlatform
```

### `SpoutSink`（`core/sink.py`）

- import: `import SpoutGL  # pyright: ignore[reportMissingTypeStubs]` と
  `from OpenGL.GL import GL_RGBA`（または `SpoutGL.enums.GL_RGBA`）。既存 syphon import と
  同じく pyright:ignore で型未提供を明示（ステークホルダー決定: ローカル .pyi は作らない）。
- `__init__(self, sender: SpoutGL.SpoutSender, *, invert: bool = False) -> None`
  - `sender.setSenderName(server_name)` はファクトリ側で実施（下記）。
  - `sender.createOpenGL()` をファクトリ側でメインスレッド上で呼ぶ（`__init__` 前後）。
    ※ 作成スレッド = publish スレッド（メイン）で一致させる。
  - `self._sender = sender`, `self._invert = invert` を保持。
- `publish(self, frame_rgba: RgbaFrame) -> None`
  - `height, width = frame_rgba.shape[0], frame_rgba.shape[1]`
  - `self._sender.sendImage(frame_rgba, width, height, GL_RGBA, self._invert, 0)`
  - 戻り値 `bool`。False は「今フレーム送信不可（受信側未接続等の一時状態）」であり
    毎フレーム例外にはしない。ログ方針は実装時に PoC 結果を見て決める。
- `close(self) -> None`
  - `self._sender.releaseSender()` の後 `self._sender.closeOpenGL()`。

Syphon の `flip: bool = True` に対し Spout は `invert: bool = False` を既定とする。
両者は「同じ左上原点フレームを正立表示する」ための各 API 固有の値であり、意味は
「正立補正」で一致する。`create_sink` の公開引数は現状の `flip` を維持し、Spout 側は
正立になる値へ内部マッピングする（既定で正立、`flip` 反転で上下反転）。

### `create_sink` ファクトリ

```python
def create_sink(server_name, *, flip=True, platform=sys.platform) -> SinkCreateResult:
    if platform == "darwin":
        return SyphonSink(server=SyphonMetalServer(server_name), flip=flip)
    if platform == "win32":
        sender = SpoutGL.SpoutSender()
        sender.setSenderName(server_name)
        sender.createOpenGL()
        return SpoutSink(sender=sender, invert=not flip)  # flip=True→invert=False で正立
    return UnsupportedPlatform(platform=platform)
```

`invert=not flip` の対応は PoC の目視結果で最終確定する（下記リスク）。

### `cli.py` の分岐

`match sink_result` に `case SpoutSink() as sink: pass` を追加。`assert_never` の
網羅性を維持する。`sink.close()` は既存の `finally` がそのまま呼ぶ。

## データフロー

```
render loop (main thread)
  process_frame → bgr_to_rgba(out)   # RGBA/uint8/C-contiguous
  → sink.publish(rgba)
       SpoutSink: sender.sendImage(rgba, w, h, GL_RGBA, invert, 0)
```

Syphon 経路と同一のフレーム型（`RgbaFrame`）をそのまま流す。変換の追加は不要。

## エラーハンドリング

- `createOpenGL()` 失敗（WGL コンテキスト取得不可）: ファクトリで検知し、明示的に
  失敗を返すか例外にする。PoC で失敗時の戻り/挙動を確認して方針決定。
- `sendImage` が False: 一時状態として扱い、致命扱いにしない。
- バッファ不正: pybind11 が例外送出 → 上流に伝播（サイレント化しない）。

## テスト戦略

- `create_sink` の分岐: `platform="win32"` で `SpoutSink`、`platform="darwin"` で
  `SyphonSink`、その他で `UnsupportedPlatform` を返すことをユニットテスト。
  SpoutGL は実機依存なのでファクトリ内の SpoutSender 生成／createOpenGL は
  テスト時に注入・モック可能な形にする（例: sender factory を引数化 or 内部関数分離）。
- `SpoutSink.publish`: モック sender に対し `sendImage` が
  `(frame, width, height, GL_RGBA, invert, 0)` で呼ばれることを検証。
- `SpoutSink.close`: `releaseSender` → `closeOpenGL` の順序を検証。
- 実機経路（createOpenGL/実送信/向き）は PoC + OBS + Spout2 plugin で目視確認
  （自動テスト対象外）。

## 検証（PoC ファースト）

`pocs/poc6_camera_to_spout.py` を最初に作り、`core` に触れる前に実機検証する:

1. `SpoutSender` + `createOpenGL()` + `sendImage` ループが動くこと（`sendImage` が
   False を返し続けないこと）。
2. **OBS + Spout2 plugin** の Spout source で受信し、映像が正立表示されること
   （`bInvert`/`invert` の正しい値を確定）。
3. 解像度変更時に送信が継続すること（サイズ変化ハンドリング要否の確認）。

PoC で確定した `invert` の値と失敗時挙動を core 実装（`SpoutSink` / `create_sink`）に反映する。

## 未解決 / リスク

- `invert` の最終値は PoC 目視で確定（設計上は `flip=True`→正立を既定と仮定）。
- `createOpenGL()` の非表示ウィンドウがメインスレッドのイベント処理を要求するか（Syphon の
  run-loop pump のような周期処理が必要か）は PoC で確認。現時点では不要と想定。
- GUI（DPG）経路は別設計。本設計では扱わない。

## 実装順序（概略）

1. PoC（`pocs/poc6_camera_to_spout.py`）で実機検証（OBS 目視）。
2. `SpoutSink` を TDD で追加（sender をモックしたユニットテスト → 実装）。
3. `create_sink` に win32 分岐を追加（分岐のユニットテスト）。
4. `cli.py` の `match` に `SpoutSink` ケースを追加。
5. difit でレビュー依頼。
