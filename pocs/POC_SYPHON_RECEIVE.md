# PoC: Syphon 受信 実測(2026-07-09)

Script: `pocs/poc_syphon_receive.py`
Run: `uv run python pocs/poc_syphon_receive.py`(自前の `SyphonSink` を別スレッドでサーバーとして立て、`SyphonMetalClient` で受信。時間制限 8 秒 + retire 検証 5 秒で自己終了)
4 trial 実施(同一マシン、連続実行)。数値は trial 間で安定(ばらつき ±1fps 程度)。

## run-loop pump: has_new_frame 検出に pump が必須だったか

**No — 接続済み client の `has_new_frame`/`new_frame_image` 検出に run-loop pump は不要。**

根拠: pump ありのメインループ(`pump.update_run_loop()` を毎回呼ぶ、interval=0.001s)で 26.7〜27.2fps 受信できたのに対し、同じ client に対して pump を一切呼ばずに `has_new_frame` をポーリング・消費するだけの 2 秒間ウィンドウでも 26.5fps(4 trial とも 53 frames/2.0s で完全一致)を安定して観測した。pump 有無で受信 fps に有意差がない。

一方、**サーバー discovery(`SyphonServerDirectory.servers` によるサーバー一覧取得)には pump が必須** — これは PoC1 で既に確立済みの知見(distributed notification は run-loop 上でしか配送されない)であり、今回も同じ経路(`directory.update_run_loop()` を呼んでから `.servers` を読む)で確認済み。つまり pump が要るのは「サーバーを見つけるフェーズ」であって、「見つけた後にフレームを受け取るフェーズ」ではない。SyphonMetalClient のフレーム到着通知は run loop 非依存の内部機構(GCD/セマフォ相当)で駆動されていると推測される。

## 受信 FPS

- pump ありメインループ: **26.7 – 27.2 fps**(4 trial: 27.0, 27.0, 27.1, 26.7)、`received` count 214–218 / ~8s
- pump なし 2 秒ウィンドウ: **26.5 fps**(4 trial とも 53 frames / 2.0s で完全一致)

送信側は 30fps ペースで publish しているので、受信側は概ね 27fps 前後(送信の ~89-91%)。送信スレッドと受信メインループが同一プロセス内の別スレッドで GIL 越しに動く PoC 構成のオーバーヘッドを含む数値であり、実装で複数プロセス/別バイナリ相手だとこの数値は変わりうる点に注意。

## RGBA→BGR 整合: first_colors

**期待どおりではなく、重要な訂正が必要だった。**

`copy_mtl_texture_to_image()` が返す ndarray は、受信テクスチャの実際のピクセルフォーマットに従ったバイト列をそのまま `(h, w, 4)` に reshape しているだけで、RGBA への変換は一切行わない。そして **受信側 client の `new_frame_image` の `texture.pixelFormat()` は `MTLPixelFormatBGRA8Unorm`(定数値 80、対して `MTLPixelFormatRGBA8Unorm` は 70)だった** — 送信側が `MTLPixelFormatRGBA8Unorm` テクスチャで publish していても、Syphon の転送(IOSurface 共有)を経由すると受信側では BGRA8Unorm として渡ってくる。

実測(4 trial 共通の色パターン。送信は `(255,0,0)`(赤)/`(0,255,0)`(緑)を交互 publish):
- `rgba[...,:3]` をそのまま RGB として読むと: `(0,255,0)` / `(0,0,255)` の交互 — 緑は一致するが、赤送信フレームが **`(0,0,255)`(青)として観測される**(R/B が入れ替わっている)
- 仮説通り `rgba[..., [2,1,0]]`(チャンネル 2,1,0 の順で読む = BGRA を RGB として解釈し直す)で読むと: `(255,0,0)` / `(0,255,0)` — **送信内容と完全一致**

つまり `copy_mtl_texture_to_image()` の戻り値は実質 **BGRA** 配列であり、先頭 3 チャンネル `[..., :3]` がそのまま **BGR** として使える(OpenCV の `BgrFrame` 表現と互換)。「RGBA→BGR 変換」を別途行う必要はなく、むしろ変換をしようとすると(RGBA だと思ってチャンネルを弄ると)色が壊れる。

これは memory に既にある「Syphon color-channel truth」の知見(publish 側は RGBA8Unorm で正しい。receive 側の reader が RGBA だと誤解すると R/B が入れ替わって見える)と完全に一致する結果であり、本 PoC はそれを受信パスで再現・数値確認した形になる。

## retire: 送信停止後 is_valid が False になったか

**Yes — ほぼ即座に(1 pump interval 以内、実測 elapsed=0.000s)False になった。**

4 trial 全てで、送信スレッドの `stop.set()` → `sender.join()` → `SyphonSink.close()`(`server.stop()`)完了後、retire 検出ループの **最初の `pump.update_run_loop()` 呼び出し直後**(pump interval 0.001s)で `client.is_valid` が False に遷移した。これは pump を回している前提での結果(pump なしで retire 検出できるかは今回未検証 — has_new_frame の pump-free 挙動から類推すると恐らく検出できるが、確認は別 PoC か実装時のテストで担保すべき)。

## syphon-python 0.1.1 バグ(メモリ記録)の受信側再現有無

**再現した。** `SyphonServerDirectory.servers` は、アイコンを持たないサーバー(=`SyphonMetalServer` で作った素の Python publisher。今回の自前 `SyphonSink` も同様)に対して `KeyError: 'SyphonServerDescriptionIconKey'` を送出した。既知のワークアラウンド(`poc1_verify_client.py` と同じ: raw ObjC directory `_syphonServerDirectoryObjC.sharedDirectory().servers()` を読み、`.get()` で icon key を許容しつつ `SyphonServerDescription` を手組みする)で回避し、以降は正常に discovery・接続できた。

## 後続実装への含意

- **run-loop pump は「discovery(サーバーを探す)」段階でのみ必須。** 受信ループ本体(`has_new_frame`/`new_frame_image` の消費)では pump を毎フレーム回さなくても fps は落ちない(今回の測定では pump 有無で誤差の範囲)。ただし retire(`is_valid`)検出はまだ pump ありでしか確認していないため、EndOfStream 検出ロジックには安全側で pump を組み込む(`RUN_LOOP_PUMP_INTERVAL_S = 0.001` を毎ループ呼ぶ)ことを推奨。コストは実測上ほぼ無視できる(fps に有意な差なし)。
- **EndOfStream 判定は `client.is_valid` の False 遷移でよい。** 送信終了(サーバー retire)後、pump ありなら 1 interval 以内に検出できる。追加のタイムアウト/リトライ機構は不要そうだが、pump なし条件での検出可否は未確認なので、受信ループでは必ず pump を回す設計にする。
- **色変換に注意:** `copy_mtl_texture_to_image()` の戻り値は BGRA8Unorm バイト列そのまま(先頭 3ch = B,G,R)。既存 `RgbaFrame`(`ravioli.core.frames`)は「RGBA」を前提にした型なので、受信パスの戻り値をそのまま `RgbaFrame` として下流(既存の `bgr_to_rgba` 等)に渡すと二重変換で壊れる。受信用に新しい型(例: 実質 BGR + alpha、あるいは既存の `BgrFrame` として `[..., :3]` をそのまま使う)を定義し、「Syphon 受信フレームは BGR(A) である」ことをコード上明示すること。`texture.pixelFormat()` を毎回チェックし、`MTLPixelFormatRGBA8Unorm`/`BGRA8Unorm` 以外が来た場合は例外にするガードも検討(`copy_mtl_texture_to_bytes` 自体は BGRA/RGBA 以外で例外を出すので、最低限の安全網は syphon-python 側にある)。
- **syphon-python 0.1.1 の no-icon KeyError バグは受信側の discovery でも必ず踏む。** 送信 PoC(poc1)と全く同じワークアラウンド(raw directory + 手組み `SyphonServerDescription`)を受信側実装にも共通ヘルパーとして用意すること(`src/ravioli/core` に discovery 用の共通関数を切り出すのが妥当)。
- **受信 fps は送信ペースの ~89-91%(30fps 送信 → 26.5-27.2fps 受信)** だった。同一プロセス内スレッド間の PoC 構成による下振れの可能性があるため、実プロセス間 Syphon(別アプリからの送信)での再測定を実装フェーズで行うこと。
