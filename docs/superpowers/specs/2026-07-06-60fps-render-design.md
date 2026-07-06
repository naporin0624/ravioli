# 60fps 化: 60Hz エフェクト駆動レンダリング設計(2026-07-06)

## 背景と決定

- カメラ実測(2026-07-06、この Mac 内蔵): **全解像度で 30fps ハードキャップ**(1080p/720p/480p いずれも実測 30.0fps、`CAP_PROP_FPS=60` は無視される)。カメラ側から 60fps を得る道はこのハードウェアに存在しない
- ステークホルダー決定: **60Hz エフェクト駆動**を採用。render loop をカメラ同期(新フレーム待ち)から **60Hz 自前 tick** に変え、新フレームが無くても最新フレームで再描画する。エフェクト時刻が進むため LFO・shatter・バンド揺らぎが 60fps で動く(下地の映像更新は 30fps のまま)。将来 60fps カメラを繋げば映像も 60fps 化する
- Phase 1 実測: fx = 19.8ms(60Hz には 16.6ms 以下が必要)、tris ≈ 98。**三角形数が少ないのに fx が重い** = コストは fillPoly ループではなく 1080p フル解像度の処理(frame.copy / マスク upscale + boolean fill / 変換)にある疑いが濃厚 → **プロファイリングを最初のタスクにし、推測で最適化しない**

## ゴール

`web-cam-mask 0` の Syphon 出力が **55fps 以上で持続**(60Hz tick、fx p50 ≤ 14ms)。カメラ 30fps・seg ~26Hz は不変。エフェクトの動きが視覚的に 60fps。

## 設計

### render loop: 新フレーム待ち → 60Hz tick(core/pipeline.py)

- `PipelineConfig` に `render_fps: float = 60.0` を追加(CLI `--render-fps`)
- ループは monotonic deadline スケジューリング: `next_tick += 1/render_fps`、`cond.wait(timeout=max(0, next_tick - now))` で待つ(stop 系シグナルは notify で早く起きる)。tick ごとに最新フレーム+マスクのスナップショットを取り、**フレームが前回と同じでも再描画**(`time_sec` が進む)
- 終了semantics の簡素化: capture 停止(`CaptureEnded`/`CaptureFailed`)を検知したら**即終了**(旧「最終フレームの drain」は不要になる — 最新フレームは毎 tick 描画済み)。exit code は従来どおり(Ended/Ctrl+C=0、Failed/seg死亡=1)
- warm-up(gate 時、初回マスクまで publish しない)と privacy 不変条件は不変
- `process_frame` の `time_sec` は tick 時刻。同一フレームの再描画でも LFO/シャッフルは進む

### 二重色変換の解消(core/capture.py + pipeline)

現状: `read_frame` がカメラ BGR→RGBA 変換し、capture worker が即 RGBA→BGR に戻している(フレームあたりフル解像度コピー2回の純粋な無駄)。`read_frame_bgr(source, frame_index) -> FrameRead`(BGR のまま返す)を追加し、pipeline はこちらを使う。既存 `read_frame` は互換のため残す(既存テスト・PoC 経路は不変)。

### fx 最適化(core/effects/polytrace.py — プロファイル駆動)

手順: まず `process_frame` の段階別実測(1080p 入力、代表 soup)でコストの正体を特定してから、計測が指す箇所だけを最適化する。候補(実測で裏取りしてから適用):

- `canvas[mask_full > 0] = COLOR_FILL_BGR`(1080p boolean fancy-index)→ `cv2.copyTo` / bitwise 合成
- `frame_bgr.copy()`(1080p 6MB)→ 合成順の見直しで省けるか
- マスク upscale(INTER_NEAREST at 1080p)→ 縮小側で済ませられるか
- fillPoly per-triangle ループ → 同色グループ化(seed 明度を 16 段階量子化 — fill/wire。視覚差は無視できる)。**video モードの重心色は量子化しない**(色味維持の決定を壊さない)
- 受け入れ基準: **process_frame p50 ≤ 14ms @ 1080p**(60Hz 予算 16.6ms − publish/変換のマージン)。視覚回帰は preview 画像の before/after 目視で確認

### 変わらないもの

- seg スレッド / dilate / warm-up / マスク鮮度設計
- polytrace のアルゴリズム・見た目(明度量子化を除き、量子化も 16 段階なら不可視)
- duration なし・Ctrl+C 終了

## テスト戦略

- pipeline: 既存 fake ベーステストを新 semantics に更新(「publish 数 ≤ フレーム数」の上限撤廃 — tick 駆動では再描画で超えうる)。追加: **デカップリング証明** — ゆっくり供給する fake source(数フレーム、各 read で短い sleep)+ 高い render_fps で「publish 数 > 供給フレーム数」を assert(余裕のあるマージンで flake 回避)
- capture: `read_frame_bgr` の union/色順テスト(FakeCaptureDevice 流用)
- effects: 最適化後も既存 37 テストが green(挙動保存の網)+ 量子化を導入した場合はその単体テスト
- live 実測: 定期ログで `fps=55+` 持続、`camera fps: 30` のまま、目視でエフェクトのヌルヌル感

## スコープ外

- 60fps カメラの調達・検証(将来。解像度ネゴシエーションは fps_request 同様ベストエフォートで既に追加可能な構造)
- seg の高速化(26Hz で十分 — マスク鮮度は dilate で吸収済み)
- GUI

## 成功条件

1. `uv run web-cam-mask 0` の定期ログで **fps ≥ 55 が持続**(この Mac、gated、カメラ 30fps)
2. process_frame p50 ≤ 14ms @ 1080p(プロファイルで段階別に記録)
3. エフェクト(LFO/shatter)の動きが 30fps 時と比べ視覚的に滑らか(shatter パラメータ付き実行で確認)
4. 品質ゲート全 green、preview の見た目退行なし(video モードの色味不変)
