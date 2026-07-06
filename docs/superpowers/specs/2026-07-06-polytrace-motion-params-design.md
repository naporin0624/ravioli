# polytrace 動き抑制パラメータ設計(2026-07-06)

## 背景と決定

- ステークホルダー報告: デフォルト起動時の polytrace の動きが激しすぎる。症状の内訳(本人確認済み): **(1) 輪郭が波打つ・脈動する**、**(2) 輪郭が細かく震える**、**(3) 全体の更新が速すぎる**。色のチラつきは今回の対象外
- 原因の対応関係:
  - (1) = LFO。`compute_thresholds` が `lfo_rate=0.98Hz, lfo_depth=0.21` でしきい値を ±12.6 輝度レベル揺らし、60Hz effect 駆動で常時波打つ。`lfo_rate`/`lfo_depth` は `PolytraceParams` に存在するが CLI 未公開
  - (2) = カメラノイズ。輝度フィールドが毎フレーム微変動し、再三角形分割で三角形が煮え立つ。時間方向の平滑化は現状なし
  - (3) = 毎 render tick(60Hz)で soup を再構築しているため
- ステークホルダー決定:
  - 更新速度の制御は **effect-fps 方式**(soup 再構築レートを落とし、間は前回 soup を保持 = コマ送り)。time-scale 方式は不採用(LFO は遅くなるがノイズ震えに無力)
  - **デフォルトは現状維持**(新パラメータは全て off。見た目の回帰リスクゼロ)
  - 「映像の更新 fps」の追加要望は既存 `--render-fps` と同義と判明したため取り下げ

## ゴール

CLI パラメータだけで polytrace の動きを落ち着かせられる。例: `--lfo-depth 0 --smooth 0.6 --effect-fps 15` で脈動なし・震えなし・コマ送りのシャード。デフォルト起動の見た目・fps 性能は不変。

## 設計

### 追加 CLI パラメータ(cli.py)

| オプション | 対応症状 | デフォルト | 範囲 | 意味 |
|---|---|---|---|---|
| `--lfo-rate` | 脈動 | 0.98(現行値) | ≥ 0 | しきい値 LFO の周波数 Hz(既存 params の公開) |
| `--lfo-depth` | 脈動 | 0.21(現行値) | 0–1 | LFO の深さ。0 で脈動停止(既存 params の公開) |
| `--smooth` | 震え | 0.0(off) | 0.0–0.95 | 輝度フィールド EMA の保持率。大きいほど落ち着く |
| `--effect-fps` | 更新速度 | 0(= 毎 tick、現行挙動) | 0 または正 | soup 再構築レート Hz。間は前回 soup を保持 |

`smooth` / `effect_fps` は `PolytraceParams` に追加(frozen dataclass のフィールド追加)。typer 側で min/max を宣言し、範囲外は CLI エラー。

### アーキテクチャ: pure 関数 + 明示的 state(core/effects/polytrace.py)

`process_frame` の pure 性を保つため、mutable な effect クラスではなく **frozen dataclass `PolytraceState` を引数/戻り値で引き回す**:

```python
@dataclass(frozen=True)
class PolytraceState:
    smoothed_field: NDArray[np.float32] | None  # EMA 累積(working 解像度、ゲート前)
    held_soup: NDArray[np.float32] | None       # 保持中のシャード soup
    next_effect_tick: float                     # 次に soup を再構築する time_sec

process_frame(frame_bgr, params, person_mask_work, time_sec, state)
    -> (出力フレーム, 三角形数, 新 PolytraceState)
```

- 初期状態は `PolytraceState(None, None, 0.0)`(モジュールに `INITIAL_STATE` 定数)
- render loop(pipeline.py)がローカル変数で state を引き回すだけ。スレッド共有の `_SharedState` には触れない(state を読み書きするのは render loop = メインスレッドのみ)

### データフロー(1 render tick)

```
frame ─ resize ─ to_luminance ─▶ EMA(smooth>0 のみ) ─ gate ─▶ field
                                    ▲ state.smoothed_field
time_sec >= next_effect_tick?
  ├ yes → thresholds(LFO) + build_soup + apply_shatter → soup を新 state に保持
  │        next_effect_tick += 1/effect_fps(スパイラル防止: render loop と同じ
  │        「1 tick 分までしか巻き戻さない」規則)
  └ no  → state.held_soup を再利用(LFO 時計も進まない = 脈動も effect-fps に同期)
canvas 合成(fill + render_soup)は毎 tick 現在フレームで実行
```

- **EMA はゲート前の生輝度に適用**: `smoothed = smooth * prev + (1 - smooth) * new`(float32 累積、field へは uint8 に丸めて戻す)。ゲート後に平滑化すると人物移動時にマスク外へシャードが残像として漏れるため、ゲートは常に現在マスクで行う
- `smoothed_field` の形状が現在の working 解像度と合わない場合(working_width 変更・回転などでサイズが変わった)は EMA をリセットして新フィールドから再開
- soup 保持中も canvas 合成は毎 tick 実行するため、背景映像・privacy fill・video モードの重心色サンプルは現在フレームに追従し続ける(privacy 不変条件は不変: fill は常に最新マスク)
- `effect_fps = 0` は「毎 tick 再構築」= 現行挙動と完全一致(held_soup を使わない)
- 三角形数の診断値(fps ログの `tris=`)は保持中も held_soup から数える

### 却下した代替案

- **time-scale 方式**: 上記の通り不採用(ステークホルダー決定)
- **mutable effect クラス**: 状態が隠れてテストしにくく、frozen dataclass + pure 関数の codebase スタイルに反する
- **ゲート後 EMA**: マスク外への残像漏れリスク

## テスト戦略(t-wada TDD)

1. **EMA**: `smooth=0` で恒等(既存出力とバイト一致)/ `smooth>0` でノイズ入り連続フィールドのフレーム間差分が減衰 / フィールド形状変更でリセット
2. **effect-fps**: tick 間で soup 再構築が走らない(held_soup が返る)/ tick 到来で再構築 / `effect_fps=0` で毎回再構築(現行挙動の回帰網)/ スパイラル防止(大幅遅延後にバーストしない)
3. **LFO 公開**: `lfo_depth=0` で thresholds が time_sec 非依存(既存 compute_thresholds テストに追加)
4. **CLI 配線**: 新オプション 4 つが `PolytraceParams` へ届く
5. **live 実測**: `--lfo-depth 0 --smooth 0.6 --effect-fps 15` で目視確認(脈動なし・震え減・コマ送り)+ デフォルト起動で fps ≥ 55 維持

## スコープ外

- 色のチラつき対策(seed の位置ベース安定化)— 今回症状に含まれず。将来課題
- GUI からの動的パラメータ変更(GUI フェーズで扱う)
- `explode` / `jitter`(shatter 系)の CLI 公開 — 動きを「追加」する側で今回の目的と逆

## 成功条件

1. デフォルト起動(`uv run web-cam-mask 0`)の見た目・fps が現状と不変(全テスト green + 実測 fps ≥ 55)
2. `--lfo-depth 0 --smooth 0.6 --effect-fps 15` で 3 症状すべての緩和を目視確認
3. pyright strict / ruff green
