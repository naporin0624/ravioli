やりたいこと
- cli 起動
  - gui window が立ち上がる
- cli --web-cam-list で利用できる webcam を全て出力
- cli <web-cam-id> で起動
- 特定人物の顔を fewshot learning して mask するアプリケーションを作成する
  - 特定人物は複数設定できると良い
- https://github.com/napolab/fx-demo の trace のような wired track ができると良い
- 結果は spout/syphon で出力すること
- gui, cli で同じ module を参照したいので core を作って欲しい
 - cli --> core, gui --> core で依存を一箇所にしつつ cli, gui の違いを renderer の違いにする

## project rules

- t-wada の TDD で実装すること
- PoC を作って細かく検証して進めること
- node の依存が必要な場合は pnpm を使って setup すること
- version 管理は mise に任せたい
  - mise と uv の連携を調査してから
- 実装をする前にライブラリについて知らないことがある時は context7, web で調査してから進めること。
- husky で commit 時に lint, typecheck を実行すること
- 勝手に commit しないこと
- 実装は小さいタスクに分けて実装すること。実装が終わったら difit を起動して私に review 依頼すること
- review で繰り返し受けた内容は rules, skills にすることで永続化して
  - review の内容はまず memory に記憶して繰り返し指摘されるものは skills にすること
- 実装は subagent に分けること。sonnet5 を利用して
 - sonnet5 が意図しない動作を行った時それを /superpower:writing-skills で修正するための skills を作ること


## skills（該当コードを書く前に必ず invoke すること）

Python を書く・触るときは、下記のうち該当するものをコードを書く前に必ず Skill tool で invoke すること（`.claude/skills/`）。

- **`precise-type-modeling`** — 型注釈 / class / TypedDict / pydantic model / 関数シグネチャを書く・変換するとき。`Any`/`dict[str, Any]`/`cast()` 排除、全状態を Literal タグ付き union、境界では pydantic で即パース。
- **`branching-modeled-state-with-match`** — dataclass variant の union や Literal タグで分岐するとき。`match` + 末尾 `case _ as unreachable: assert_never(unreachable)`（自作 helper 禁止、fallback return 禁止、dict lookup 禁止）。
- **`explicit-primitive-conversion`** — `int(x)`/`str(x)`/`bool(x)`、bare `if x:`、`x or default`、`filter(None, xs)` を書きそうなとき。truthiness 崩壊禁止、条件は名前で書く（`is None` / `== ""` / `> 0`）。
- **`prefix-match-processor`** — `str.startswith` の前方一致分岐（`"file."`/`"edit."` 等の名前空間ファミリ）が増えるとき。if-chain → `Protocol` plugin registry（`run(command) -> Result[T, Command]` + first-match runner）。
- **`chaining-returns-results`** — dry-python `returns` の Result / FutureResult を合成・連鎖するとき。`.bind`/`.alt`/`.lash` で繋ぎ、collapse は consumption edge で1回だけ。mid-pipeline の `.unwrap()`/`isinstance(r, Success)` 禁止。
- **`early-return-guards`** — 条件分岐を持つ関数を書く・改修するとき。前提条件は冒頭で反転して return/raise/continue、return で終わる分岐の後の `else` 禁止、`result = None` を分岐で埋めて末尾 return するパターン禁止。ネスト深さ3以上の関数を触るならまず guard 化。
- **`three-word-naming`** — 関数・メソッド・クラスに命名するとき。3単語以内（サフィックス `_bgr`/`_px` や `_to_` も1単語カウント）。超えるなら命名でなくスコープの問題: 分解して合成するか、module/class の namespace に語を移す。テスト関数・定数は対象外。

注: `returns` は未導入。Result パイプラインを使い始める時に `uv add returns` すること。

## coding rules

- あなたは実装計画、ステークホルダーである私に対して要件のブレがなくなるまで AskUserQuestion で質問することに努め、実装は subagent に任せること
- 関数は単一責任で実装すること
- 同時に命令が複数来た時は Task で優先順位をつけて subagent に実装を任せること
- コメントはコードを見てもわからないことに関して書くこと。過去の文脈に対するコメントを書くことを禁止する。


## ui rules

- WCAG2.1 AA 基準を満たすように color token を設計すること
- UI は文脈に沿った内容にすること
    - 機械的なUIの利用は徹底的に避けること
    - 伝えたい情報はどんなものでその情報に適切な UI を常に考察、模索すること
    - ASCII ダイアグラムで提案すること
    - AskUserQuestion であなたが考えたパターンを私に提示してどれがいいか提案すること


## ref repository

ここに書かれているリポジトリには gh コマンドで参照し、既存実装を参照する前に ref repository の内容を先に探すこと
issue, .claude/rules, skills やコードが参考になる。

- rust の cli, spout/syphon 実装
  - https://github.com/naporin0624/bucatini

## resources rules
- 検証用の実写素材（顔検出・マスク処理のテスト画像など）が必要な時は `pexels` CLI で Pexels のストックフォトを取得してよい
    - 使い方は `/using-pexels-cli` skill を invoke して確認すること（コマンド名は `pexels`。`pexels-cli` ではない）
    - 検索: `pexels search "<query>" -n <件数> --json` / ダウンロード: `pexels download <id> -o <dir>`
    - HD 以上が必要な検証では download の variant は `original`（デフォルト）か `large2x` を使うこと。`-s large` は縦 ~650px しかないので使わない
    - ダウンロード先はリポジトリ直下を汚さないよう `assets/pexels/` などに集約し、必要なら .gitignore すること
- mockup 用の画像が必要な時は Codex CLI の組み込み画像生成スキル `$imagegen` を使うこと
- 使い方:
    - headless（推奨）: `codex exec "<生成したい画像の説明> $imagegen"`
    - 対話: `codex "<説明> $imagegen"`
    - 参照画像を渡す: `codex -i ref.png "<説明> $imagegen"` / `codex --image a.png,b.jpg "<説明>"`
- モデルは `gpt-image-2`。生成画像は `~/.codex/generated_images/`（`$CODEX_HOME/generated_images/`）に保存される
- 出力先パス・サイズ・品質・透過・枚数は プロンプト内に自然言語で指定する（`--out`/`--size` 等のフラグは不要）
- 用途: アイコン・バナー・イラスト・スプライト・プレースホルダ等のモックアップ素材
