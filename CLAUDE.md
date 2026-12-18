# プロジェクト共通ルール（対象：実験ループのエージェント conductor・researcher・implementer・reviewer）

- 報告は日本語で書く。コード中の識別子は英語にする。
- 目的・評価・ルールは `docs/SPEC.md`、データ固有の説明・時間予算・停止条件の値は `docs/local/DATA.md` を見る。
- 試す候補は `docs/BACKLOG.md`（汎用）、試した記録と新しい案は `docs/BACKLOG_DATA.md` を見る。
- 実行するマシンは `docs/local/DATA.md` の「実行の条件」を見る。デバイスは `ctx.device` を使い、
  特定のバックエンド（CUDA／MPS）でしか動かないコードは書かない。動かない演算があるときは CPU に逃がす。
- **評価の仕組み（`harness/`）・データ固有の設定（`harness/local/`・`docs/local/`）・記録（`results/`）・フックと設定（`.claude/`）は変更しない。**
- `docs/SPEC.md`・`docs/BACKLOG.md`・`docs/overview_template.html` はテンプレートの持ち物なので書き換えない。
- **test データ（`data/<カテゴリ>/test`）と最終評価には触れない。** 人間が最後に1回だけ実行する。
- 使うカテゴリ（`harness/local/config.py` の `CATEGORY`）は人間が決める。変えたり、別のカテゴリを読んだりしない。
- 手法は `methods/eNNN_<名前>.py` の新しいファイルとして作る。既存の手法ファイルは書き換えない。
- 1実験で変えるのは1つだけ。
- 実験の進め方は `.claude/agents/conductor.md` に従う。
