# img-loop-claude

Claude Code だけで、画像の良否判別（OK / NG）の**学習方法を探す実験ループ**を自走させる土台です。
課題として与えられたデータセットの難しさ（少数データ・良品のばらつき・未知の不良など）に対して、仮説 → 実装 → 評価 → 採否を繰り返します。

## 基本の考え方：エージェントが変えてよい所と、変えてはいけない所を分ける

| 区分 | 場所 | 誰が変えるか |
|---|---|---|
| 評価の仕組み（固定） | `harness/` | 人間だけ（エージェントはフックと権限で禁止） |
| データ固有の設定（固定） | `harness/local/`・`docs/local/` | 人間だけ（同上）。カテゴリ・時間予算・サブグループ・`DATA.md` |
| 実験の記録（固定） | `results/` | ハーネスだけが追記する |
| 試す手法（可変） | `methods/eNNN_*.py` | implementer が1実験1ファイルで追加 |
| 考えたこと | `docs/` | researcher（カード・BACKLOG_DATA）、conductor（進捗） |

評価方法をエージェントが変えられると、「評価をゆるめて点数を上げる」ことが起こりえます。
評価を固定してから、手法だけを動かすのが、機械学習でループを回すときの要です。

## 役割

| エージェント | 役割 | モデル |
|---|---|---|
| conductor（メイン） | ループの指揮、採否の記録、git commit | sonnet |
| researcher | 結果と失敗画像を読み、次の仮説を1つ選ぶ（論文検索も可） | opus / high |
| implementer | 仮説どおり手法ファイルを1つ作り、評価を実行する | sonnet / medium |
| reviewer | データ漏れ・仮説との一致を確かめ、誤り画像を**実際に見て**分析する（編集不可） | opus / high |

**採否はモデルが決めません。** `python -m harness.compare` が、ベストとの差を
対応のあるブートストラップで計算し、「差 ≥ 0.005 かつ 良い確率 ≥ 0.9」なら KEEP にします。
少数データでは偶然の差が大きいので、見かけの改善に飛びつかないための仕組みです。

## ループ

```
            ┌────────────── researcher：次の仮説（1つだけ変える）→ docs/experiments/eNNN.md
            ▼
  implementer：methods/eNNN_*.py を作る → smoke で配管確認 → 本番評価（1回限り）
            ▼
  harness.run：5-fold×3 の CV → AUC と信頼区間・クラス別 AUC・未知不良 AUC・誤り画像一覧
            ▼
  reviewer：漏れ・妥当性を確認、errors.jpg を見て傾向を言葉にする → VALID / INVALID
            ▼
  harness.compare：ベストと比べて KEEP / DISCARD（計算で決定）→ git commit → 次へ
停止：目標達成 ／ 20実験 ／ 6回連続で改善なし ／ 異常（BLOCKED）
```

## 守りの仕組み

- **権限**（`.claude/settings.json`）：harness/（harness/local/ を含む）・docs/local/・results/・.claude/ の編集、data/<カテゴリ>/test の読み取り、
  pip での追加インストール、push・reset・rm などを禁止
- **PreToolUse フック**（`.claude/hooks/guard.py`）：コマンドやコードに test データ・最終評価・
  データ置き場の差し替えが含まれていたら拒否。記録ファイルへの書き込みも拒否
- **Stop フック**（`.claude/hooks/check-loop.sh`）：PROGRESS.md が RUNNING の間は終わらせない。
  DONE なら、採用済みの実験・最終レポート・1枚図解があるかを確かめる
- **ハーネス**：test 分割はコード上でもロック。同じ exp_id の再評価を拒否（良い乱数の選び出しを防ぐ）
- **reviewer**：上の仕組みをすり抜ける漏れ（ファイル名を組み立てて test を読む等）をコードを読んで探す

## セットアップ

上から順に進めると、データ用リポジトリの作成からループの開始まで終わります。

### 1. データ用リポジトリを作る

テンプレートを clone して、データごとに別の private リポジトリにします。テンプレートの履歴を引き継ぐので、後からテンプレートの更新を merge できます。

```bash
TEMPLATE=https://github.com/<オーナー>/<テンプレート名>.git   # このテンプレートの URL
NAME=img-loop-<データ名>
git clone -o template $TEMPLATE $NAME                                                     # テンプレートの remote 名を template にする
cd $NAME
gh repo create $NAME --private --source=. --remote=origin --push                         # データ用の origin を作って push する
git remote -v                      # origin がデータ用、template がテンプレートになっていることを確かめる
```

GitHub の "Use this template" と `gh repo create --template` は、履歴を引き継がないので使いません。

### 2. 環境を作る

```bash
python3 -m venv .venv && source .venv/bin/activate     # uv でもよい
pip install -r requirements.txt
python -c "import harness.features as f;print(f.pick_device())"   # mps / cuda / cpu のどれが使われるか

# 本物のデータの前に、合成データで配管を確かめる（任意。初回は DINOv2 の重みをダウンロードする）
python tools/make_dummy_data.py --out data_dummy          # data_dummy/dummy/{train,valid,test}/
HARNESS_DATA_DIR=data_dummy HARNESS_CATEGORY=dummy python -m harness.run methods/e000_knn_ok.py --smoke
```

### 3. データを置く

`data/<カテゴリ>/{train,valid,test}/` または `data/<カテゴリ>/{train,test}/` の下に、`{ok か good, ng1, ...}/` の形で画像を置きます。
カテゴリは複数置いてかまいません。2分割のときは train だけが学習・評価に使われます。`data/` は git に入りません。

train に NG が無い（MVTec AD・AD 2 など）ときは、test の一部を valid に回した別のカテゴリを作ります。
先に `harness/local/config.py` の `DATASET_FORMAT` を設定してから実行します。

```bash
python tools/make_valid.py data/bottle --ratio 0.5 --seed 0   # → data/bottle_split/{train,valid,test}
```

形式の規則で分けます（AD 2 なら validation の良品も train に入れ、`000_<照明>.png` を個体単位で分け、マスク画像を外す）。
分け方は1回で固定します。最終評価の test は元の約半分になります。

### 4. データ固有の設定を書く

1. `harness/local/config.py`：`DATASET_FORMAT` にデータの形式（mvtec_ad / mvtec_ad2 / custom）、`CATEGORY` に使うカテゴリ名を1つ書く
   （手順3で make_valid を使ったなら、できた方のカテゴリ）。フォルダの並びと個体の決め方は、形式ごとに `harness/formats.py` が決める
2. `harness/local/groups.py`：必要なときだけ書く（サブグループに分けて見たいとき、custom で同じ個体の画像が複数あるとき）
3. `docs/local/DATA.md`：【記入】をすべて埋める。「クラスと枚数」には、`python -m harness.check_spec` が表示する「開発データ:」の結果を貼る

### 5. 確かめる（任意。放置して回すなら推奨）

`check_spec` と `audit` は、ループの開始時に conductor も必ず実行し、NG なら `STATUS: BLOCKED` で止まります。
先に実行しておくと、始めた直後に止まるのを防げます。

```bash
python -m harness.run methods/e000_knn_ok.py --smoke   # 本物のデータで、このデバイスで動くか・所要時間はどのくらいか
python -m harness.check_spec                           # 設定と DATA.md の確認。NG なら手順4を直す
python -m harness.audit                                # 近道の監査。背景・明るさ・撮影条件だけで OK/NG が当たりすぎないか（NG ならデータの偏りを確かめる）
```

### 6. ループを始める

```bash
git add -A && git commit -m "データ固有の設定" && git push
claude --agent conductor            # 対話で見ながら（initialPrompt で自動的に始まる）
# 放っておく場合:
# claude --agent conductor --permission-mode acceptEdits -p "実験ループを開始してください" \
#   --output-format stream-json --verbose > loop.log
```

ループ中のエージェントは commit だけを行い、push はしません。終わったら人間が `git push` します。

## 結果の見方

- `results/leaderboard.tsv`：全実験の一覧（失敗・時間切れも残る）。
  `sec_per_image` は1枚あたりの推論時間（秒）、`seconds` は評価全体にかかった時間（秒）
- `results/<exp>/metrics.json`：指標の詳細（クラス別 AUC・未知不良 AUC・サブグループ別 AUC など）。
  `harness.sha256` はハーネスの指紋（`harness/` の *.py のハッシュ。`harness/local/` は除く）で、値が違う実験どうしは評価条件が違う可能性がある。
  `local.sha256` はデータ固有の設定（`harness/local/` の *.py）の指紋。データが違えば当然違うので、同じデータの中で比べる
- `results/<exp>/errors.jpg`：過検出された良品・見逃した不良の一覧
- `docs/experiments/eNNN.md`：仮説・reviewer の所見・採否
- `docs/PROGRESS.md`・`docs/REPORT.md`：進み具合と最終まとめ
- `docs/OVERVIEW.html`：一連の実験のアプローチとコアとなるアイデアの1枚図解（機械学習の基礎を知っている人向け。ブラウザで開く）。
  ループの最後に researcher が `docs/overview_template.html` をもとに作る

## 最終評価（人間が1回だけ）

```bash
python -m harness.final_test e00x     # e00xは実験番号。開発データ全体（train+valid、2分割なら train）で学習し、test で評価
```
何度も実行して良い結果を選ぶと、test も「見たデータ」になります。選ぶ実験は REPORT.md を読んで決めてください。

## 調整するとよい所

データごとに書く所（どちらも `local/` という名前のフォルダ。テンプレートは雛形だけを持つ）

- `harness/local/config.py`：データの形式（`DATASET_FORMAT`）・使うカテゴリ（`CATEGORY`）・時間予算・
  1枚あたりの推論時間の上限（`MAX_SEC_PER_IMAGE`）・近道の監査の上限（`AUDIT_MAX_AUC`）
- `docs/local/DATA.md`：【記入】欄（データの説明・構造、目標値、実験数の上限、時間予算、優先したい候補）
- `harness/local/groups.py`：サブグループ（実写／合成・撮影時期など）の切り分けと、custom のときの個体の決め方

評価の調整（テンプレート側で変える。データ用リポジトリで変えると、テンプレートの更新と衝突しやすい）

- `harness/splits.py`：fold 数・繰り返し回数（NG が極端に少ないときは fold 数を減らす）
- `harness/compare.py`：KEEP の基準（AUC がほぼ 1.0 に張り付いたら、主指標を fpr_at_tpr95 に変える）
- `docs/BACKLOG.md`：試したい手法の候補（汎用）

## テンプレートとデータ用リポジトリ

このリポジトリは汎用のテンプレートです。データごとに別のリポジトリを作り（「セットアップ」の手順1）、テンプレートとの差分だけを持たせます。
ファイルごとに持ち主を決めてあり、データ用リポジトリではテンプレートの持ち物を書き換えません。

| 持ち主 | ファイル | データ用リポジトリで |
|---|---|---|
| テンプレート | `harness/`（`harness/local/` を除く）・`.claude/`・`docs/SPEC.md`・`docs/BACKLOG.md`・`docs/overview_template.html`・`methods/e000`, `e001`・`tools/`・README など | 書き換えない（改善はテンプレートで行い merge で取り込む） |
| データ（人間） | `harness/local/`・`docs/local/`（雛形はテンプレートにあるが、その後は触らない） | 自由に書く |
| データ（ループ） | `methods/e002` 以降・`results/`・`docs/experiments/`・`docs/BACKLOG_DATA.md`・`docs/PROGRESS.md`・`docs/REPORT.md`・`docs/OVERVIEW.html` | ループが書く（テンプレートには無い） |

`local/` という名前のフォルダは「人間が書くデータ固有の設定で、エージェントは読むだけ」という意味でそろえています。
ループが書くデータ固有のもの（実験カード・進捗など）は `local/` の外に置きます。

### テンプレートの変更を、作成済みのデータ用リポジトリに取り込む

上の持ち主の分け方を守っていれば、ほとんど衝突せずに merge できます。データ用リポジトリで実行します。

```bash
git fetch template && git merge template/main && git push
```

- 取り込むのは実験の区切りにし、取り込んだことを PROGRESS.md に記録する。`harness/`（`harness/local/` を除く）が変わると
  ハーネスの指紋（`harness.sha256`）も変わり、それより前の結果とは評価条件が違う可能性がある
- テンプレート側で `local/` の雛形を変えると、ここで衝突しやすい。テンプレートを直すときは、雛形の変更を最小限にする

<details>
<summary><code>gh repo create --template</code> などで作った、履歴がつながっていないリポジトリの場合</summary>

そのままでは merge が `refusing to merge unrelated histories` で止まります。最初に1回だけ、元になったテンプレートのコミットと履歴をつなぎます。

```bash
git remote add template https://github.com/<オーナー>/<テンプレート名>.git   # 元になったテンプレートの URL
git fetch template
T=$(git rev-parse "$(git rev-list --max-parents=0 HEAD)^{tree}")
BASE=$(git log template/main --format='%H %T' | awk -v t=$T '$2==t{print $1; exit}')
echo "BASE=$BASE"                  # 空なら、一致するコミットが無いのでここで止める
git merge -s ours --allow-unrelated-histories $BASE -m "テンプレートの履歴をつなぐ"
```

`-s ours` は、中身を変えずに「取り込み済み」と記録します。`$BASE` の代わりに `template/main` を指定すると、
まだ入っていない更新まで取り込み済みの扱いになり、以後も入ってきません。

</details>
