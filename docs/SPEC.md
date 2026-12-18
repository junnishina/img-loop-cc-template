# SPEC: 少数データの画像良否判別（OK / NG の2クラス）

> このファイルは汎用の仕様（テンプレートの持ち物）。データ固有の値は **`docs/local/DATA.md`** に書く。
> 両方を読んで1つの仕様として扱う。食い違うときは `docs/local/DATA.md` を優先する。

## 目的
良品（ok または good）と不良品（ng1, ng2, …）を見分けるスコアを出すモデルを作る。
次の難しさに強い学習方法を、実験を重ねて見つける。

1. **データが少ない**：特に NG は1クラスあたり数枚〜数十枚
2. **良品のばらつき・多峰性**：良品の見た目がいくつかのグループに分かれ、平均像から遠い良品がある
3. このデータ固有の難しさ：`docs/local/DATA.md` を参照

あわせて、**学習に無い種類の不良（未知の不良）** にもなるべく反応することを重視する。

## データ
`data/<カテゴリ>/<分割>/<クラス>/` の画像。フォルダ名がクラス名で、良品は `ok` または `good`、それ以外はすべて NG。
使うカテゴリは `harness/local/config.py` の `CATEGORY` で1つだけ指定する（人間が設定し、ループ中は変えない）。
対象物・クラス・データの構造は `docs/local/DATA.md` に書く。

分割は次の2通りがある（ハーネスが自動で判別する）。

| データの形 | 学習・評価に使う「開発データ」 |
|---|---|
| 3分割 `data/<カテゴリ>/{train,valid,test}/` | train + valid |
| 2分割 `data/<カテゴリ>/{train,test}/` | **train のみ** |

- **test は最終評価用で、人間が最後に1回だけ使う**（フックで機械的に禁止している）
- 開発データに良品と不良の両方が無いと、ループ中に AUC を測れないため、ハーネスはエラーで止まる
  - train に NG が無いデータ（MVTec AD など）は、ループの前に人間が `tools/make_valid.py` で
    test の一部を valid に回した3分割のデータを別のカテゴリとして作る（分け方は1回で固定し、DATA.md に記録する）

## 評価（harness/ が行う。エージェントは変更できない）
- 方式：開発データを NG の種類で層化した 5-fold CV × 3回。全画像の out-of-fold スコアで評価する
  - 同じ個体・同じ撮影の画像（照明違いなど）が複数あるデータでは、同じ個体を学習と検証に分けない
    （`metrics.json` の `protocol.n_groups` に個体数を記録）。信頼区間（`auc_ci95`）と compare の判定も
    個体単位のブートストラップになる（`ci_unit: "group"`）。`tools/make_valid.py` も同じ規則で valid と test を分ける
  - 個体の決め方は、`harness/local/config.py` の `DATASET_FORMAT` で選んだ形式ごとに `harness/formats.py` が決める
    （mvtec_ad：1枚ずつ／mvtec_ad2：000_<照明>.png → 個体 000）。custom のときは `harness/local/groups.py` の `group()`
- 主指標：**ROC-AUC**（OK vs NG 全体）と、その 95% 信頼区間の下限 `auc_lo`
- 補助指標：
  - `worst_ng_class_auc`：OK vs 各 NG クラスの AUC の最小値（苦手な不良が無いか）
  - `unseen_ng_auc`：NG クラスを1つ学習から外したときの、そのクラスの AUC（未知の不良への強さ）。
    NG クラスが1つしか無いデータでは、NG を使う手法については空欄（`unseen_skipped` に理由を記録）
  - `tpr_at_fpr05`：過検出を 5% に抑えたときの不良検出率
  - `fpr_at_tpr95`：不良を 95% 検出するときの過検出率
  - `pr_auc`、`holdout_auc`（元の train→valid での参考値。2分割のデータと、train に NG が無いデータでは空欄）
  - `auc_per_group`：サブグループ（実写／合成・撮影時期など。`harness/local/groups.py` で定義）ごとの「全良品 対 そのグループの NG」の AUC
- 報告には、全体の AUC に加えて「近道の影響が小さい指標」（例: 実写のみ、または時期をそろえた AUC）を併記する
- 採否：`python -m harness.compare` が、ベストとの対応のあるブートストラップで決める
  （AUC の差 ≥ 0.005 かつ「良い」確率 ≥ 0.9 で KEEP）。status が ok でない実験は比べない（INVALID 扱い）
- 推論時間：本番のあと、fold 0 で学習したモデルで最大 50 枚を1枚ずつ score し、`metrics.json` の
  `timing.sec_per_image`（中央値、秒）と leaderboard の `sec_per_image` 列に記録する（測れなかった実験は空欄）。手法のキャッシュが効かないよう、画像は一時フォルダに複製して渡す。
  `harness/local/config.py` の `MAX_SEC_PER_IMAGE` を超えたら status が `too_slow` になる
- 近道の監査（ループ開始時に1回）：`python -m harness.audit` が、中身と関係ない手がかり
  （撮影条件の tags・背景の画素の統計・画像全体の明るさ）だけで OK/NG がどのくらい当たるかを CV の AUC で測る。
  どれかが `AUDIT_MAX_AUC`（既定 0.65）を超えたら NG で止まる（人間がデータの偏りを確かめる）

## 実行環境
- マシン・デバイスは `docs/local/DATA.md` の値に従う。デバイスは `ctx.device`（MPS → CUDA → CPU の順に自動で選ぶ）を使い、
  特定のバックエンドでしか動かないコードは書かない
- 1実験の時間予算：`docs/local/DATA.md` の値（超えると timeout として記録される）
- 使えるライブラリ：requirements.txt のもの（torch, torchvision, timm, scikit-learn, numpy, scipy, pillow）
- 事前学習済みの重み（timm / Hugging Face）のダウンロードは可

## 停止条件
目標・実験数の上限・頭打ちの回数は `docs/local/DATA.md` の値に従う。

- 目標達成：ベストの `auc_lo` と `worst_ng_class_auc` が目標以上
- 予算切れ：実験数が上限に達した
- 頭打ち：KEEP の出ない実験が決めた回数だけ続いた
- 異常：INVALID が2回続いた、評価が実行できない、仕様に疑問がある → BLOCKED
- 時間予算・データ・評価の前提を人間が変えたときは、頭打ちのカウントを0に戻す（変更を PROGRESS.md に記録する）

## ルール
- 1実験で変えるのは1つだけ。手法は `methods/eNNN_<名前>.py` の新しいファイルとして作る（上書きしない）
- 同じ exp_id で評価をやり直さない（ハーネスが拒否する）
- 手法の約束は `harness/api.py` を参照
- `docs/SPEC.md` と `docs/BACKLOG.md` はテンプレートの持ち物なので、データ用リポジトリでは書き換えない
