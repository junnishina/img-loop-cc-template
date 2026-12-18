"""人間が設定する値（データ固有）。ハーネスが読む。ループ中のエージェントは編集できない。"""

# データの形式。"mvtec_ad" / "mvtec_ad2" / "custom" のどれか。
# フォルダの並びと個体の決め方は、形式ごとに harness/formats.py で決まっている（人間は名前を選ぶだけ）。
# custom のときだけ、同じ個体の画像が複数あれば harness/local/groups.py の group() を書く。
DATASET_FORMAT = "custom"

# 使うデータのカテゴリ。data/<CATEGORY>/<split>/<class>/ の画像を読む。
# ループを始める前に人間が1つだけ設定し、ループ中は変えない。
# 環境変数 HARNESS_CATEGORY で上書きできる（人間専用。フックでエージェントには禁止）。
CATEGORY = ""

# 1実験の時間予算（分）。docs/local/DATA.md の「1実験の時間予算」と同じ値にする（check_spec で照合する）。
TIME_BUDGET_MIN = 60

# 1枚あたりの推論時間の上限（秒）。超えた実験は status が too_slow になる。None なら上限なし。
# docs/local/DATA.md の「1枚あたりの推論時間の上限」と同じ値にする（check_spec で照合する）。
MAX_SEC_PER_IMAGE = None

# 近道の監査（python -m harness.audit）の上限。中身と関係ない手がかりの AUC がこれを超えたら NG。
AUDIT_MAX_AUC = 0.65
