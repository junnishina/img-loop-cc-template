"""画像パスからサブグループと、CV で分けてはいけない単位（個体など）を返す。データ固有なので人間が書く。

tags(path)：run.py はこの結果から「全良品 対 そのグループの NG」の AUC を軸ごとに集計し、
metrics.json の cv.auc_per_group に記録する。空の辞書を返すと集計しない。
「2021〜24 年実写」のような組合せは、軸として1つ足す。

group(path)：**DATASET_FORMAT が custom のときだけ使う**（mvtec_ad・mvtec_ad2 は harness/formats.py が決める）。
同じ値を返す画像は、CV で必ず同じ fold に入り、tools/make_valid.py でも valid と test に分かれない。
同じ個体・同じ撮影から複数の画像（照明違いなど）があるデータでは、個体の ID を返す。
よくある規則は harness/group_rules.py にある（per_image：1枚ずつ／by_name_prefix：000_xxx.png → 000）。
"""
from pathlib import Path

from ..group_rules import by_name_prefix, per_image  # noqa: F401


def tags(path: str) -> dict[str, str]:
    name = Path(path).name
    return {}   # 例: {"source": "synthetic" if "<目印>" in name else "real", "year": <ファイル名から抽出>}


def group(path: str) -> str:
    return per_image(path)   # 同じ個体の画像が複数あるなら by_name_prefix(path)
