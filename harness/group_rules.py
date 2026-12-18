"""個体 ID の決め方の部品。harness/local/groups.py の group() から呼ぶ（正規表現を書かなくて済むように）。

どの関数も、分割・クラスのフォルダ名を ID に含める（000 が good と bad、train と valid で別の個体を指すことが多いため）。
"""
from pathlib import Path


def per_image(path: str) -> str:
    """画像1枚ずつ（グループなし）。既定。"""
    return path


def by_name_prefix(path: str, sep: str = "_") -> str:
    """ファイル名の最初の sep より前を個体 ID にする。000_<照明>.png → <分割>/<クラス>/000"""
    p = Path(path)
    return f"{p.parent.parent.name}/{p.parent.name}/{p.name.split(sep)[0]}"
