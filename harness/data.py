"""データの列挙。data/<category>/<split>/<class>/*.png を読む。

- カテゴリは harness/local/config.py の CATEGORY で1つだけ選ぶ（環境変数 HARNESS_CATEGORY で上書き可。人間専用）
- 分割は2通りに対応する
    3分割: data/<category>/{train,valid,test}/  → 開発データ = train + valid
    2分割: data/<category>/{train,test}/        → 開発データ = train のみ
- 良品のクラス名は "ok" または "good"（OK_CLASSES）。それ以外のフォルダはすべて NG

このファイルはハーネス（固定部分）であり、ループ中のエージェントは編集できない。
test 分割は「最終評価（人間が実行）」以外では読めないようにロックしている。
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .local.config import CATEGORY as _CONFIG_CATEGORY

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("HARNESS_DATA_DIR", ROOT / "data"))
CATEGORY = os.environ.get("HARNESS_CATEGORY", _CONFIG_CATEGORY).strip()
OK_CLASSES = ("ok", "good")   # 良品とみなすフォルダ名（大文字小文字は区別しない）
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEV_SPLITS = ("train", "valid")


def categories() -> list[str]:
    """data/ の下にあるカテゴリ名の一覧。"""
    if not DATA_ROOT.is_dir():
        return []
    return sorted(p.name for p in DATA_ROOT.iterdir() if p.is_dir() and not p.name.startswith("."))


def category_dir() -> Path:
    """選んだカテゴリのフォルダ（data/<category>）。未設定・存在しないときはエラーで止める。"""
    if not CATEGORY:
        raise ValueError(
            "カテゴリが未設定です。harness/local/config.py の CATEGORY に、"
            f"{DATA_ROOT} の下のフォルダ名（{', '.join(categories()) or 'なし'}）のどれかを書いてください。"
        )
    d = DATA_ROOT / CATEGORY
    if not d.is_dir():
        raise FileNotFoundError(f"{d} がありません（あるカテゴリ: {', '.join(categories()) or 'なし'}）")
    return d


def is_ok_class(cls: str) -> bool:
    return cls.lower() in OK_CLASSES


@dataclass(frozen=True)
class Item:
    path: str   # 画像の絶対パス
    cls: str    # "ok" / "good", "ng1", "ng2", ...
    split: str  # "train" / "valid" / "test"

    @property
    def label(self) -> int:
        """0 = OK（良品）, 1 = NG（不良）"""
        return 0 if is_ok_class(self.cls) else 1


def has_split(split: str) -> bool:
    return (category_dir() / split).is_dir()


def list_items(split: str) -> list[Item]:
    if split not in DEV_SPLITS and os.environ.get("HARNESS_FINAL") != "1":
        raise PermissionError(
            "test 分割はロックされています。最終評価は人間が harness.final_test で実行します。"
        )
    d = category_dir() / split
    if not d.is_dir():
        raise FileNotFoundError(f"{d} がありません")
    items: list[Item] = []
    for cdir in sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(cdir.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                items.append(Item(str(f.resolve()), cdir.name, split))
    if not items:
        raise FileNotFoundError(f"{d} に画像がありません")
    return items


def dev_splits() -> list[str]:
    """開発データに使う分割。valid が無い（2分割の）ときは train だけ。"""
    if not has_split("train"):
        raise FileNotFoundError(f"{category_dir() / 'train'} がありません")
    return [s for s in DEV_SPLITS if has_split(s)]


def dev_items() -> list[Item]:
    """開発用データ（3分割なら train + valid、2分割なら train）。ループ中の評価はすべてこれで行う。"""
    items = [it for s in dev_splits() for it in list_items(s)]
    labels = {it.label for it in items}
    if labels != {0, 1}:
        missing = "良品（ok / good）" if 0 not in labels else "不良（ok / good 以外のフォルダ）"
        hint = ("train に NG が無いデータ（MVTec AD など）は、人間が tools/make_valid.py で "
                "test の一部を valid に回した3分割のデータを作ってください。" if 1 not in labels else "")
        raise ValueError(
            f"開発データ（{CATEGORY}: {'+'.join(dev_splits())}）に{missing}がありません。"
            "OK と NG の両方が無いと、ループ中に AUC を測れません。" + hint
        )
    return items


def ng_classes(items: list[Item]) -> list[str]:
    return sorted({it.cls for it in items if it.label == 1})


def summarize(items: list[Item]) -> dict[str, int]:
    return dict(sorted(Counter(it.cls for it in items).items()))
