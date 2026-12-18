"""データの形式ごとの規則（テンプレートが集中管理する）。harness/local/config.py の DATASET_FORMAT で選ぶ。

人間は形式の名前を1つ選ぶだけでよい。フォルダの並び（tools/make_valid.py が使う）と、
個体の決め方（CV・信頼区間・make_valid が使う group()）は、ここで形式ごとに決まる。

    mvtec_ad  ：MVTec AD。train/good、test/<不良の種類>。1枚ずつ独立
    mvtec_ad2 ：MVTec AD 2。train/good・validation/good、test_public/{good,bad}。
                000_<照明>.png のように同じ個体を複数の照明で撮っているので、個体単位で分ける
    custom    ：その他のデータ。フォルダは train/test（3分割ならそのまま使う）、
                個体の決め方は harness/local/groups.py の group() を人間が書く

形式を足すときは FORMATS に1行足す（個体の決め方の部品は harness/group_rules.py）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import group_rules
from .local import config
from .local import groups as local_groups


@dataclass(frozen=True)
class Format:
    train_dirs: tuple[str, ...] = ("train",)      # make_valid が train にまとめる元の分割
    final_dir: str = "test"                       # make_valid が valid と test に分ける元の分割
    exclude: tuple[str, ...] = ()                 # クラスとして扱わないフォルダ（マスク画像など）
    group: Callable[[str], str] | None = None     # 個体の決め方。None なら harness/local/groups.py の group()


FORMATS: dict[str, Format] = {
    "mvtec_ad": Format(exclude=("ground_truth",), group=group_rules.per_image),
    "mvtec_ad2": Format(train_dirs=("train", "validation"), final_dir="test_public",
                        exclude=("ground_truth",), group=group_rules.by_name_prefix),
    "custom": Format(),
}
DEFAULT = "custom"


def name() -> str:
    """選ばれている形式の名前。DATASET_FORMAT が無い古い config.py では custom。"""
    n = getattr(config, "DATASET_FORMAT", DEFAULT) or DEFAULT
    if n not in FORMATS:
        raise ValueError(f"harness/local/config.py の DATASET_FORMAT={n!r} は不明です（{', '.join(FORMATS)} のどれか）")
    return n


def current(fmt: str | None = None) -> Format:
    return FORMATS[fmt or name()]


def group(path: str, fmt: str | None = None) -> str:
    """CV で分けてはいけない単位（個体 ID）。"""
    f = current(fmt)
    return str((f.group or local_groups.group)(path))
