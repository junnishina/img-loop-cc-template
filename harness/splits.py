"""開発データ（3分割なら train+valid、2分割なら train）を、層化した繰り返し K-fold に分ける。

少数データでは、1回の train→valid 評価はぶれが大きい。
そこで開発データ全体で K-fold を R 回繰り返し、すべての画像に
「自分を学習に使っていないモデル」のスコア（out-of-fold スコア）を付ける。
分割は seed で固定しているので、どの実験も同じ分割で比べられる。

同じ個体の画像が複数あるデータでは、harness/formats.py の group()（形式ごとの規則。custom なら
harness/local/groups.py の group()）が返す単位で分け、
同じ個体が学習と検証に分かれないようにする（StratifiedGroupKFold）。
group() が画像ごとに別の値を返すとき（既定）は、従来どおりの分割になる。
"""
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

from .data import Item
from . import formats

N_SPLITS = 5
N_REPEATS = 3
SEED = 20261111


def strata(items: list[Item], n_splits: int) -> list[str]:
    """細かいクラス（ok or good / ng1 / ng2…）で層化する。件数の少ない NG クラスはまとめる。"""
    cnt = Counter(it.cls for it in items)
    return [it.cls if cnt[it.cls] >= n_splits else "ng_rare" for it in items]


def group_ids(items: list[Item]) -> list[str]:
    """CV で分けてはいけない単位。1つのグループに良品と NG が混ざっていたらエラーで止める。"""
    g = [formats.group(it.path) for it in items]
    labels: dict[str, set[int]] = {}
    for gi, it in zip(g, items):
        labels.setdefault(gi, set()).add(it.label)
    mixed = [gi for gi, ls in labels.items() if len(ls) > 1]
    if mixed:
        raise ValueError(f"個体の決め方（group()）が良品と NG を同じグループにしています（例: {mixed[:3]}）。親フォルダの名前を含めてください")
    return g


def folds(items: list[Item], n_splits: int = N_SPLITS, n_repeats: int = N_REPEATS, seed: int = SEED):
    """(repeat, fold, train_idx, val_idx) を順に返す。"""
    y = strata(items, n_splits)
    g = group_ids(items)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(set(g)) == len(g):   # グループなし：従来どおり
            rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
            for k, (tr, va) in enumerate(rskf.split(np.zeros(len(y)), y)):
                yield k // n_splits, k % n_splits, tr, va
            return
        for r in range(n_repeats):
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
            for f, (tr, va) in enumerate(sgkf.split(np.zeros(len(y)), y, g)):
                yield r, f, tr, va
