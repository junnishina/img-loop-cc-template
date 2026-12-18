"""評価指標。スコアは「大きいほど NG らしい」と約束する。

S は形状 (R, N) の配列（R = CV の繰り返し回数、N = 画像数）。
指標は繰り返しごとに計算して平均する。信頼区間はブートストラップで出す。
groups（harness/local/groups.py の group() の値）を渡すと、個体単位で引き直す（同じ個体の画像は一緒に選ぶ）。
同じ個体の画像（照明違いなど）は独立ではないので、画像単位で引き直すと信頼区間が狭く出すぎる。
groups が無い・画像ごとに別の値のときは、従来どおり画像単位で引き直す。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

FPR_TARGET = 0.05   # 良品を NG と誤判定してよい割合（過検出率）の目安
TPR_TARGET = 0.95   # 不良を見逃さず検出したい割合の目安


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC（Mann-Whitney の U 統計量で計算。同点は平均順位）。"""
    y = np.asarray(y)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _roc(y: np.ndarray, s: np.ndarray):
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps / max(fps[-1], 1)]
    return fpr, tpr


def tpr_at_fpr(y, s, target: float = FPR_TARGET) -> float:
    """過検出率を target 以下に抑えたとき、不良を何割検出できるか（高いほど良い）。"""
    fpr, tpr = _roc(np.asarray(y), np.asarray(s))
    return float(tpr[fpr <= target + 1e-12].max())


def fpr_at_tpr(y, s, target: float = TPR_TARGET) -> float:
    """不良を target 以上検出するとき、良品を何割過検出するか（低いほど良い）。"""
    fpr, tpr = _roc(np.asarray(y), np.asarray(s))
    return float(fpr[tpr >= target - 1e-12].min())


def average_precision(y, s) -> float:
    """PR-AUC（Average Precision）。NG が少ないときの性能を見る。"""
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    n_pos = y.sum()
    if n_pos == 0:
        return float("nan")
    hits = np.cumsum(y)
    prec = hits / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / n_pos)


METRICS = {
    "auc": (auc, +1),
    "pr_auc": (average_precision, +1),
    "tpr_at_fpr05": (tpr_at_fpr, +1),
    "fpr_at_tpr95": (fpr_at_tpr, -1),  # -1 = 低いほど良い
}


def mean_over_repeats(fn, y, S, idx=None) -> float:
    vals = []
    for s in S:
        yy, ss = (y, s) if idx is None else (y[idx], s[idx])
        keep = ~np.isnan(ss)
        vals.append(fn(yy[keep], ss[keep]))
    return float(np.nanmean(vals))


def stratified_bootstrap_indices(y, n_boot: int, seed: int, groups=None):
    """良品と NG を別々に引き直す（層化）。groups があれば、個体を単位に引き直す。
    1つの個体に良品と NG が混ざらないことは splits.group_ids が確かめている。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if groups is None or len(set(groups)) == len(y):
        for _ in range(n_boot):
            yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        return
    g = np.asarray(groups)
    members = {k: np.where(g == k)[0] for k in np.unique(g)}
    gpos = sorted({g[i] for i in pos})
    gneg = sorted({g[i] for i in neg})
    for _ in range(n_boot):
        picked = list(rng.choice(gpos, len(gpos))) + list(rng.choice(gneg, len(gneg)))
        yield np.concatenate([members[k] for k in picked])


def summarize(y, S, classes, n_boot: int = 1000, seed: int = 0, groups=None) -> dict:
    """主要指標・95%信頼区間・NG クラス別 AUC をまとめる。groups があれば信頼区間を個体単位で出す。"""
    y = np.asarray(y)
    classes = np.asarray(classes)
    out: dict = {name: mean_over_repeats(fn, y, S) for name, (fn, _) in METRICS.items()}
    boots = [mean_over_repeats(auc, y, S, idx) for idx in stratified_bootstrap_indices(y, n_boot, seed, groups)]
    out["auc_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    per_cls = {}
    for c in sorted(set(classes[y == 1])):
        idx = np.where((y == 0) | (classes == c))[0]
        per_cls[c] = mean_over_repeats(auc, y, S, idx)
    out["auc_per_ng_class"] = per_cls
    out["worst_ng_class_auc"] = float(min(per_cls.values())) if per_cls else float("nan")
    out["n"] = {"ok": int((y == 0).sum()), "ng": int((y == 1).sum())}
    if groups is not None and len(set(groups)) < len(y):
        g = np.asarray(groups)
        out["n_groups"] = {"ok": len(set(g[y == 0])), "ng": len(set(g[y == 1]))}
    out["ci_unit"] = "group" if "n_groups" in out else "image"
    return out


def paired_bootstrap(y, S_a, S_b, metric: str = "auc", n_boot: int = 2000, seed: int = 0, groups=None) -> dict:
    """同じ画像・同じ分割で得た2つの実験のスコアを比べる。
    delta > 0 なら A が B より良い（指標の向きは自動で揃える）。groups があれば個体単位で引き直す。"""
    fn, sign = METRICS[metric]
    y = np.asarray(y)
    base = sign * (mean_over_repeats(fn, y, S_a) - mean_over_repeats(fn, y, S_b))
    deltas = np.array([
        sign * (mean_over_repeats(fn, y, S_a, idx) - mean_over_repeats(fn, y, S_b, idx))
        for idx in stratified_bootstrap_indices(y, n_boot, seed, groups)
    ])
    return {
        "metric": metric,
        "delta": float(base),
        "delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_better": float((deltas > 0).mean()),
        "ci_unit": "image" if groups is None or len(set(groups)) == len(y) else "group",
    }
