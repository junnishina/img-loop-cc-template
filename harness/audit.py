"""近道の監査。ループ開始時に1回、人間か conductor が実行する: python -m harness.audit

画像の中身（欠陥）と関係ない手がかりだけで、OK / NG がどのくらい当たってしまうかを測る。
当たりすぎるなら、手法は欠陥ではなくその手がかりを覚える恐れがある（データの偏り・漏れ）。

測る手がかり（それぞれ開発データの CV で、ロジスティック回帰の out-of-fold AUC を出す）
- tags        ：撮影条件など（harness/local/groups.py の tags()）だけ。tags が空なら省く
- background  ：背景の画素の統計（最小値・平均・背景から外れた画素の割合）だけ。
                背景の領域は評価の側で決める：train の良品の平均画像のうち、画像の縁の明るさに近く、
                良品の間でばらつきの小さい画素で、画像の縁につながっている部分。
                背景が狭すぎる（2% 未満）とき、平均画像に背景とはっきり違う対象物の領域が無い（10% 未満。
                テクスチャのように対象物と背景を分けられない）ときは省く
- brightness  ：画像全体の明るさの平均と分散だけ

どれかの AUC が上限（harness/local/config.py の AUDIT_MAX_AUC。既定 0.65）を超えたら NG を出し、終了コード 1 で止まる。
結果は results/audit.json、背景の領域は results/audit_background.png に保存する（人間が確かめる用）。
test データは読まない。
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics as M
from . import splits
from .data import CATEGORY, ROOT, Item, dev_items, summarize
from .local import config
from .local import groups as local_groups

SIZE = 128              # 監査用に縮める大きさ（手がかりは大域的な統計なので小さくてよい）
BG_TOL = 0.10           # 背景とみなす：平均画像が縁の明るさから 0.10 以内
BG_STD = 0.10           # 背景とみなす：良品の間の標準偏差が 0.10 未満
BG_MIN_FRAC = 0.02      # 背景が画像の 2% 未満なら、背景の手がかりは測らない
OBJ_DIFF = 0.20         # 平均画像が背景の明るさから 0.20 以上違う画素を「対象物」とみなす
OBJ_MIN_FRAC = 0.10     # 対象物が画像の 10% 未満なら、対象物と背景を分けられない（テクスチャなど）ので測らない
DEVIATE = 0.20          # 背景から 0.20 以上外れた画素を「外れた画素」と数える
DEFAULT_MAX_AUC = 0.65


def max_auc() -> float:
    return float(getattr(config, "AUDIT_MAX_AUC", DEFAULT_MAX_AUC))


def load_gray(items: list[Item]) -> np.ndarray:
    return np.stack([
        np.asarray(Image.open(it.path).convert("L").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
        for it in items
    ])


def background_mask(imgs: np.ndarray, items: list[Item]) -> tuple[np.ndarray, float, float]:
    """train の良品（無ければ開発データの良品）の平均画像から背景の領域を決める。"""
    ok = [i for i, it in enumerate(items) if it.label == 0 and it.split == "train"] or \
         [i for i, it in enumerate(items) if it.label == 0]
    mean, std = imgs[ok].mean(0), imgs[ok].std(0)
    border = np.r_[mean[0], mean[-1], mean[:, 0], mean[:, -1]]
    level = float(np.median(border))
    cand = (np.abs(mean - level) < BG_TOL) & (std < BG_STD)
    lab, _ = ndimage.label(cand)
    edge = set(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]].tolist()) - {0}
    obj = float((np.abs(mean - level) > OBJ_DIFF).mean())
    return np.isin(lab, list(edge)), level, obj


def cv_auc(X: np.ndarray, y: np.ndarray, items: list[Item]) -> float:
    """splits.folds（個体単位の分割を含む）でロジスティック回帰の out-of-fold AUC を出す。"""
    S = np.full((splits.N_REPEATS, len(y)), np.nan)
    for r, _, tr, va in splits.folds(items):
        if len(set(y[tr])) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(X[tr], y[tr])
        S[r, va] = clf.predict_proba(X[va])[:, 1]
    return M.mean_over_repeats(M.auc, y, S)


def with_squares(X: np.ndarray) -> np.ndarray:
    """明るすぎても暗すぎても NG、のような U 字の関係も拾えるように2乗を足す。"""
    return np.c_[X, X ** 2]


def tag_features(items: list[Item]) -> np.ndarray | None:
    tags = [local_groups.tags(it.path) for it in items]
    cols = sorted({(k, v) for t in tags for k, v in t.items()})
    if not cols:
        return None
    return np.array([[1.0 if t.get(k) == v else 0.0 for k, v in cols] for t in tags])


def audit() -> dict:
    items = dev_items()
    y = np.array([it.label for it in items])
    imgs = load_gray(items)
    flat = imgs.reshape(len(items), -1)
    mask, level, obj = background_mask(imgs, items)
    frac = float(mask.mean())

    checks: dict[str, dict] = {}
    X = tag_features(items)
    checks["tags"] = {"auc": cv_auc(X, y, items)} if X is not None else {"skipped": "tags() が空のため省略"}

    if frac >= BG_MIN_FRAC and obj >= OBJ_MIN_FRAC:
        bg = flat[:, mask.ravel()]
        Xb = np.c_[bg.min(1), bg.mean(1), (np.abs(bg - level) > DEVIATE).mean(1)]
        checks["background"] = {"auc": cv_auc(with_squares(Xb), y, items), "area": round(frac, 3),
                                "object_area": round(obj, 3), "level": round(level, 3)}
    else:
        why = (f"背景の領域が狭すぎる（{frac:.1%}）" if frac < BG_MIN_FRAC
               else f"対象物と背景を分けられない（対象物 {obj:.1%}）")
        checks["background"] = {"skipped": f"{why}ため省略", "area": round(frac, 3), "object_area": round(obj, 3)}

    Xg = np.c_[flat.mean(1), flat.var(1)]
    checks["brightness"] = {"auc": cv_auc(with_squares(Xg), y, items)}

    limit = max_auc()
    over = [k for k, v in checks.items() if "auc" in v and v["auc"] > limit]
    RES = ROOT / "results"
    RES.mkdir(exist_ok=True)
    Image.fromarray((mask * 255).astype(np.uint8)).resize((256, 256)).save(RES / "audit_background.png")
    from .run import fingerprint
    out = {"category": CATEGORY, "data": summarize(items), "max_auc": limit, "checks": checks,
           "status": "ng" if over else "ok", "over": over,
           "harness": fingerprint("harness", exclude=("local",)), "local": fingerprint("harness/local")}
    (RES / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def main() -> int:
    out = audit()
    for k, v in out["checks"].items():
        print(f"{k:11s}: " + (f"AUC={v['auc']:.3f}" if "auc" in v else v["skipped"]))
    if out["over"]:
        print(f"NG: 中身と関係ない手がかりで当たりすぎます（上限 {out['max_auc']}）: {', '.join(out['over'])}。"
              "データの偏りを人間が確かめてください（results/audit.json, results/audit_background.png）")
        return 1
    print(f"OK: 近道の監査に通りました（上限 {out['max_auc']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
