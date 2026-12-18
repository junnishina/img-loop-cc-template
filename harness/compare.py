"""2つの実験を同じ画像・同じ分割の上で比べ、採用（KEEP）か不採用（DISCARD）かを決める。

    python -m harness.compare e005            # 現在のベスト（results/best.json）と比べる
    python -m harness.compare e005 e002       # 指定した実験と比べる
    python -m harness.compare e005 --promote  # KEEP ならベストを更新する

判定はモデルではなく、この計算だけで決める（ループの採否をぶれさせないため）。
KEEP の条件: 差が MIN_DELTA 以上 かつ ブートストラップで「良い」確率が MIN_P_BETTER 以上
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np

from . import metrics as M
from .data import ROOT

RESULTS = ROOT / "results"
BEST = RESULTS / "best.json"
PRIMARY_METRIC = "auc"
MIN_DELTA = {"auc": 0.005, "pr_auc": 0.01, "tpr_at_fpr05": 0.02, "fpr_at_tpr95": 0.02}
MIN_P_BETTER = 0.90


def load(exp_id: str):
    m = json.loads((RESULTS / exp_id / "metrics.json").read_text())
    if m.get("status") != "ok":
        raise SystemExit(f"{exp_id} は status={m.get('status')} のため比較できません")
    z = np.load(RESULTS / exp_id / "oof.npz", allow_pickle=False)
    return m, z


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("baseline", nargs="?")
    ap.add_argument("--metric", default=PRIMARY_METRIC, choices=list(M.METRICS))
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args(argv)

    best = json.loads(BEST.read_text()) if BEST.exists() else None
    base_id = args.baseline or (best or {}).get("exp_id")
    _, za = load(args.exp)

    if base_id is None:
        out = {"exp": args.exp, "baseline": None, "verdict": "KEEP", "reason": "最初の有効な実験"}
    else:
        _, zb = load(base_id)
        if not np.array_equal(za["paths"], zb["paths"]) or za["S"].shape != zb["S"].shape:
            raise SystemExit("2つの実験の画像集合または分割が違うため比較できません（データが変わった可能性）")
        # 個体（groups）は oof.npz に記録されている。古い実験には無いので、ある方を使う
        ga = za["groups"] if "groups" in za.files else None
        gb = zb["groups"] if "groups" in zb.files else None
        if ga is not None and gb is not None and not np.array_equal(ga, gb):
            raise SystemExit("2つの実験の個体の分け方（group()）が違うため比較できません")
        r = M.paired_bootstrap(za["y"], za["S"], zb["S"], metric=args.metric, groups=ga if ga is not None else gb)
        keep = r["delta"] >= MIN_DELTA[args.metric] and r["p_better"] >= MIN_P_BETTER
        out = {"exp": args.exp, "baseline": base_id, **r,
               "rule": f"delta>={MIN_DELTA[args.metric]} and p_better>={MIN_P_BETTER}",
               "verdict": "KEEP" if keep else "DISCARD"}

    if args.promote and out["verdict"] == "KEEP" and (best is None or args.baseline in (None, best["exp_id"])):
        BEST.write_text(json.dumps({"exp_id": args.exp, "metric": args.metric,
                                    "previous": base_id, "since": datetime.now().isoformat(timespec="seconds")},
                                   ensure_ascii=False, indent=2))
        out["promoted"] = True
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
