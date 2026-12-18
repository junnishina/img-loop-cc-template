"""【人間専用】最終評価。ループ中のエージェントは実行できない（フックで禁止）。

選んだ手法を開発データ全体（3分割なら train+valid、2分割なら train）で学習し、test で1回だけ評価する。
何度も実行して良い結果を選ぶと、test も「見てしまった」データになるので注意。

    python -m harness.final_test e007
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["HARNESS_FINAL"] = "1"

import numpy as np  # noqa: E402

from . import metrics as M  # noqa: E402
from .api import Context  # noqa: E402
from .data import ROOT, dev_items, list_items, summarize  # noqa: E402
from .run import fingerprint, fit_score, load_method  # noqa: E402
from .splits import group_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    a = ap.parse_args()
    exp_dir = ROOT / "results" / a.exp
    method_cls = load_method(exp_dir / "method.py")  # 評価したときの手法ファイルの控えを使う
    train, test = dev_items(), list_items("test")
    out_dir = ROOT / "results" / f"FINAL_{a.exp}"
    out_dir.mkdir(exist_ok=True)
    s = fit_score(method_cls, train, test, Context(workdir=out_dir), seed=0)
    y = np.array([it.label for it in test])
    res = {"exp_id": a.exp, "data": summarize(test),
           "harness": fingerprint("harness", exclude=("local",)), "local": fingerprint("harness/local"),
           "test": M.summarize(y, s[None, :], [it.cls for it in test], n_boot=2000, groups=group_ids(test))}
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
