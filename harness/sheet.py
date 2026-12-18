"""誤りやすい画像を1枚の一覧画像（errors.jpg）にまとめる。

上段: スコアが高かった OK 画像（過検出の候補）
下段: スコアが低かった NG 画像（見逃しの候補）
レビュー担当のエージェントはこの画像を実際に見て、失敗の傾向を言葉にする。

    python -m harness.sheet e003 --n 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import ROOT

TILE = 160


def _row(paths, labels, title, n_cols):
    w = TILE * max(n_cols, 1)
    canvas = Image.new("RGB", (w, TILE + 46), "white")
    d = ImageDraw.Draw(canvas)
    d.text((6, 4), title, fill="black")
    for i, (p, lab) in enumerate(zip(paths, labels)):
        im = Image.open(p).convert("RGB")
        im.thumbnail((TILE - 6, TILE - 6))
        canvas.paste(im, (i * TILE + 3, 22))
        d.text((i * TILE + 4, TILE + 24), lab, fill="black")
    return canvas


def contact_sheet(workdir: Path, n: int = 12) -> Path:
    z = np.load(workdir / "oof.npz", allow_pickle=False)
    s = np.nanmean(z["S"], axis=0)
    y, cls, paths = z["y"], z["classes"], z["paths"]
    pct = s.argsort().argsort() / max(len(s) - 1, 1) * 100  # 全画像中の順位（%）
    ok = np.where(y == 0)[0]
    ng = np.where(y == 1)[0]
    fp = ok[np.argsort(-s[ok])][:n]
    fn = ng[np.argsort(s[ng])][:n]
    rows = [
        _row(paths[fp], [f"{cls[i]} p{pct[i]:.0f}" for i in fp], "OK with highest scores (false-positive candidates)", n),
        _row(paths[fn], [f"{cls[i]} p{pct[i]:.0f}" for i in fn], "NG with lowest scores (miss candidates)", n),
    ]
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    yy = 0
    for r in rows:
        sheet.paste(r, (0, yy))
        yy += r.height
    out = workdir / "errors.jpg"
    sheet.save(out, quality=88)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    print(contact_sheet(ROOT / "results" / a.exp, a.n))
