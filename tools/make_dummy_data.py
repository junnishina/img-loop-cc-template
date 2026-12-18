"""配管を確かめるための合成データを作る（本物のデータがまだ無いとき用）。

- ok : 2つの見た目のグループ（横じま / 水玉）に分かれ、色や位置がばらつく → 多峰性の再現
- ng1: 細い傷（線）が入る
- ng2: しみ（濃い円）が入る

<out>/<category>/<split>/<class>/ の形で作る。

    python tools/make_dummy_data.py --out data_dummy                       # data_dummy/dummy/...
    python tools/make_dummy_data.py --out data_dummy --category dummy2 --ok-name good --two-split
    HARNESS_DATA_DIR=data_dummy HARNESS_CATEGORY=dummy python -m harness.run methods/e000_knn_ok.py --smoke
"""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 128
COUNTS = {
    "train": {"ok": 40, "ng1": 6, "ng2": 5},
    "valid": {"ok": 15, "ng1": 3, "ng2": 3},
    "test": {"ok": 20, "ng1": 4, "ng2": 4},
}


def base(rng: random.Random) -> Image.Image:
    c = tuple(rng.randint(150, 220) for _ in range(3))
    im = Image.new("RGB", (SIZE, SIZE), c)
    d = ImageDraw.Draw(im)
    fg = tuple(max(0, v - rng.randint(40, 80)) for v in c)
    if rng.random() < 0.5:  # グループA: 横じま
        off = rng.randint(0, 10)
        for y in range(off, SIZE, 12):
            d.rectangle([0, y, SIZE, y + 4], fill=fg)
    else:                   # グループB: 水玉
        off = rng.randint(0, 8)
        for y in range(off, SIZE, 20):
            for x in range(off, SIZE, 20):
                d.ellipse([x, y, x + 7, y + 7], fill=fg)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_dummy")
    ap.add_argument("--category", default="dummy", help="カテゴリ名（<out>/<category>/ の下に作る）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ok-name", default="ok", choices=["ok", "good"], help="良品フォルダの名前")
    ap.add_argument("--two-split", action="store_true", help="valid を作らず train/test の2分割にする")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for split, cnt in COUNTS.items():
        if a.two_split and split == "valid":
            continue
        for cls, n in cnt.items():
            d = Path(a.out) / a.category / split / (a.ok_name if cls == "ok" else cls)
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                im = base(rng)
                dr = ImageDraw.Draw(im)
                if cls == "ng1":
                    x0, y0 = rng.randint(10, 60), rng.randint(10, 60)
                    dr.line([x0, y0, x0 + rng.randint(30, 60), y0 + rng.randint(30, 60)], fill=(40, 40, 40), width=2)
                elif cls == "ng2":
                    x0, y0, r = rng.randint(20, 100), rng.randint(20, 100), rng.randint(6, 12)
                    dr.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=(90, 60, 30))
                im.save(d / f"{split}_{cls}_{i:03d}.png")
    print(f"{a.out}/{a.category}/ に合成データを作りました")


if __name__ == "__main__":
    main()
