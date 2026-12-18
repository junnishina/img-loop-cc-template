"""ループ開始前の確認。人間（または conductor の開始時）が実行する: python -m harness.check_spec

docs/local/DATA.md の書式（「時間予算：**60分**」「実験数の上限：**20**」「頭打ち：…**6回**」「カテゴリ：`xxx`」）に
依存している。DATA.md の書式を変えたら、このファイルの正規表現も直す。
docs/SPEC.md（汎用の仕様）と docs/local/DATA.md（データ固有の仕様）の両方に【記入】が残っていないことも確かめる。
"""
from __future__ import annotations

import re
import sys

from . import formats
from .data import CATEGORY, ROOT, dev_items, summarize
from .local import config as local_config
from .local.config import TIME_BUDGET_MIN

SPEC_MD = "docs/SPEC.md"
DATA_MD = "docs/local/DATA.md"


def check() -> list[str]:
    errs: list[str] = []
    texts: dict[str, str] = {}
    for rel in (SPEC_MD, DATA_MD):
        p = ROOT / rel
        texts[rel] = p.read_text() if p.is_file() else ""
        if not p.is_file():
            errs.append(f"{rel} がありません")
        elif n := texts[rel].count("【記入"):
            errs.append(f"{rel} に【記入】が {n} か所残っています")
    spec = texts[DATA_MD]   # 以下の値はデータ固有なので DATA.md から読む

    try:
        print("データの形式:", formats.name())
    except ValueError as e:
        errs.append(str(e))

    m = re.search(r"時間予算：\*\*(\d+)\s*分", spec)
    if not m:
        errs.append(f"{DATA_MD} に時間予算（例: **60分**）が見つかりません")
    elif int(m.group(1)) != TIME_BUDGET_MIN:
        errs.append(f"時間予算が不一致: {DATA_MD} {m.group(1)} 分 / harness/local/config.py {TIME_BUDGET_MIN} 分")

    m = re.search(r"推論時間の上限：\*\*\s*([\d.]+|なし)", spec)
    lim = getattr(local_config, "MAX_SEC_PER_IMAGE", None)
    if not m:
        errs.append(f"{DATA_MD} に1枚あたりの推論時間の上限（例: **0.5 秒** または **なし**）が見つかりません")
    elif (m.group(1) == "なし") != (lim is None) or (lim is not None and float(m.group(1)) != float(lim)):
        errs.append(f"推論時間の上限が不一致: {DATA_MD} {m.group(1)} / harness/local/config.py {lim}")

    m = re.search(r"カテゴリ：\s*`?([^\s`]+)`?", spec)
    if not CATEGORY:
        errs.append("harness/local/config.py の CATEGORY が未設定です")
    elif not m or m.group(1) != CATEGORY:
        errs.append(f"カテゴリが不一致: {DATA_MD} {m.group(1) if m else None} / harness/local/config.py {CATEGORY}")

    try:
        counts = summarize(dev_items())
        print("開発データ:", counts)   # この出力を DATA.md のクラスと枚数に貼る
        for c in counts:
            if c not in spec:
                errs.append(f"開発データのクラス {c} が {DATA_MD} に書かれていません")
    except Exception as e:
        errs.append(f"開発データを読めません: {e}")

    for pat, name in [(r"実験数の上限：\*\*\d+", "実験数の上限"), (r"頭打ち：.*\*\*\d+\s*回", "頭打ちの回数")]:
        if not re.search(pat, spec):
            errs.append(f"{DATA_MD} に{name}が数値で書かれていません")
    return errs


def main() -> int:
    errs = check()
    print("\n".join("NG: " + e for e in errs) or "OK: SPEC・DATA の確認に通りました")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
