"""train に NG が無いデータ（MVTec AD など）から、ループで使える3分割のデータを作る（人間が1回だけ実行する）。

元のカテゴリ <src>/{train,test}/ は変えずに、別のカテゴリ <dst>/{train,valid,test}/ を作る。
- train：元の train をそのまま
- valid：元の test から、クラス（good・不良の種類）ごとに --ratio の割合を層化して抜き出す
- test ：元の test の残り（最終評価用）

ハーネスは3分割なら train + valid を開発データにするので、valid の NG で AUC を測れるようになる。
作ったら harness/local/config.py の CATEGORY を <dst> の名前にし、比率と seed を docs/local/DATA.md に書く。

    python tools/make_valid.py data/bottle                      # data/bottle_split を作る
    python tools/make_valid.py data/bottle --ratio 0.4 --seed 1 --link

フォルダの並びと個体の決め方は、harness/local/config.py の DATASET_FORMAT（mvtec_ad / mvtec_ad2 / custom）で決まる
（規則は harness/formats.py）。先に DATASET_FORMAT を設定してから実行する。--format で一時的に変えられる。
    MVTec AD 2：train と validation の良品を train に合わせ、test_public を個体単位（000_<照明>.png → 000）で
                valid と test に分け、マスク画像の ground_truth を外す
--train-dirs・--final-dir・--exclude を指定すると、形式の値より優先する。
custom で同じ個体の画像が複数あるときは、harness/local/groups.py の group() を書く
（同じ個体が valid と test に分かれると、最終評価が楽観寄りになる）。ループ中の CV も同じ規則を使う。

注意
- 分け方は1回で決めて固定する。結果を見てから分け直すと、最終評価用の画像も「見たデータ」になる
- 個体の決め方が画像1枚ずつなのに、ファイル名の「_」より前が同じ画像が複数あるときは、設定忘れを疑って止まる。
  本当に別々の画像なら --per-image を付ける
- <dst>/split.json に、比率・seed・クラスごとの枚数と valid に回したファイルを記録する（最終評価用の画像名は書かない）
"""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import formats  # noqa: E402

TRAIN_DIR, VALID_DIR, FINAL_DIR = "train", "valid", "test"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def images(d: Path) -> list[Path]:
    return sorted(f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)


def classes(d: Path, exclude: set[str]) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in exclude)


def place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="元のカテゴリのフォルダ（train と test を持つ）")
    ap.add_argument("--dst", help="作るカテゴリのフォルダ（既定：<src>_split）。既にあれば止まる")
    ap.add_argument("--ratio", type=float, default=0.5, help="元の test のうち valid に回す割合（既定 0.5）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--link", action="store_true", help="コピーの代わりにハードリンクを作る（容量を使わない）")
    ap.add_argument("--format", choices=list(formats.FORMATS), help="データの形式（既定：harness/local/config.py の DATASET_FORMAT）")
    ap.add_argument("--train-dirs", nargs="+",
                    help="train にまとめる元の分割（既定：形式の値）。名前がぶつかる画像には分割名を前に付ける")
    ap.add_argument("--final-dir", help="valid と test に分ける元の分割（既定：形式の値）")
    ap.add_argument("--exclude", nargs="*", help="クラスとして扱わないフォルダ名（既定：形式の値。例 ground_truth）")
    ap.add_argument("--per-image", action="store_true",
                    help="ファイル名の先頭が同じ画像があっても、画像1枚ずつ分ける（個体の設定忘れの確認を省く）")
    args = ap.parse_args()
    fmt_name = args.format or formats.name()
    fmt = formats.current(fmt_name)
    args.train_dirs = args.train_dirs or list(fmt.train_dirs)
    args.final_dir = args.final_dir or fmt.final_dir
    args.exclude = list(fmt.exclude) if args.exclude is None else args.exclude

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve() if args.dst else src.with_name(src.name + "_split")
    if not 0 < args.ratio < 1:
        sys.exit("--ratio は 0 と 1 の間にしてください")
    exclude = set(args.exclude)
    for name in (*args.train_dirs, args.final_dir):
        if not (src / name).is_dir():
            sys.exit(f"{src / name} がありません")
    if (src / VALID_DIR).exists():
        sys.exit(f"{src / VALID_DIR} が既にあります。3分割のデータはこのまま使えます")
    if dst.exists():
        sys.exit(f"{dst} が既にあります。分け直すと最終評価用の画像が「見たデータ」になるので、上書きしません")

    def unit(f: Path) -> str:
        """分ける単位（個体 ID）。形式の規則（custom なら harness/local/groups.py の group()）を使う。"""
        return formats.group(str(f), fmt_name)

    rng = random.Random(args.seed)
    plan: dict[str, tuple[list[Path], list[Path]]] = {}
    n_units: dict[str, int] = {}
    warnings: list[str] = []
    for cdir in classes(src / args.final_dir, exclude):
        by_unit: dict[str, list[Path]] = {}
        files = images(cdir)
        for f in files:
            by_unit.setdefault(unit(f), []).append(f)
        prefixes = {f.name.split("_")[0] for f in files}
        if len(by_unit) == len(files) and len(prefixes) < len(files) and not args.per_image:
            example = sorted(f.name for f in files)[:3]
            sys.exit(f"{cdir.name}: ファイル名の「_」より前が同じ画像が複数あります（例 {example}）。\n"
                     "同じ個体の画像なら、DATASET_FORMAT が合っているか（MVTec AD 2 なら mvtec_ad2）、\n"
                     "custom なら harness/local/groups.py の group() を by_name_prefix(path) にしてから実行してください。\n"
                     "別々の画像なら --per-image を付けてください。")
        units = sorted(by_unit)
        rng.shuffle(units)
        n = len(units)
        k = round(n * args.ratio)
        if n >= 2:
            k = min(max(k, 1), n - 1)   # どちらにも1つ以上残す
        else:
            warnings.append(f"{cdir.name}: 個体が {n} つしかないので valid に回せません（最終評価用に残します）")
            k = 0
        n_units[cdir.name] = n
        plan[cdir.name] = (sorted(f for u in units[:k] for f in by_unit[u]),
                           sorted(f for u in units[k:] for f in by_unit[u]))

    train_counts: dict[str, int] = {}
    for tdir in args.train_dirs:
        for cdir in classes(src / tdir, exclude):
            files = images(cdir)
            train_counts[cdir.name] = train_counts.get(cdir.name, 0) + len(files)
            for f in files:
                out = dst / TRAIN_DIR / cdir.name / f.relative_to(cdir)
                if out.exists():
                    out = out.with_name(f"{tdir}-{out.name}")   # 「_」だと個体 ID の取り出しが変わるので「-」
                place(f, out, args.link)
    for cls, (to_valid, to_final) in plan.items():
        cdir = src / args.final_dir / cls
        for f in to_valid:
            place(f, dst / VALID_DIR / cls / f.relative_to(cdir), args.link)
        for f in to_final:
            place(f, dst / FINAL_DIR / cls / f.relative_to(cdir), args.link)

    record = {
        "source": src.name,
        "format": fmt_name,
        "ratio": args.ratio,
        "seed": args.seed,
        "train_dirs": args.train_dirs,
        "final_dir": args.final_dir,
        "excluded": sorted(exclude),
        "grouped": any(n_units[c] < len(v) + len(t) for c, (v, t) in plan.items()),
        "units_in_final_dir": n_units,
        "counts": {
            TRAIN_DIR: train_counts,
            VALID_DIR: {c: len(v) for c, (v, _) in plan.items()},
            FINAL_DIR: {c: len(t) for c, (_, t) in plan.items()},
        },
        "valid_files": {c: [str(f.relative_to(src / args.final_dir / c)) for f in v] for c, (v, _) in plan.items()},
    }
    (dst / "split.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))

    print(f"作成: {dst}  （format={fmt_name}, ratio={args.ratio}, seed={args.seed}）")
    for split, counts in record["counts"].items():
        print(f"  {split:5s}: " + ", ".join(f"{c}={n}" for c, n in counts.items()))
    print(f"  {args.final_dir} の個体数（group() による）: " + ", ".join(f"{c}={n}" for c, n in n_units.items()))
    for w in warnings:
        print(f"  注意: {w}")
    print(f"次に harness/local/config.py の CATEGORY を \"{dst.name}\"、DATASET_FORMAT を \"{fmt_name}\" にし、"
          "比率と seed を docs/local/DATA.md に書いてください。")
    if fmt_name != formats.name():
        print(f"  注意: --format {fmt_name} で分けました。ループの CV も同じ規則にするため、DATASET_FORMAT を必ず {fmt_name} にしてください。")


if __name__ == "__main__":
    main()
