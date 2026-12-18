"""1つの手法ファイルを評価して、結果を results/ に記録する。

    python -m harness.run methods/e003_knn_k5.py --note "k を 3→5"
    python -m harness.run methods/e003_knn_k5.py --smoke   # 小さなデータで配管だけ確かめる（記録しない）

評価の内容:
  1. CV（開発データを層化 5-fold × 3回）→ 主指標（ROC-AUC など）と 95% 信頼区間
     開発データ = 3分割なら train+valid、2分割（train/test）なら train のみ
  2. 未知不良への汎化（uses_ng=True の手法のみ）:
     NG クラスを1つずつ学習から外し、外したクラスを OK と見分けられるか
  3. 参考（3分割のときだけ）: 元の分割どおり train で学習し valid で評価
同じ exp_id は二度実行できない（良い乱数が出るまでやり直す、を防ぐため）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import formats
from . import metrics as M
from . import splits
from .api import BaseMethod, Context
from .data import ROOT, Item, dev_items, dev_splits, has_split, list_items, ng_classes, summarize
from .local import config as local_config
from .local.config import TIME_BUDGET_MIN

RESULTS = ROOT / "results"
LEADERBOARD = RESULTS / "leaderboard.tsv"
COLUMNS = [
    "exp_id", "created", "method_file", "method_sha1", "git", "status",
    "auc", "auc_lo", "auc_hi", "pr_auc", "tpr_at_fpr05", "fpr_at_tpr95",
    "worst_ng_class_auc", "unseen_ng_auc", "holdout_auc", "sec_per_image", "seconds", "note",
]
TIME_BUDGET_SEC = TIME_BUDGET_MIN * 60


def load_method(path: Path):
    spec = importlib.util.spec_from_file_location(f"method_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    cls = getattr(mod, "Method", None)
    if cls is None or not issubclass(cls, BaseMethod):
        raise TypeError(f"{path} に BaseMethod を継承した class Method がありません")
    return cls


def fit_score(method_cls, train: list[Item], test: list[Item], ctx: Context, seed: int) -> np.ndarray:
    ctx.seed_everything(seed)
    m = method_cls()
    m.fit(train, ctx)
    s = np.asarray(m.score(test, ctx), dtype=float).ravel()
    if s.shape[0] != len(test):
        raise ValueError(f"score の長さ {s.shape[0]} が画像数 {len(test)} と一致しません")
    if not np.all(np.isfinite(s)):
        raise ValueError("score に NaN/inf が含まれています")
    return s


TIMING_N = 50   # 推論時間を測る枚数


def measure_timing(method_cls, items: list[Item], ctx: Context, workdir: Path, n_splits: int, n_repeats: int) -> dict:
    """fold 0 の学習データで fit し、検証側の画像を1枚ずつ score して推論時間を測る。

    手法のキャッシュ（パスで引くモジュール変数・特徴のディスクキャッシュ）が効くと速く出てしまうので、
    画像は一時フォルダに複製し、まだ見ていないパスとして渡す。
    """
    _, _, tr, va = next(splits.folds(items, n_splits, n_repeats))
    tmp = workdir / "_timing"
    tmp.mkdir(exist_ok=True)
    try:
        ctx.seed_everything(0)
        m = method_cls()
        t = time.perf_counter()
        m.fit([items[i] for i in tr], ctx)
        fit_sec = time.perf_counter() - t
        probe = []
        for k, i in enumerate(va[:TIMING_N]):
            src = Path(items[i].path)
            dst = tmp / f"{k:03d}_{src.name}"
            shutil.copy(src, dst)
            probe.append(Item(str(dst), items[i].cls, items[i].split))
        secs = []
        for it in probe:
            t = time.perf_counter()
            m.score([it], ctx)
            secs.append(time.perf_counter() - t)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"n": len(secs), "sec_per_image": float(np.median(secs)), "mean": float(np.mean(secs)),
            "max": float(np.max(secs)), "fit_seconds": round(fit_sec, 2),
            "limit": getattr(local_config, "MAX_SEC_PER_IMAGE", None)}


def run_cv(method_cls, items, ctx, n_splits, n_repeats, deadline, exclude_cls=None) -> np.ndarray:
    S = np.full((n_repeats, len(items)), np.nan)
    for r, f, tr, va in splits.folds(items, n_splits, n_repeats):
        train = [items[i] for i in tr if items[i].cls != exclude_cls]
        va_idx = va if exclude_cls is None else np.array(
            [i for i in va if items[i].label == 0 or items[i].cls == exclude_cls], dtype=int)
        S[r, va_idx] = fit_score(method_cls, train, [items[i] for i in va_idx], ctx, seed=1000 * r + f)
        if time.time() > deadline:
            raise TimeoutError("時間予算を超えました")
    return S


def subsample_for_smoke(items: list[Item]) -> list[Item]:
    rng = random.Random(0)
    by = defaultdict(list)
    for it in items:
        by[it.cls].append(it)
    out = []
    for c, lst in by.items():
        rng.shuffle(lst)
        out += lst[: (16 if lst[0].label == 0 else 4)]
    return out


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=5).stdout.strip() or "-"
    except Exception:
        return "-"


def existing_ids() -> set[str]:
    if not LEADERBOARD.exists():
        return set()
    with LEADERBOARD.open() as f:
        return {row["exp_id"] for row in csv.DictReader(f, delimiter="\t")}


def recorded_sec_per_image(exp_id: str) -> str:
    """results/<exp_id>/metrics.json にある1枚あたりの推論時間。無い・読めないなら空欄。"""
    try:
        m = json.loads((RESULTS / exp_id / "metrics.json").read_text())
        return fmt(m["timing"]["sec_per_image"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def migrate_leaderboard() -> None:
    """列が増える前に作られた leaderboard を、今の COLUMNS にそろえて書き直す（見出しと行がずれるのを防ぐ）。"""
    with LEADERBOARD.open(newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        old, rows = list(r.fieldnames or []), list(r)
    if old == COLUMNS:
        return
    if set(old) - set(COLUMNS):
        raise RuntimeError(f"leaderboard に知らない列があります: {sorted(set(old) - set(COLUMNS))}")
    if "sec_per_image" not in old:
        for row in rows:
            row["sec_per_image"] = recorded_sec_per_image(row["exp_id"])
    tmp = LEADERBOARD.with_suffix(".tsv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LEADERBOARD)


def append_leaderboard(row: dict) -> None:
    new = not LEADERBOARD.exists()
    if not new:
        migrate_leaderboard()
    with LEADERBOARD.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def fingerprint(dirname: str, exclude: tuple[str, ...] = ()) -> dict:
    """<dirname>/ の *.py の SHA-256（指紋）。評価条件が同じ実験どうしかを後から確かめるために記録する。

    harness/ は評価の仕組み（データによらないので harness/local/ を除く）、harness/local/ はデータ固有の設定。
    exclude: dirname からの相対パスに、この名前のフォルダを含むファイルを除く。

    files: ファイルごとのハッシュ（先頭12桁）、sha256: 全ファイルの「パスと内容」をまとめたハッシュ。
    """
    hdir = ROOT / dirname
    total = hashlib.sha256()
    files = {}
    for f in sorted(hdir.rglob("*.py")):
        if "__pycache__" in f.parts or set(f.relative_to(hdir).parts[:-1]) & set(exclude):
            continue
        rel = f.relative_to(ROOT).as_posix()
        data = f.read_bytes()
        files[rel] = hashlib.sha256(data).hexdigest()[:12]
        total.update(rel.encode() + b"\0" + data + b"\0")
    return {"sha256": total.hexdigest(), "files": files}


def keep_awake() -> None:
    """macOS で評価中のアイドルスリープを防ぐ（スリープによる timeout 対策）。

    -w で自分の PID を渡すので、run.py が終わると caffeinate も終わる。蓋を閉じたときのスリープは防げない。
    """
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        except Exception:
            pass


def fmt(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def main(argv=None) -> int:
    keep_awake()
    ap = argparse.ArgumentParser()
    ap.add_argument("method", type=Path)
    ap.add_argument("--exp-id", help="省略時はファイル名の先頭（例: e003_knn.py → e003）")
    ap.add_argument("--note", default="")
    ap.add_argument("--smoke", action="store_true", help="小さなデータ・2-fold で配管だけ確かめる（記録しない）")
    ap.add_argument("--no-unseen", action="store_true", help="未知不良への汎化評価を省く")
    args = ap.parse_args(argv)

    method_path = args.method.resolve()
    exp_id = args.exp_id or method_path.stem.split("_")[0]
    if not args.smoke and exp_id in existing_ids():
        print(f"ERROR: {exp_id} はすでに leaderboard にあります。新しい exp_id で作り直してください。")
        return 2

    items = dev_items()
    n_splits, n_repeats = splits.N_SPLITS, splits.N_REPEATS
    if args.smoke:
        items, n_splits, n_repeats = subsample_for_smoke(items), 2, 1
    workdir = RESULTS / ("_smoke" if args.smoke else "") / exp_id
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    shutil.copy(method_path, workdir / "method.py")
    sha1 = hashlib.sha1(method_path.read_bytes()).hexdigest()[:10]

    ctx = Context(workdir=workdir)
    t0 = time.time()
    deadline = t0 + TIME_BUDGET_SEC
    y = np.array([it.label for it in items])
    classes = np.array([it.cls for it in items])
    group_ids = np.array(splits.group_ids(items))
    result: dict = {
        "exp_id": exp_id, "method_file": str(method_path.relative_to(ROOT)), "method_sha1": sha1,
        "data": summarize(items), "format": formats.name(), "protocol": {"dev_splits": dev_splits(), "n_splits": n_splits, "n_repeats": n_repeats, "seed": splits.SEED,
                     "n_groups": len(set(group_ids))},
        "device": str(ctx.device),
        "harness": fingerprint("harness", exclude=("local",)), "local": fingerprint("harness/local"),
    }
    status = "ok"
    try:
        method_cls = load_method(method_path)
        result["uses_ng"] = bool(method_cls.uses_ng)
        S = run_cv(method_cls, items, ctx, n_splits, n_repeats, deadline)
        result["cv"] = M.summarize(y, S, classes, n_boot=200 if args.smoke else 1000, groups=group_ids)
        np.savez(workdir / "oof.npz", S=S, y=y, classes=classes, paths=np.array([it.path for it in items]),
                 groups=group_ids)
        with (workdir / "oof.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "cls", "label", "score_mean"])
            for it, s in zip(items, np.nanmean(S, axis=0)):
                w.writerow([it.path, it.cls, it.label, f"{s:.6f}"])
        try:
            from .local import groups
            tg = [groups.tags(it.path) for it in items]
            per_group = {}
            for axis in sorted({k for t in tg for k in t}):
                for v in sorted({t[axis] for t in tg if axis in t}):
                    ng_idx = [i for i, t in enumerate(tg) if t.get(axis) == v and y[i] == 1]
                    if ng_idx:   # 全良品 対 そのグループの NG
                        idx = np.r_[np.where(y == 0)[0], ng_idx]
                        per_group[f"{axis}={v}"] = {"n_ng": len(ng_idx), "auc": M.mean_over_repeats(M.auc, y, S, idx)}
            result["cv"]["auc_per_group"] = per_group
        except Exception as e:   # サブグループ集計の失敗は評価結果に影響させない
            print(f"WARN: サブグループ集計に失敗: {e}")

        # 未知不良への汎化: NG クラスを1つ学習から外す（NG を学習に使う手法だけ意味がある）。
        # NG クラスが1つしか無いと、外したときに学習用の NG が無くなり分類器が学習できないので省く
        if method_cls.uses_ng and not args.no_unseen and not args.smoke and len(ng_classes(items)) < 2:
            result["unseen_skipped"] = "NG クラスが1つしか無いため省略"
        elif method_cls.uses_ng and not args.no_unseen and not args.smoke:
            unseen = {}
            for c in ng_classes(items):
                Sc = run_cv(method_cls, items, ctx, n_splits, n_repeats, deadline, exclude_cls=c)
                idx = np.where((y == 0) | (classes == c))[0]
                unseen[c] = M.mean_over_repeats(M.auc, y, Sc, idx)
            result["unseen_ng_auc_per_class"] = unseen
            result["unseen_ng_auc"] = float(np.mean(list(unseen.values()))) if unseen else None
        elif not method_cls.uses_ng:
            # NG を学習に使わない手法では、どの不良も「未知」なので CV のクラス別 AUC と同じ
            result["unseen_ng_auc"] = float(np.mean(list(result["cv"]["auc_per_ng_class"].values())))

        # 参考: 元の分割（train で学習 → valid で評価）。2分割のデータでは valid が無いので省く。
        # train に NG が無い（tools/make_valid.py で作ったデータなど）ときも、NG を使う分類器が学習できないので省く
        if not args.smoke and has_split("valid"):
            tr, va = list_items("train"), list_items("valid")
            if any(it.label == 1 for it in tr):
                s = fit_score(method_cls, tr, va, ctx, seed=0)
                result["holdout"] = {"auc": M.auc(np.array([it.label for it in va]), s)}
            else:
                result["holdout_skipped"] = "train に NG が無いため省略"
    except TimeoutError as e:
        status, result["error"] = "timeout", str(e)
    except Exception:
        status, result["error"] = "error", traceback.format_exc()

    # 推論時間（本番のあとに1回）。測定に失敗しても評価結果は変えない。上限を超えたら too_slow
    if status == "ok" and not args.smoke:
        try:
            result["timing"] = measure_timing(method_cls, items, ctx, workdir, n_splits, n_repeats)
            lim = result["timing"]["limit"]
            if lim is not None and result["timing"]["sec_per_image"] > lim:
                status = "too_slow"
                result["error"] = f"1枚あたりの推論時間 {result['timing']['sec_per_image']:.3f} 秒が上限 {lim} 秒を超えました"
        except Exception:
            result["timing"] = {"error": traceback.format_exc(limit=3)}
    result["status"] = status
    result["seconds"] = round(time.time() - t0, 1)
    (workdir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    if status in ("ok", "too_slow"):
        try:
            from .sheet import contact_sheet
            contact_sheet(workdir)
        except Exception as e:  # 画像一覧の作成失敗は評価結果に影響させない
            print(f"WARN: errors.jpg を作れませんでした: {e}")

    cv = result.get("cv", {})
    if not args.smoke:
        append_leaderboard({
            "exp_id": exp_id, "created": datetime.now().isoformat(timespec="seconds"),
            "method_file": result["method_file"], "method_sha1": sha1, "git": git_rev(), "status": status,
            "auc": fmt(cv.get("auc")), "auc_lo": fmt(cv.get("auc_ci95", [None])[0]),
            "auc_hi": fmt(cv.get("auc_ci95", [None, None])[1]), "pr_auc": fmt(cv.get("pr_auc")),
            "tpr_at_fpr05": fmt(cv.get("tpr_at_fpr05")), "fpr_at_tpr95": fmt(cv.get("fpr_at_tpr95")),
            "worst_ng_class_auc": fmt(cv.get("worst_ng_class_auc")),
            "unseen_ng_auc": fmt(result.get("unseen_ng_auc")),
            "holdout_auc": fmt(result.get("holdout", {}).get("auc")),
            "sec_per_image": fmt(result.get("timing", {}).get("sec_per_image")),
            "seconds": result["seconds"], "note": args.note.replace("\t", " ").replace("\n", " "),
        })
    summary = {k: result.get(k) for k in ("exp_id", "status", "seconds", "unseen_ng_auc", "unseen_skipped", "holdout", "holdout_skipped", "timing")}
    summary["harness_sha256"] = result["harness"]["sha256"][:12]
    summary["local_sha256"] = result["local"]["sha256"][:12]
    summary["cv"] = {k: cv.get(k) for k in ("auc", "auc_ci95", "pr_auc", "tpr_at_fpr05", "fpr_at_tpr95", "auc_per_ng_class", "auc_per_group")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if status != "ok":
        print(result.get("error", ""))
    print(f"→ {workdir.relative_to(ROOT)}/ に metrics.json, oof.csv, errors.jpg を保存しました")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
