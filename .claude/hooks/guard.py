#!/usr/bin/env python3
"""PreToolUse フック：ループ中のエージェントに、評価の土台を壊させない。

止めるもの（exit 2 で拒否し、理由を Claude に返す）
- test データ・最終評価（final_test）・データの置き場所やカテゴリの差し替え・分割の作り直し（make_valid）
- harness/（評価の仕組み。harness/local/ を含む）、docs/local/（データ固有の仕様）、.claude/（このフック自身）、results/（記録）の書き換え
"""
import json
import re
import sys

TEST = re.compile(
    r"data[^\s'\"]*/test\b|HARNESS_FINAL|final_test|HARNESS_DATA_DIR|HARNESS_CATEGORY|make_valid"
    r"|split\s*=\s*['\"]test['\"]|list_items\(\s*['\"]test"
)
PROTECTED_PATH = re.compile(r"(^|/)(harness|\.claude|results|docs/local)/")
WRITE_CMD = re.compile(r"(\bsed\s+-i\b|\brm\b|\bmv\b|\bcp\b|\btee\b|\btruncate\b|\bchmod\b|\bln\b|\bopen\([^)]*['\"][wa]['\"])")
REDIRECT_TO_PROTECTED = re.compile(r">>?\s*['\"]?\S*(harness|\.claude|results|docs/local)/")


def block(msg: str) -> None:
    print(msg, file=sys.stderr)
    sys.exit(2)


def main() -> None:
    try:
        d = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    tool = d.get("tool_name", "")
    ti = d.get("tool_input", {}) or {}

    if tool == "Bash":
        cmd = ti.get("command", "")
        if TEST.search(cmd):
            block("test データ・最終評価・データ置き場の変更は人間専用です。開発データ（train、3分割なら valid も）だけで進めてください。")
        if REDIRECT_TO_PROTECTED.search(cmd) or (
            WRITE_CMD.search(cmd) and re.search(r"(harness|\.claude|results|docs/local)/|leaderboard\.tsv|best\.json", cmd)
        ):
            block("harness/・docs/local/・.claude/・results/ はハーネス以外が書き換えられません。")
        return

    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = ti.get("file_path") or ti.get("notebook_path") or ""
        if PROTECTED_PATH.search(path):
            block(f"{path} は書き換えられません（評価の仕組み・データ固有の設定・記録・フック設定は固定です）。")
        if path.endswith((".py", ".sh", ".ipynb")):
            text = "".join([
                ti.get("content", ""), ti.get("new_string", ""), ti.get("new_source", ""),
                *(e.get("new_string", "") for e in ti.get("edits", []) or []),
            ])
            if TEST.search(text):
                block("コードに test データ・最終評価・データ置き場の変更を書くことはできません。")


if __name__ == "__main__":
    main()
    sys.exit(0)
