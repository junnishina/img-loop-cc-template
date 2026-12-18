#!/usr/bin/env bash
# Stop フック：実験ループが本当に終わったかを、スクリプトで確かめる。
#   exit 0 … 終了してよい / exit 2 … 終了させない（stderr が Claude への指示になる）
set -u
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0

PROGRESS="docs/PROGRESS.md"
COUNTER=".claude/.loop-block-count"
MAX_BLOCKS=15

[ -f "$PROGRESS" ] || exit 0   # ループを始めていない普通の会話は止めない
status=$(head -n 1 "$PROGRESS" | tr -d '\r')

case "$status" in
  "STATUS: BLOCKED")
    rm -f "$COUNTER"; exit 0 ;;
  "STATUS: DONE")
    best=$(python3 -c "import json;print(json.load(open('results/best.json'))['exp_id'])" 2>/dev/null)
    if [ -z "$best" ]; then
      echo "DONE になっていますが results/best.json がありません。採用済みの実験が1つもない状態では終われません。1行目を STATUS: RUNNING に戻して続けてください。" >&2
    elif ! grep -q '"status": "ok"' "results/$best/metrics.json" 2>/dev/null; then
      echo "ベスト（$best）の metrics.json が正常終了になっていません。確かめてください。" >&2
    elif [ ! -f docs/REPORT.md ]; then
      echo "DONE の前に docs/REPORT.md が必要です。見出しだけのファイルを作り、researcher に Edit で埋めさせてください。" >&2
    elif grep -q '（未記入）' docs/REPORT.md; then
      echo "docs/REPORT.md に（未記入）が残っています。researcher に Edit で埋めさせてください。" >&2
    elif [ ! -f docs/OVERVIEW.html ]; then
      echo "DONE の前に docs/OVERVIEW.html（1枚図解）が必要です。researcher に docs/overview_template.html をもとに作らせてください。" >&2
    elif grep -q '（未記入）' docs/OVERVIEW.html; then
      echo "docs/OVERVIEW.html に（未記入）が残っています。researcher に埋めさせてください。" >&2
    else
      rm -f "$COUNTER"; exit 0
    fi ;;
  *)
    echo "実験ループはまだ終わっていません（PROGRESS.md の1行目が DONE でも BLOCKED でもありません）。PROGRESS.md と leaderboard を読んで次の実験に進んでください。停止条件に当たっているなら、1行目を書き換えて理由を書いてください。" >&2 ;;
esac

n=$(( $(cat "$COUNTER" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$COUNTER"
if [ "$n" -gt "$MAX_BLOCKS" ]; then
  echo "Stop フックが ${MAX_BLOCKS} 回続けて終了を止めたため、打ち切ります。" >&2
  rm -f "$COUNTER"; exit 0
fi
exit 2
