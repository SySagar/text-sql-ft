#!/usr/bin/env bash
# Run training while logging GPU usage to <OUT>/gpu.csv.
#
# Usage:
#   bash src/train_with_gpu_log.sh runs/exp1/r16 --rank 16 --alpha 16 --epochs 1

set -euo pipefail

OUT="${1:-runs/exp1/r16}"
shift || true

mkdir -p "$OUT"
LOG="$OUT/gpu.csv"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found" >&2
  exit 1
fi

echo "Logging GPU stats to $LOG (every 2s)"
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,temperature.gpu \
  --format=csv,noheader,nounits -l 2 > "$LOG" &
MON=$!

cleanup() {
  kill "$MON" 2>/dev/null || true
  wait "$MON" 2>/dev/null || true
}
trap cleanup EXIT

python src/train.py --out "$OUT" "$@"

cleanup
trap - EXIT

echo
echo "GPU summary:"
awk -F', ' '
  {
    n++
    util += $2
    used = $3 + 0
    if (used > peak) peak = used
    if ($2 + 0 > maxutil) maxutil = $2 + 0
  }
  END {
    if (n == 0) { print "  no samples"; exit }
    printf "  samples:       %d\n", n
    printf "  avg GPU util:  %.1f%%\n", util / n
    printf "  max GPU util:  %.1f%%\n", maxutil
    printf "  peak VRAM:     %.0f MiB\n", peak
  }
' "$LOG"
