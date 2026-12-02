#!/usr/bin/env bash
# usage: scripts/bench.sh <model> <output/>
# times every subdivision build and the frame time of each level of models/<model>.obj, shaded and wireframe, and writes them to <output/><model>.txt
# kills the renderer after 300 s so a hung window cannot block the caller
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <model> <output/>" >&2
    exit 2
fi

model="$1"
output_dir="${2%/}"
report="$output_dir/$model.txt"
mkdir -p "$output_dir"
rm -f "$report"

GRAPHIX_BENCH=1 ./graphix "$model" > "$report" &
pid=$!
for _ in $(seq 1 600); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "error: graphix did not exit within 300 s" >&2
    exit 1
fi
wait "$pid"

grep -E '^(framebuffer|build|level) ' "$report"
echo "$report"
