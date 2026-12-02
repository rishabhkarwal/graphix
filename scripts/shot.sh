#!/usr/bin/env bash
# Usage: scripts/shot.sh <model> <out_dir>
# Renders one frame of models/<model>.obj to <out_dir>/<model>.png and exits.
# Kills the renderer after 15 s so a hung window cannot block the caller.
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <model> <out_dir>" >&2
    exit 2
fi

model="$1"
out_dir="$2"
ppm="$out_dir/$model.ppm"
png="$out_dir/$model.png"
mkdir -p "$out_dir"
rm -f "$ppm" "$png"

GRAPHIX_AUTOSHOT_PPM="$ppm" ./graphix "$model" &
pid=$!
for _ in $(seq 1 30); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "error: graphix did not exit within 15 s" >&2
    exit 1
fi
wait "$pid"

if [[ ! -s "$ppm" ]]; then
    echo "error: no snapshot written to $ppm" >&2
    exit 1
fi
sips -s format png "$ppm" --out "$png" >/dev/null
rm -f "$ppm"
echo "$png"
