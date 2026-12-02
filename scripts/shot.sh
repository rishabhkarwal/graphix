#!/usr/bin/env bash
# usage: scripts/shot.sh <model> <output/> [drop_seconds]
# renders one frame of models/<model>.obj to <output/><model>.png and exits
# with drop_seconds, renders the model that many seconds after a drop to <output/><model>-<drop_seconds>s.png
# with GRAPHIX_TRACE_SAMPLES set, path traces the frame and adds -trace and any GRAPHIX_MATERIAL and GRAPHIX_COLOUR to the name
# kills the renderer after 15 s so a hung window cannot block the caller
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 <model> <output/> [drop_seconds]" >&2
    exit 2
fi

model="$1"
output_dir="${2%/}"
name="$model"
if [[ $# -eq 3 ]]; then
    export GRAPHIX_DROP_SECONDS="$3"
    name="$model-${3}s"
fi
if [[ -n "${GRAPHIX_TRACE_SAMPLES:-}" ]]; then
    name="$name-trace"
    [[ -n "${GRAPHIX_MATERIAL:-}" ]] && name="$name-$GRAPHIX_MATERIAL"
    [[ -n "${GRAPHIX_COLOUR:-}" ]] && name="$name-$GRAPHIX_COLOUR"
fi
ppm="$output_dir/$name.ppm"
png="$output_dir/$name.png"
mkdir -p "$output_dir"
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
