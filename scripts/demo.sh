#!/usr/bin/env bash
# usage: scripts/demo.sh <model> <output/> [drop_seconds]
# renders models/<model>.obj through one exact rotation loop with an even subdivision sweep, frames it in a macos window and writes <output/><model>.webp
# with drop_seconds, renders that many seconds of a drop instead and writes <output/><model>-drop.webp
# kills the renderer after 120 s so a hung window cannot block the caller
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
    name="$model-drop"
fi
frames="$output_dir/$name-frames"
webp="$output_dir/$name.webp"
# matches RECORD_FPS in src/main.c
frame_ms=40
mkdir -p "$output_dir"
rm -rf "$frames" "$webp"
mkdir "$frames"
trap 'rm -rf "$frames"' EXIT

GRAPHIX_RECORD_DIR="$frames" ./graphix "$model" &
pid=$!
for _ in $(seq 1 240); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "error: graphix did not exit within 120 s" >&2
    exit 1
fi
wait "$pid"

swiftc -O scripts/window.swift -o "$frames/window"
"$frames/window" "$frames/"
# lossy sub-frames skip small shading changes and leave stale blocks, so encode losslessly
img2webp -loop 0 -lossless -d "$frame_ms" "$frames"/window_*.png -o "$webp" >/dev/null
echo "$webp"
