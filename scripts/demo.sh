#!/usr/bin/env bash
# usage: scripts/demo.sh <model> <output/>
# renders models/<model>.obj through one exact rotation loop with an even subdivision sweep, frames it in a macos window and writes <output/><model>.webp
# kills the renderer after 120 s so a hung window cannot block the caller
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <model> <output/>" >&2
    exit 2
fi

model="$1"
output_dir="${2%/}"
frames="$output_dir/$model-frames"
webp="$output_dir/$model.webp"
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
