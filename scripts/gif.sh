#!/usr/bin/env bash
# usage: scripts/gif.sh <model> <output/>
# screen records models/<model>.obj through one exact rotation loop with an even subdivision sweep and writes <output/><model>.gif
# kills the renderer on exit so a hung window cannot block the caller
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <model> <output/>" >&2
    exit 2
fi

model="$1"
output_dir="${2%/}"
movie="$output_dir/$model.mov"
gif="$output_dir/$model.gif"
# 40 ms gif frames
gif_fps=25
# window width in points with its shadow; screencapture sometimes records at 2x, so scale to this
gif_width=712
# a shaded to wireframe switch scores about 0.13; rotation alone stays under 0.03
switch_scene_score=0.08
mkdir -p "$output_dir"
rm -f "$movie" "$gif"

./graphix "$model" >/dev/null &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT

# give the window time to open before looking it up
sleep 1.5
if ! kill -0 "$pid" 2>/dev/null; then
    echo "error: graphix exited before recording" >&2
    exit 1
fi

timing=$(swift scripts/record.swift "$model" "$pid" "$movie")
read -r slot_seconds loop_seconds <<< "$timing"
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true

# screencapture starts with a variable delay, so find the first press, shaded to wireframe, in the movie itself
scenes=$(ffmpeg -v info -i "$movie" -vf "fps=$gif_fps,select='gt(scene,$switch_scene_score)',showinfo" -f null - 2>&1)
switch_seconds=$(sed -n 's/.*pts_time:\([0-9.]*\).*/\1/p' <<< "$scenes" | sed -n 1p)
if [[ -z "$switch_seconds" ]]; then
    echo "error: no shaded to wireframe switch found in the recording" >&2
    exit 1
fi

# start half a slot before that switch so the gif opens mid shaded level 0
read -r start_frame end_frame <<< "$(awk -v at="$switch_seconds" -v slot="$slot_seconds" -v loop="$loop_seconds" -v fps="$gif_fps" \
    'BEGIN { start = int((at - slot / 2) * fps + 0.5); print start, start + int(loop * fps + 0.5) }')"
ffmpeg -v error -y -i "$movie" -filter_complex \
    "fps=$gif_fps,trim=start_frame=$start_frame:end_frame=$end_frame,scale=$gif_width:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none" \
    -loop 0 "$gif"
rm -f "$movie"
echo "$gif"
