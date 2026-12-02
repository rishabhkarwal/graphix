#!/usr/bin/env bash
# usage: scripts/gif.sh <model> <output/>
# screen records models/<model>.obj through one exact rotation loop with a subdivision sweep and writes <output/><model>.gif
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
record_seconds=15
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

swift scripts/record.swift "$pid" "$record_seconds" "$movie"
kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true

# the x and z spins repeat every 4 pi s and the y spin every 2 pi s, so one loop is 4 pi s = 12.566 s;
# at 25 fps (40 ms gif frames) that is 314 frames, taken from 1 s in, before the first key press
ffmpeg -v error -y -i "$movie" -filter_complex \
    "fps=25,trim=start_frame=25:end_frame=339,split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none" \
    -loop 0 "$gif"
rm -f "$movie"
echo "$gif"
