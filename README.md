# Graphix

<p align="center">
  <img src="docs/spin.webp" width="400" alt="cube rotating through wireframe and shaded subdivision levels">
  <img src="docs/drop.webp" width="400" alt="cube dropping onto a floor, bouncing and settling">
</p>

## Dependencies

```bash
brew bundle
```

## Build

```bash
make
```

## Run

```bash
./graphix <model>          # loads models/<model>.obj
make shot MODEL=<model>    # renders one frame to var/shots/<model>.png and exits
make shot MODEL=<model> DROP=<seconds>  # renders the model that long after a drop to var/shots/<model>-<seconds>s.png
make shot MODEL=<model> TRACE=<samples> MATERIAL=<material> COLOUR=<colour>  # path traces that many samples per pixel to var/shots/<model>-trace-<material>-<colour>.png
make demo MODEL=<model>    # renders one loop in a macos window frame to var/demo/<model>.webp
make demo MODEL=<model> DROP=<seconds>  # renders that long of a drop in a macos window frame to var/demo/<model>-drop.webp
make bench MODEL=<model>   # times builds and frames per subdivision level to var/bench/<model>.txt
```

## Controls

| Key | Action |
| --- | --- |
| <kbd>Esc</kbd> | Close window |
| <kbd>Space</kbd> | Toggle wireframe |
| <kbd>T</kbd> | Toggle path tracing |
| <kbd>M</kbd> | Cycle traced material: matte, plastic, metal, glass |
| <kbd>C</kbd> | Cycle traced colour: grey, red, blue, gold, green |
| <kbd>Shift</kbd> + <kbd>C</kbd> | Pick any traced colour in the colour panel |
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> <kbd>Q</kbd> <kbd>E</kbd> | Move camera in space, up to four default view distances from the model and, in drop mode, no lower than the floor |
| <kbd>Left click</kbd> + drag | Pan camera |
| Scroll | Zoom in/out, within the same limits |
| Right click + drag, or <kbd>Shift</kbd> + left click + drag | Grab and turn the model; let go mid-drag to fling it, and it settles back into its spin |
| Right click + drag, or <kbd>Shift</kbd> + left click + drag, in drop mode | Pick the body up by the point under the cursor, so it hangs, tilts and swings; let go and it carries on with the motion it had |
| <kbd>←</kbd> <kbd>→</kbd> <kbd>↑</kbd> <kbd>↓</kbd> | Move the model across the view |
| <kbd>R</kbd> | Reset camera to default position, and set the model spinning at the centre again |
| <kbd>P</kbd> | Drop the model onto an endless floor, or return it to spinning |
| <kbd>+</kbd> | Increase subdivision level |
| <kbd>-</kbd> | Decrease subdivision level |


## Requirements

- macOS, with a gpu that supports metal ray tracing for path tracing
- macOS 26 or later to build, as moving traced frames are denoised with metalfx; a gpu it does not support keeps full-size frames
