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
make demo MODEL=<model>    # renders one loop in a macos window frame to var/demo/<model>.webp
make demo MODEL=<model> DROP=<seconds>  # renders that long of a drop in a macos window frame to var/demo/<model>-drop.webp
make bench MODEL=<model>   # times builds and frames per subdivision level to var/bench/<model>.txt
```

## Controls

| Key | Action |
| --- | --- |
| <kbd>Esc</kbd> | Close window |
| <kbd>Space</kbd> | Toggle wireframe |
| <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> <kbd>Q</kbd> <kbd>E</kbd> | Move camera in space |
| <kbd>Left click</kbd> + drag | Pan camera |
| Scroll | Zoom in/out |
| <kbd>R</kbd> | Reset camera to default position |
| <kbd>P</kbd> | Drop the model onto a floor, or return it to spinning |
| <kbd>+</kbd> | Increase subdivision level |
| <kbd>-</kbd> | Decrease subdivision level |


## Requirements

- macOS
