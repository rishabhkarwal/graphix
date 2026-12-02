# Graphix

<p align="center">
  <img src="docs/demo.webp" width="480" alt="cube rotating through wireframe and shaded subdivision levels">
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
make demo MODEL=<model>    # renders one loop in a macos window frame to var/demo/<model>.webp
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
| <kbd>+</kbd> | Increase subdivision level |
| <kbd>-</kbd> | Decrease subdivision level |


## Requirements

- macOS
