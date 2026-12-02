# Graphix

<p align="center">
  <img src="docs/demo.gif" width="480" alt="cube rotating through wireframe and shaded subdivision levels">
  <br><sub><i>screen recording roughly halves the fps shown in the gif</i></sub>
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
make gif MODEL=<model>     # screen records one loop to var/gifs/<model>.gif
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
