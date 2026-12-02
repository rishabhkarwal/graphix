# Graphix

![Demo](docs/demo.gif)

<sub><i>screen recording roughly halves the fps shown in the gif</i></sub>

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
| **ESC** | Close window |
| **SPACE** | Toggle wireframe |
| **W/A/S/D/Q/E** | Move camera in space |
| **Left Click + Drag** | Pan camera |
| **Scroll** | Zoom in/out |
| **R** | Reset camera to default position |
| **+** | Increase subdivision level |
| **-** | Decrease subdivision level |


## Requirements

- macOS
