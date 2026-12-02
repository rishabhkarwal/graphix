CC = clang
# apple deprecated opengl in 10.14; silencing it keeps real -Wall -Wextra hits visible
CFLAGS = -Wall -Wextra -O2 -std=c99 -I/opt/homebrew/include -DGL_SILENCE_DEPRECATION
LDFLAGS = -L/opt/homebrew/lib -lglfw -framework OpenGL -lm

SOURCES = src/main.c src/renderer.c src/loader.c src/math_3D.c src/mesh_build.c src/subdivision.c src/physics.c src/floor.c
OBJECTS = $(SOURCES:.c=.o)
OUTPUT = graphix

MODEL ?= cube
DROP ?=
SHOT_DIR ?= var/shots
DEMO_DIR ?= var/demo
BENCH_DIR ?= var/bench

all: $(OUTPUT)

$(OUTPUT): $(OBJECTS)
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

run: $(OUTPUT)
	./$(OUTPUT) $(MODEL)

# renders one frame of MODEL to SHOT_DIR/MODEL.png and exits, or DROP seconds after a drop to SHOT_DIR/MODEL-DROPs.png
shot: $(OUTPUT)
	./scripts/shot.sh $(MODEL) $(SHOT_DIR) $(DROP)

# renders one loop of MODEL with a subdivision sweep in a macos window frame to DEMO_DIR/MODEL.webp, or DROP seconds of a drop to DEMO_DIR/MODEL-drop.webp
demo: $(OUTPUT)
	./scripts/demo.sh $(MODEL) $(DEMO_DIR) $(DROP)

# times subdivision builds and per-level frame times for MODEL, written to BENCH_DIR/MODEL.txt
bench: $(OUTPUT)
	./scripts/bench.sh $(MODEL) $(BENCH_DIR)

clean:
	rm -f $(OBJECTS) $(OUTPUT)

.PHONY: all run shot demo bench clean
