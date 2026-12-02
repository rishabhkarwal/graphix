CC = clang
# glfw only opens the window, so it pulls in no graphics api headers
CFLAGS = -Wall -Wextra -O2 -std=c99 -I/opt/homebrew/include -DGLFW_INCLUDE_NONE
# the renderer is objective-c, as metal and the window layer have no c interface
OBJCFLAGS = -Wall -Wextra -O2 -fobjc-arc -I/opt/homebrew/include
LDFLAGS = -L/opt/homebrew/lib -lglfw -framework Metal -framework MetalFX -framework QuartzCore -framework AppKit -lm

SOURCES = src/main.c src/loader.c src/math_3D.c src/mesh_build.c src/subdivision.c src/physics.c src/floor.c
OBJC_SOURCES = src/renderer.m
OBJECTS = $(SOURCES:.c=.o) $(OBJC_SOURCES:.m=.o)
OUTPUT = graphix
SHADER_SOURCES = src/shaders.metal
# the renderer loads this from the working directory, as it loads models
SHADER_LIBRARY = graphix.metallib

MODEL ?= cube
DROP ?=
TRACE ?=
MATERIAL ?=
COLOUR ?=
SHOT_DIR ?= var/shots
DEMO_DIR ?= var/demo
BENCH_DIR ?= var/bench

all: $(OUTPUT) $(SHADER_LIBRARY)

$(OUTPUT): $(OBJECTS)
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.m
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(SHADER_LIBRARY): $(SHADER_SOURCES)
	xcrun -sdk macosx metal -Wall -Werror -O2 $(SHADER_SOURCES) -o $@

run: $(OUTPUT) $(SHADER_LIBRARY)
	./$(OUTPUT) $(MODEL)

# renders one frame of MODEL to SHOT_DIR/MODEL.png and exits, or DROP seconds after a drop to SHOT_DIR/MODEL-DROPs.png
# with TRACE, path traces that many samples per pixel in MATERIAL and COLOUR, named with -trace and both
shot: $(OUTPUT) $(SHADER_LIBRARY)
	GRAPHIX_TRACE_SAMPLES="$(TRACE)" GRAPHIX_MATERIAL="$(MATERIAL)" GRAPHIX_COLOUR="$(COLOUR)" ./scripts/shot.sh $(MODEL) $(SHOT_DIR) $(DROP)

# renders one loop of MODEL with a subdivision sweep in a macos window frame to DEMO_DIR/MODEL.webp, or DROP seconds of a drop to DEMO_DIR/MODEL-drop.webp
demo: $(OUTPUT) $(SHADER_LIBRARY)
	./scripts/demo.sh $(MODEL) $(DEMO_DIR) $(DROP)

# times subdivision builds and per-level frame times for MODEL, written to BENCH_DIR/MODEL.txt
bench: $(OUTPUT) $(SHADER_LIBRARY)
	./scripts/bench.sh $(MODEL) $(BENCH_DIR)

clean:
	rm -f $(OBJECTS) $(OUTPUT) $(SHADER_LIBRARY)

.PHONY: all run shot demo bench clean
