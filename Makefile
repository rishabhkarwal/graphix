CC = clang
# apple deprecated opengl in 10.14; silencing it keeps real -Wall -Wextra hits visible
CFLAGS = -Wall -Wextra -O2 -std=c99 -I/opt/homebrew/include -DGL_SILENCE_DEPRECATION
LDFLAGS = -L/opt/homebrew/lib -lglfw -framework OpenGL -lm

SOURCES = src/main.c src/renderer.c src/loader.c src/math_3D.c src/mesh_build.c src/subdivision.c
OBJECTS = $(SOURCES:.c=.o)
OUTPUT = graphix

MODEL ?= cube
SHOT_DIR ?= var/shots
GIF_DIR ?= var/gifs

all: $(OUTPUT)

$(OUTPUT): $(OBJECTS)
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

run: $(OUTPUT)
	./$(OUTPUT) $(MODEL)

# renders one frame of MODEL to SHOT_DIR/MODEL.png and exits
shot: $(OUTPUT)
	./scripts/shot.sh $(MODEL) $(SHOT_DIR)

# screen records one loop of MODEL with a subdivision sweep to GIF_DIR/MODEL.gif
gif: $(OUTPUT)
	./scripts/gif.sh $(MODEL) $(GIF_DIR)

clean:
	rm -f $(OBJECTS) $(OUTPUT)

.PHONY: all run shot gif clean
