#include "subdivision.h"
#include <stdio.h>

// prints the size of one subdivision level
static void print_subdivision_level(int level, const mesh_buffers *buffers) {
    printf(
        "subdivision level %d: %d vertices, %d triangles\n",
        level,
        buffers->point_count,
        buffers->triangle_count
    );
}

// builds level 0 from the loaded mesh
int init_subdivision_cache(const mesh *source, subdivision_cache *cache) {
    *cache = (subdivision_cache){0};
    for (int i = 0; i <= MAX_SUBDIVISION_LEVEL; i++) {
        cache->levels[i].gpu_mesh_id = -1;
    }

    if (!build_mesh_buffers(source, &cache->levels[0])) return 0;
    cache->built_count = 1;
    print_subdivision_level(0, &cache->levels[0]);
    return 1;
}

// builds every missing level up to the requested one, keeping earlier levels cached
int ensure_subdivision_level(subdivision_cache *cache, int level) {
    if (level < 0 || level > MAX_SUBDIVISION_LEVEL) return 0;

    while (cache->built_count <= level) {
        int next_level = cache->built_count;
        mesh_buffers *next = &cache->levels[next_level];

        if (!build_subdivided_mesh_buffers(&cache->levels[next_level - 1], next)) {
            free_mesh_buffers(next);
            fprintf(stderr, "error: subdivision level %d could not be built\n", next_level);
            return 0;
        }

        cache->built_count++;
        print_subdivision_level(next_level, next);
    }

    return 1;
}

// returns the buffers for a level, falling back to the highest built one
const mesh_buffers *subdivision_level_buffers(const subdivision_cache *cache, int level) {
    if (level >= cache->built_count) level = cache->built_count - 1;
    if (level < 0) level = 0;
    return &cache->levels[level];
}

// frees cpu and gpu resources for every built level
void free_subdivision_cache(subdivision_cache *cache) {
    for (int i = 0; i <= MAX_SUBDIVISION_LEVEL; i++) {
        free_mesh_buffers(&cache->levels[i]);
    }
    cache->built_count = 0;
}
