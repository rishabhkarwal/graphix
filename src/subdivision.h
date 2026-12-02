#ifndef SUBDIVISION_H
#define SUBDIVISION_H

#include "mesh_build.h"

#define MAX_SUBDIVISION_LEVEL 7

// every level built so far, level 0 being the loaded mesh
typedef struct {
    mesh_buffers levels[MAX_SUBDIVISION_LEVEL + 1];
    int built_count;
} subdivision_cache;

int init_subdivision_cache(const mesh *source, subdivision_cache *cache);
int ensure_subdivision_level(subdivision_cache *cache, int level);
const mesh_buffers *subdivision_level_buffers(const subdivision_cache *cache, int level);
void free_subdivision_cache(subdivision_cache *cache);

#endif
