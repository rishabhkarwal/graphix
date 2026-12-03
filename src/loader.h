#ifndef LOADER_H
#define LOADER_H

#include "types.h"

// parses obj file into a mesh
mesh load_obj(const char *filename);

// shifts points so the mesh revolves around the origin
void centre(mesh *m);

// scales points so the mesh reaches the given radius from the origin
void scale_to_radius(mesh *m, float radius);

// frees allocated memory
void free_mesh(mesh *m);

#endif
