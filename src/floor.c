#include "floor.h"
#include "renderer.h"
#include <stdio.h>
#include <stdlib.h>

#define FLOOR_CORNER_COUNT 4
#define FLOOR_TRIANGLE_COUNT 2
#define GRID_AXIS_COUNT 2
#define LINE_END_COUNT 2

// uploads a square floor at the given height as two triangles, with grid lines lifted above it, and returns its gpu mesh id
int upload_floor_mesh(float height, float half_size, float grid_spacing, float grid_lift) {
    int lines_per_axis = (int)(2.0f * half_size / grid_spacing) + 1;
    int line_count = GRID_AXIS_COUNT * lines_per_axis;
    int point_count = FLOOR_CORNER_COUNT + line_count * LINE_END_COUNT;

    point *points = malloc((size_t)point_count * sizeof(point));
    edge *edges = malloc((size_t)line_count * sizeof(edge));
    if (!points || !edges) {
        free(points);
        free(edges);
        fprintf(stderr, "error: could not allocate a floor of %d grid lines\n", line_count);
        return -1;
    }

    // corners run so each triangle's normal points up and it winds clockwise seen from above
    points[0] = (point){-half_size, height, -half_size, 1.0f};
    points[1] = (point){-half_size, height, half_size, 1.0f};
    points[2] = (point){half_size, height, half_size, 1.0f};
    points[3] = (point){half_size, height, -half_size, 1.0f};
    triangle triangles[FLOOR_TRIANGLE_COUNT] = {{0, 1, 2}, {0, 2, 3}};

    // lines sit above the surface so the depth test keeps them in front of it
    float line_height = height + grid_lift;
    int next = FLOOR_CORNER_COUNT;
    for (int i = 0; i < lines_per_axis; i++) {
        float offset = -half_size + grid_spacing * (float)i;
        points[next] = (point){offset, line_height, -half_size, 1.0f};
        points[next + 1] = (point){offset, line_height, half_size, 1.0f};
        edges[GRID_AXIS_COUNT * i] = (edge){next, next + 1};
        points[next + 2] = (point){-half_size, line_height, offset, 1.0f};
        points[next + 3] = (point){half_size, line_height, offset, 1.0f};
        edges[GRID_AXIS_COUNT * i + 1] = (edge){next + 2, next + 3};
        next += GRID_AXIS_COUNT * LINE_END_COUNT;
    }

    int mesh_id = renderer_upload_mesh(points, point_count, triangles, FLOOR_TRIANGLE_COUNT, edges, line_count);
    free(points);
    free(edges);
    if (mesh_id < 0) fprintf(stderr, "error: could not upload the floor mesh\n");
    return mesh_id;
}
