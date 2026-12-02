#ifndef RENDERER_H
#define RENDERER_H

#include "types.h"

// window points from the view centre per unit of camera x or y at unit depth
#define RENDERER_PROJECTION_SCALE 800.0f
// camera depth beyond which nothing is drawn
#define RENDERER_FAR_DEPTH 200.0f

// window properties
int init_renderer(int width, int height, const char *title);
void quit_renderer(void);
int events_quit(void);
int key_down(int key);
int get_left_mouse_drag_delta(float *out_delta_x, float *out_delta_y);
int get_right_mouse_drag_delta(float *out_delta_x, float *out_delta_y);
float get_scroll_offset(void);
void get_cursor_offset(float *out_x, float *out_y);
void renderer_show_colour_panel(int r, int g, int b);
void renderer_picked_colour(int out_rgb[3]);
int renderer_capture_framebuffer_ppm(const char *path);
void renderer_framebuffer_size(int *out_width, int *out_height);
int renderer_begin_gpu_timer(void);
double renderer_end_gpu_timer_ms(void);

int renderer_upload_mesh(
    const point *positions,
    int point_count,
    const triangle *triangles,
    int triangle_count,
    const edge *edges,
    int edge_count
);
void renderer_free_gpu_mesh(int mesh_id);
void renderer_draw_mesh(
    int mesh_id,
    const float *model_to_camera,
    float pan_x,
    float pan_y,
    float light_camera_x,
    float light_camera_y,
    float light_camera_z,
    int wireframe,
    int base_r,
    int base_g,
    int base_b,
    int wire_r,
    int wire_g,
    int wire_b,
    float fade_start,
    float fade_end
);
void renderer_draw_shadow(int mesh_id, const float *model_to_camera, float alpha);

// path-traced surface materials, matched by src/shaders.metal
#define RENDERER_MATERIAL_MATTE 0
#define RENDERER_MATERIAL_PLASTIC 1
#define RENDERER_MATERIAL_METAL 2
#define RENDERER_MATERIAL_GLASS 3
#define RENDERER_MATERIAL_COUNT 4

void renderer_trace_mesh(int mesh_id, const float *model_to_camera, int material, int r, int g, int b);
void renderer_trace_floor(int mesh_id, const float *world_to_camera, float grid_spacing, int r, int g, int b, int grid_r, int grid_g, int grid_b, float fade_start, float fade_end);
void renderer_trace_for_snapshot(int samples);
// with backdrop_b set, camera rays that miss show the background colour instead of the sky, which still lights the scene
int renderer_trace_frame(float light_camera_x, float light_camera_y, float light_camera_z, float up_camera_x, float up_camera_y, float up_camera_z, int backdrop_b);

// frame functions
void fill_background(int r, int g, int b);
void update_display(void);

#endif
