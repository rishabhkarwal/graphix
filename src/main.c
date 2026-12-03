#include "renderer.h"
#include "loader.h"
#include "math_3D.h"
#include "subdivision.h"
#include "physics.h"
#include "floor.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <GLFW/glfw3.h>

#define WINDOW_WIDTH 600
#define WINDOW_HEIGHT 600
#define MODEL_PATH_BUFFER_SIZE 256
#define DEFAULT_MODEL_NAME "cube"
#define MODEL_PATH_FORMAT "models/%s.obj"
#define AUTOSHOT_ENV_VAR "GRAPHIX_AUTOSHOT_PPM"
#define RECORD_ENV_VAR "GRAPHIX_RECORD_DIR"
#define RECORD_FPS 25
#define RECORD_PATH_BUFFER_SIZE 512
#define RECORD_FRAME_FORMAT "%s/frame_%04d.ppm"
#define RECORD_FPS_FORMAT "%s/fps.txt"
#define SPEED_FRACTION_SCALE 1000
#define BENCH_ENV_VAR "GRAPHIX_BENCH"
#define BENCH_WARMUP_FRAMES 50
#define BENCH_FRAMES 1000
#define MS_PER_SECOND 1000.0
#define DROP_ENV_VAR "GRAPHIX_DROP_SECONDS"
#define TRACE_SAMPLES_ENV_VAR "GRAPHIX_TRACE_SAMPLES"
#define MATERIAL_ENV_VAR "GRAPHIX_MATERIAL"
#define COLOUR_ENV_VAR "GRAPHIX_COLOUR"

#define PI 3.14159265359f
#define TAU (2.0f * PI)

// every model is scaled to this radius, so the camera, floor and physics see one size whatever units the file uses
#define MODEL_RADIUS 2.0f
#define MIN_CAMERA_DISTANCE_PADDING 0.1f
#define MIN_CAMERA_ORBIT_DISTANCE 8.0f
// the camera moves at most this many default view distances from the model
#define MAX_CAMERA_DISTANCE_FACTOR 4.0f
// and keeps the model within this share of the far depth, so the floor beneath it has not yet faded out
#define MAX_CAMERA_FAR_FRACTION 0.5f
// the drop camera stays this far above the floor, beyond the near plane, so it never sees under the world
#define CAMERA_FLOOR_CLEARANCE_RADII 0.1f
#define LIGHT_DISTANCE_OFFSET 0.5f

#define INITIAL_MODEL_ANGLE_X 0.5f
#define INITIAL_MODEL_ANGLE_Y 0.5f
#define INITIAL_MODEL_ANGLE_Z 0.0f

#define CAMERA_MOVE_SPEED 6.0f
#define CAMERA_ZOOM_SPEED 0.5f
#define MOUSE_LOOK_SENSITIVITY 0.0025f
#define MODEL_TURN_SENSITIVITY 0.01f
#define MODEL_MOVE_SPEED 3.0f
#define DRAG_SMOOTHING_SECONDS 0.05f
#define SPIN_SETTLE_SECONDS 1.0f
#define MIN_FRAME_SECONDS 0.001f
#define MIN_GRAB_DEPTH 0.05f
#define MAX_CAMERA_PITCH_FACTOR 0.49f

#define MODEL_ROTATE_SPEED_X 0.5f
#define MODEL_ROTATE_SPEED_Y 1.0f
#define MODEL_ROTATE_SPEED_Z 0.5f

#define MODEL_TO_CAMERA_ARRAY_SIZE 16

// drop mode lengths are in model radii, so every model gets the same framing; the radius stands for 0.5 m
#define MODEL_RADIUS_METRES 0.5f
#define FLOOR_DEPTH_RADII 2.5f
#define FLOOR_HALF_SIZE_RADII 50.0f
#define FLOOR_FADE_START_RADII 15.0f
#define FLOOR_FADE_END_RADII 45.0f
#define NO_FADE 0.0f
#define FLOOR_FADE_FAR_FRACTION 0.95f
#define FLOOR_GRID_SPACING_RADII 1.0f
#define FLOOR_GRID_LIFT_RADII 0.02f
#define SHADOW_LIFT_RADII 0.008f
#define SHADOW_MAX_ALPHA 0.6f
#define SHADOW_FADE_RADII 4.0f
#define DROP_LIGHT_DISTANCE_RADII 40.0f
#define DROP_CAMERA_DISTANCE_RADII 7.0f
#define DROP_CAMERA_TARGET_RADII 1.0f
#define DROP_CAMERA_PITCH (-0.35f)
#define SPIN_SAMPLE_SECONDS 0.01f
#define SPIN_EPSILON 0.0000001f
#define HALF 0.5f
#define ZERO_PAN_OFFSET 0.0f

static const int BACKGROUND_RGB[3] = {0, 0, 0};
static const int ACCENT_RGB[3] = {255, 255, 255};
static const int FACE_BASE_RGB[3] = {200, 200, 200};
static const int FLOOR_RGB[3] = {60, 60, 60};
static const int GRID_RGB[3] = {110, 110, 110};

static const char *const MATERIAL_NAMES[RENDERER_MATERIAL_COUNT] = {"matte", "plastic", "metal", "glass"};

// a named model colour the c key steps through when tracing
typedef struct {
    const char *name;
    int rgb[3];
} colour_preset;

static const colour_preset COLOUR_PRESETS[] = {
    {"grey", {200, 200, 200}},
    {"red", {200, 40, 40}},
    {"blue", {40, 90, 200}},
    {"gold", {230, 170, 60}},
    {"green", {50, 170, 90}}
};
#define COLOUR_PRESET_COUNT ((int)(sizeof(COLOUR_PRESETS) / sizeof(COLOUR_PRESETS[0])))

// the colour index of a model colour picked in the colour panel rather than a preset
#define COLOUR_PICKED (-1)

// how the model looks when path traced
typedef struct {
    int material;
    int colour;
    int picked_rgb[3];
} trace_look;

// returns the traced model colour as 0-255 rgb
static const int *trace_look_rgb(const trace_look *look) {
    return look->colour == COLOUR_PICKED ? look->picked_rgb : COLOUR_PRESETS[look->colour].rgb;
}

// returns the name the console shows for the traced model colour
static const char *trace_look_colour_name(const trace_look *look) {
    return look->colour == COLOUR_PICKED ? "picked" : COLOUR_PRESETS[look->colour].name;
}

static const point WORLD_UP = {0.0f, 1.0f, 0.0f, 0.0f};
static const point FORWARD_FALLBACK = {0.0f, 0.0f, 1.0f, 0.0f};
static const point RIGHT_FALLBACK = {1.0f, 0.0f, 0.0f, 0.0f};
static const point CAMERA_CLAMP_FALLBACK = {0.0f, 0.0f, -1.0f, 0.0f};
static const point ORIGIN_POSITION = {0.0f, 0.0f, 0.0f, 1.0f};
static const point NO_SPIN = {0.0f, 0.0f, 0.0f, 0.0f};
static const quaternion NO_TURN = {1.0f, 0.0f, 0.0f, 0.0f};
static const point DEFAULT_CAMERA_FORWARD = {0.0f, 0.0f, 1.0f, 0.0f};
static const point TOWARDS_DROP_LIGHT = {-0.4f, 1.0f, -0.3f, 0.0f};

// the floor and shadow drawn around a dropped model
typedef struct {
    int floor_mesh_id;
    int shadow_mesh_id;
    mat4 shadow_matrix;
    float shadow_alpha;
    float grid_spacing;
    float fade_start;
    float fade_end;
} drop_stage;

// draws frame number frame of a recording described by context
typedef void (*frame_drawer)(int frame, const void *context);

// what the spin demo recording needs to draw any of its frames
typedef struct {
    subdivision_cache *subdivisions;
    int frame_count;
    int top_level;
    double loop_seconds;
    point camera_position;
    point light_world_position;
} spin_recording;

// one frame of a drop recording: where the body is, where the camera follows it and how dark its shadow is
typedef struct {
    mat4 model_matrix;
    point camera_position;
    float shadow_alpha;
} drop_frame;

// what the drop recording needs to draw any of its frames
typedef struct {
    const drop_frame *frames;
    int gpu_mesh_id;
    point camera_forward;
    point light_world_position;
    drop_stage stage;
} drop_recording;

// draws one mesh with the given model and camera matrices in shaded or wireframe mode
static void draw_mesh_with(int gpu_mesh_id, int wireframe, const mat4 *model_to_camera, point light_camera_position, const int base_rgb[3], const int wire_rgb[3], float fade_start, float fade_end) {
    float model_to_camera_array[MODEL_TO_CAMERA_ARRAY_SIZE];
    mat4_to_array(model_to_camera, model_to_camera_array);
    renderer_draw_mesh(
        gpu_mesh_id,
        model_to_camera_array,
        ZERO_PAN_OFFSET,
        ZERO_PAN_OFFSET,
        light_camera_position.x,
        light_camera_position.y,
        light_camera_position.z,
        wireframe,
        base_rgb[0],
        base_rgb[1],
        base_rgb[2],
        wire_rgb[0],
        wire_rgb[1],
        wire_rgb[2],
        fade_start,
        fade_end
    );
}

// clears the frame and draws one mesh with the given model matrix from the given camera, on the drop stage if one is given;
// with a trace look the shaded view is path traced, and the return is the samples per pixel so far, or -1 on failure
static int draw_scene(
    int gpu_mesh_id,
    int wireframe,
    const mat4 *model_matrix,
    point camera_position,
    point camera_forward,
    point light_world_position,
    const drop_stage *stage,
    const trace_look *look
) {
    // wipe previous frame with solid colour
    fill_background(BACKGROUND_RGB[0], BACKGROUND_RGB[1], BACKGROUND_RGB[2]);

    mat4 view_matrix = build_look_at_matrix(
        camera_position,
        (point){
            camera_position.x + camera_forward.x,
            camera_position.y + camera_forward.y,
            camera_position.z + camera_forward.z,
            1.0f
        }
    );
    mat4 model_to_camera = mat4_multiply(&view_matrix, model_matrix);
    // the floor recentres under the camera by whole grid cells, so it never runs out and its lines stay put in the world
    mat4 floor_to_camera = view_matrix;
    if (stage) {
        point floor_centre = {
            roundf(camera_position.x / stage->grid_spacing) * stage->grid_spacing,
            0.0f,
            roundf(camera_position.z / stage->grid_spacing) * stage->grid_spacing,
            1.0f
        };
        mat4 floor_to_world = build_rigid_transform_matrix(NO_TURN, floor_centre, ORIGIN_POSITION);
        floor_to_camera = mat4_multiply(&view_matrix, &floor_to_world);
    }
    point light_camera_position = (point){
        view_matrix.m[0][0] * light_world_position.x + view_matrix.m[0][1] * light_world_position.y + view_matrix.m[0][2] * light_world_position.z + view_matrix.m[0][3] * light_world_position.w,
        view_matrix.m[1][0] * light_world_position.x + view_matrix.m[1][1] * light_world_position.y + view_matrix.m[1][2] * light_world_position.z + view_matrix.m[1][3] * light_world_position.w,
        view_matrix.m[2][0] * light_world_position.x + view_matrix.m[2][1] * light_world_position.y + view_matrix.m[2][2] * light_world_position.z + view_matrix.m[2][3] * light_world_position.w,
        view_matrix.m[3][0] * light_world_position.x + view_matrix.m[3][1] * light_world_position.y + view_matrix.m[3][2] * light_world_position.z + view_matrix.m[3][3] * light_world_position.w
    };

    if (look && !wireframe) {
        float floor_array[MODEL_TO_CAMERA_ARRAY_SIZE];
        float model_to_camera_array[MODEL_TO_CAMERA_ARRAY_SIZE];
        mat4_to_array(&floor_to_camera, floor_array);
        mat4_to_array(&model_to_camera, model_to_camera_array);
        // traced light and shadows come from the scene itself, so the planar shadow is left out
        if (stage) {
            renderer_trace_floor(stage->floor_mesh_id, floor_array, stage->grid_spacing,
                FLOOR_RGB[0], FLOOR_RGB[1], FLOOR_RGB[2], GRID_RGB[0], GRID_RGB[1], GRID_RGB[2], stage->fade_start, stage->fade_end);
        }
        const int *rgb = trace_look_rgb(look);
        renderer_trace_mesh(gpu_mesh_id, model_to_camera_array, look->material, rgb[0], rgb[1], rgb[2]);
        // the view matrix has no scale, so its second column is world up seen from the camera
        return renderer_trace_frame(
            light_camera_position.x, light_camera_position.y, light_camera_position.z,
            view_matrix.m[0][1], view_matrix.m[1][1], view_matrix.m[2][1],
            stage != NULL
        );
    }

    if (stage) {
        if (!wireframe) draw_mesh_with(stage->floor_mesh_id, 0, &floor_to_camera, light_camera_position, FLOOR_RGB, GRID_RGB, stage->fade_start, stage->fade_end);
        draw_mesh_with(stage->floor_mesh_id, 1, &floor_to_camera, light_camera_position, FLOOR_RGB, GRID_RGB, stage->fade_start, stage->fade_end);
    }

    draw_mesh_with(gpu_mesh_id, wireframe, &model_to_camera, light_camera_position, FACE_BASE_RGB, ACCENT_RGB, NO_FADE, NO_FADE);

    // the shadow goes last so it blends over the floor and grid, and the model's depth hides what lies behind it
    if (stage && !wireframe) {
        mat4 shadow_to_world = mat4_multiply(&stage->shadow_matrix, model_matrix);
        mat4 shadow_to_camera = mat4_multiply(&view_matrix, &shadow_to_world);
        float shadow_to_camera_array[MODEL_TO_CAMERA_ARRAY_SIZE];
        mat4_to_array(&shadow_to_camera, shadow_to_camera_array);
        renderer_draw_shadow(stage->shadow_mesh_id, shadow_to_camera_array, stage->shadow_alpha);
    }
    return 0;
}

// returns the greatest common divisor of two non-negative integers
static long greatest_common_divisor(long a, long b) {
    while (b != 0) {
        long remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

// returns seconds until every spin is back at its start, one turn over the gcd of the speeds in rad/s
static double rotation_loop_seconds(void) {
    long speeds[] = {
        labs(lround(MODEL_ROTATE_SPEED_X * SPEED_FRACTION_SCALE)),
        labs(lround(MODEL_ROTATE_SPEED_Y * SPEED_FRACTION_SCALE)),
        labs(lround(MODEL_ROTATE_SPEED_Z * SPEED_FRACTION_SCALE))
    };
    long divisor = 0;
    for (int i = 0; i < (int)(sizeof(speeds) / sizeof(speeds[0])); i++) {
        divisor = greatest_common_divisor(divisor, speeds[i]);
    }
    if (divisor == 0) return 0.0;
    return (double)TAU * SPEED_FRACTION_SCALE / (double)divisor;
}

// draws one level of the mesh at the spin angles reached after the given seconds
static void draw_loop_frame(
    const subdivision_cache *subdivisions,
    int level,
    int wireframe,
    double seconds,
    point camera_position,
    point light_world_position
) {
    mat4 model_matrix = build_transform_matrix(
        (float)fmod(INITIAL_MODEL_ANGLE_X + MODEL_ROTATE_SPEED_X * seconds, TAU),
        (float)fmod(INITIAL_MODEL_ANGLE_Y + MODEL_ROTATE_SPEED_Y * seconds, TAU),
        (float)fmod(INITIAL_MODEL_ANGLE_Z + MODEL_ROTATE_SPEED_Z * seconds, TAU),
        ORIGIN_POSITION
    );
    draw_scene(
        subdivision_level_buffers(subdivisions, level)->gpu_mesh_id,
        wireframe,
        &model_matrix,
        camera_position,
        DEFAULT_CAMERA_FORWARD,
        light_world_position,
        NULL,
        NULL
    );
}

// draws one frame of the demo: shaded level 0, wireframe 0 up to the top level, then shaded back down
static void draw_demo_frame(
    const subdivision_cache *subdivisions,
    int frame,
    int frame_count,
    int top_level,
    double loop_seconds,
    point camera_position,
    point light_world_position
) {
    // every level gets one wireframe and one shaded slot of equal length; the demo opens half a slot in
    int slot_count = 2 * top_level + 2;
    int slot = (int)floor((double)frame * slot_count / frame_count + 0.5) % slot_count;
    int level = 0;
    int wireframe = 0;
    if (slot > 0 && slot <= top_level + 1) {
        level = slot - 1;
        wireframe = 1;
    } else if (slot > top_level + 1) {
        level = slot_count - slot;
    }

    // time steps by loop over frame count, so the last frame leads exactly into the first
    draw_loop_frame(subdivisions, level, wireframe, loop_seconds * frame / frame_count, camera_position, light_world_position);
}

// renders frame_count frames from draw to numbered ppm frames in dir, with the fps the title bar would show in fps.txt
static int record_frames(const char *dir, int frame_count, frame_drawer draw, const void *context) {
    int *rendered = calloc((size_t)frame_count, sizeof(int));
    double *elapsed = calloc((size_t)frame_count, sizeof(double));
    if (!rendered || !elapsed) {
        free(rendered);
        free(elapsed);
        fprintf(stderr, "error: could not allocate fps samples for %d frames\n", frame_count);
        return 0;
    }

    // measure live fps by redrawing each frame for one frame of wall time, before any capture slows it
    for (int i = 0; i < frame_count; i++) {
        double start = glfwGetTime();
        double now = start;
        do {
            if (events_quit()) {
                free(rendered);
                free(elapsed);
                fprintf(stderr, "error: recording stopped before the fps pass finished\n");
                return 0;
            }
            draw(i, context);
            update_display();
            rendered[i]++;
            now = glfwGetTime();
        } while (now - start < 1.0 / RECORD_FPS);
        elapsed[i] = now - start;
    }

    char path[RECORD_PATH_BUFFER_SIZE];
    snprintf(path, sizeof(path), RECORD_FPS_FORMAT, dir);
    FILE *fps_file = fopen(path, "w");
    if (!fps_file) {
        free(rendered);
        free(elapsed);
        fprintf(stderr, "error: could not open '%s'\n", path);
        return 0;
    }

    // the title updates once a second, so each second shows the rate of the second before it, wrapping at the loop
    int second_count = (frame_count + RECORD_FPS - 1) / RECORD_FPS;
    int ok = 1;
    for (int i = 0; i < frame_count && ok; i++) {
        int previous = (i / RECORD_FPS + second_count - 1) % second_count;
        int first = previous * RECORD_FPS;
        int last = first + RECORD_FPS < frame_count ? first + RECORD_FPS : frame_count;
        long previous_rendered = 0;
        double previous_elapsed = 0.0;
        for (int j = first; j < last; j++) {
            previous_rendered += rendered[j];
            previous_elapsed += elapsed[j];
        }

        if (events_quit()) {
            fprintf(stderr, "error: recording stopped before the capture pass finished\n");
            ok = 0;
            break;
        }
        draw(i, context);
        snprintf(path, sizeof(path), RECORD_FRAME_FORMAT, dir, i);
        if (!renderer_capture_framebuffer_ppm(path)) {
            fprintf(stderr, "error: failed to save frame to %s\n", path);
            ok = 0;
            break;
        }
        fprintf(fps_file, "%.0f\n", previous_rendered / previous_elapsed);
        update_display();
    }

    if (fclose(fps_file) != 0) {
        fprintf(stderr, "error: could not write fps list in '%s'\n", dir);
        ok = 0;
    }
    free(rendered);
    free(elapsed);
    return ok;
}

// draws one frame of the spin demo from its spin_recording
static void draw_spin_recording_frame(int frame, const void *context) {
    const spin_recording *recording = context;
    draw_demo_frame(
        recording->subdivisions,
        frame,
        recording->frame_count,
        recording->top_level,
        recording->loop_seconds,
        recording->camera_position,
        recording->light_world_position
    );
}

// renders one exact rotation loop with a subdivision sweep to numbered ppm frames in dir
static int record_demo(
    const char *dir,
    subdivision_cache *subdivisions,
    point camera_position,
    point light_world_position
) {
    spin_recording recording = {subdivisions, 0, 0, rotation_loop_seconds(), camera_position, light_world_position};
    if (recording.loop_seconds <= 0.0) {
        fprintf(stderr, "error: the model does not rotate, so there is no loop to record\n");
        return 0;
    }

    while (recording.top_level < MAX_SUBDIVISION_LEVEL && ensure_subdivision_level(subdivisions, recording.top_level + 1)) {
        recording.top_level++;
    }
    recording.frame_count = (int)lround(recording.loop_seconds * RECORD_FPS);

    if (!record_frames(dir, recording.frame_count, draw_spin_recording_frame, &recording)) return 0;
    printf("recorded %d frames over a %.3f s loop, top level %d\n", recording.frame_count, recording.loop_seconds, recording.top_level);
    return 1;
}

// orders two frame times for qsort
static int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// times every subdivision build, then draws each level shaded and in wireframe over one rotation loop and prints gpu and wall frame times
static int run_benchmark(
    subdivision_cache *subdivisions,
    point camera_position,
    point light_world_position
) {
    double loop_seconds = rotation_loop_seconds();
    int framebuffer_width = 0;
    int framebuffer_height = 0;
    renderer_framebuffer_size(&framebuffer_width, &framebuffer_height);
    printf("framebuffer %dx%d px, %d warm-up and %d timed frames per case\n", framebuffer_width, framebuffer_height, BENCH_WARMUP_FRAMES, BENCH_FRAMES);

    int top_level = 0;
    while (top_level < MAX_SUBDIVISION_LEVEL) {
        double start = glfwGetTime();
        if (!ensure_subdivision_level(subdivisions, top_level + 1)) break;
        top_level++;
        printf("build level %d: %.1f ms\n", top_level, (glfwGetTime() - start) * MS_PER_SECOND);
    }

    double *frame_ms = malloc(BENCH_FRAMES * sizeof(double));
    if (!frame_ms) {
        fprintf(stderr, "error: could not allocate %d frame times\n", BENCH_FRAMES);
        return 0;
    }

    for (int level = 0; level <= top_level; level++) {
        for (int wireframe = 0; wireframe <= 1; wireframe++) {
            // throughput pass: frames per second of wall time, as the title bar shows, after warm-up fills the gpu queue
            double start = 0.0;
            for (int i = -BENCH_WARMUP_FRAMES; i < BENCH_FRAMES; i++) {
                if (i == 0) start = glfwGetTime();
                if (events_quit()) {
                    free(frame_ms);
                    fprintf(stderr, "error: benchmark stopped before it finished\n");
                    return 0;
                }
                int frame = i < 0 ? i + BENCH_WARMUP_FRAMES : i;
                draw_loop_frame(subdivisions, level, wireframe, loop_seconds * frame / BENCH_FRAMES, camera_position, light_world_position);
                update_display();
            }
            double wall_ms = (glfwGetTime() - start) * MS_PER_SECOND / BENCH_FRAMES;

            // gpu pass: each draw timed on the gpu; waiting for each result stalls the queue, so wall time comes from the pass above
            for (int i = 0; i < BENCH_FRAMES; i++) {
                if (events_quit()) {
                    free(frame_ms);
                    fprintf(stderr, "error: benchmark stopped before it finished\n");
                    return 0;
                }
                if (!renderer_begin_gpu_timer()) {
                    free(frame_ms);
                    return 0;
                }
                draw_loop_frame(subdivisions, level, wireframe, loop_seconds * i / BENCH_FRAMES, camera_position, light_world_position);
                frame_ms[i] = renderer_end_gpu_timer_ms();
                update_display();
            }
            qsort(frame_ms, BENCH_FRAMES, sizeof(double), compare_doubles);
            double gpu_median_ms = (frame_ms[BENCH_FRAMES / 2 - 1] + frame_ms[BENCH_FRAMES / 2]) / 2.0;

            printf(
                "level %d %-9s %8d triangles: gpu median %.3f ms, wall %.3f ms per frame, %.0f fps\n",
                level,
                wireframe ? "wireframe" : "shaded",
                subdivision_level_buffers(subdivisions, level)->triangle_count,
                gpu_median_ms,
                wall_ms,
                MS_PER_SECOND / wall_ms
            );
        }
    }

    free(frame_ms);
    return 1;
}

// returns the world angular velocity in rad/s of the spin at the given angles, from the orientations half a sample either side
static point spin_angular_velocity(float angle_x, float angle_y, float angle_z) {
    float half_sample = SPIN_SAMPLE_SECONDS * HALF;
    quaternion before = quaternion_from_euler(
        angle_x - MODEL_ROTATE_SPEED_X * half_sample,
        angle_y - MODEL_ROTATE_SPEED_Y * half_sample,
        angle_z - MODEL_ROTATE_SPEED_Z * half_sample
    );
    quaternion after = quaternion_from_euler(
        angle_x + MODEL_ROTATE_SPEED_X * half_sample,
        angle_y + MODEL_ROTATE_SPEED_Y * half_sample,
        angle_z + MODEL_ROTATE_SPEED_Z * half_sample
    );

    // the left-side difference is the turn in world space, which is how the body integrates its spin
    quaternion turn = quaternion_multiply(after, quaternion_conjugate(before));
    if (turn.w < 0.0f) turn = (quaternion){-turn.w, -turn.x, -turn.y, -turn.z};
    float sine = sqrtf(turn.x * turn.x + turn.y * turn.y + turn.z * turn.z);
    if (sine <= SPIN_EPSILON) return (point){0.0f, 0.0f, 0.0f, 0.0f};
    float scale = 2.0f * atan2f(sine, turn.w) / (sine * SPIN_SAMPLE_SECONDS);
    return (point){turn.x * scale, turn.y * scale, turn.z * scale, 0.0f};
}

// returns how far the camera may move from the model, a few default view distances but within reach of the far depth
static float maximum_camera_distance(float default_distance, float model_radius) {
    float far_limit = RENDERER_FAR_DEPTH * MAX_CAMERA_FAR_FRACTION - model_radius;
    return fmaxf(default_distance, fminf(default_distance * MAX_CAMERA_DISTANCE_FACTOR, far_limit));
}

// returns the drop mode camera position, pitched down at a point below the model centre
static point drop_camera_position(float model_radius) {
    float distance = DROP_CAMERA_DISTANCE_RADII * model_radius;
    return (point){
        0.0f,
        -DROP_CAMERA_TARGET_RADII * model_radius - sinf(DROP_CAMERA_PITCH) * distance,
        -cosf(DROP_CAMERA_PITCH) * distance,
        1.0f
    };
}

// returns the shadow alpha for the body's height, so the shadow fades as the body rises and its height reads from the floor
static float drop_shadow_alpha(const rigid_body *body, float model_radius) {
    float height_above_floor = fmaxf(0.0f, body->position.y - body->floor_height);
    return SHADOW_MAX_ALPHA / (1.0f + height_above_floor / (SHADOW_FADE_RADII * model_radius));
}

// draws one frame of the drop demo from its drop_recording
static void draw_drop_recording_frame(int frame, const void *context) {
    const drop_recording *recording = context;
    drop_stage stage = recording->stage;
    stage.shadow_alpha = recording->frames[frame].shadow_alpha;
    draw_scene(
        recording->gpu_mesh_id,
        0,
        &recording->frames[frame].model_matrix,
        recording->frames[frame].camera_position,
        recording->camera_forward,
        recording->light_world_position,
        &stage,
        NULL
    );
}

// renders the given seconds of a drop from the given spin to numbered ppm frames in dir, stepping the body at its fixed rate
static int record_drop(
    const char *dir,
    double seconds,
    rigid_body *body,
    quaternion orientation,
    point angular_velocity,
    float model_radius,
    point camera_position,
    point light_world_position,
    const drop_stage *stage
) {
    int frame_count = (int)lround(seconds * RECORD_FPS);
    if (frame_count < 1) {
        fprintf(stderr, "error: a drop recording needs at least one frame, so at least %.2f s\n", HALF / RECORD_FPS);
        return 0;
    }
    drop_frame *frames = malloc((size_t)frame_count * sizeof(drop_frame));
    if (!frames) {
        fprintf(stderr, "error: could not allocate %d drop frames\n", frame_count);
        return 0;
    }

    // frames fall between physics steps, so each frame runs the body up to the step nearest its time
    drop_rigid_body(body, orientation, angular_velocity);
    long steps_taken = 0;
    double asleep_seconds = -1.0;
    for (int i = 0; i < frame_count; i++) {
        long target_steps = lround((double)i * PHYSICS_STEPS_PER_SECOND / RECORD_FPS);
        for (; steps_taken < target_steps; steps_taken++) step_rigid_body(body);
        if (body->sleeping && asleep_seconds < 0.0) asleep_seconds = (double)i / RECORD_FPS;
        frames[i].model_matrix = rigid_body_model_matrix(body);
        frames[i].camera_position = (point){
            camera_position.x + body->position.x,
            camera_position.y,
            camera_position.z + body->position.z,
            1.0f
        };
        frames[i].shadow_alpha = drop_shadow_alpha(body, model_radius);
    }

    drop_recording recording = {
        frames,
        stage->shadow_mesh_id,
        (point){0.0f, sinf(DROP_CAMERA_PITCH), cosf(DROP_CAMERA_PITCH), 0.0f},
        light_world_position,
        *stage
    };
    int ok = record_frames(dir, frame_count, draw_drop_recording_frame, &recording);
    free(frames);
    if (!ok) return 0;
    if (asleep_seconds < 0.0) {
        printf("recorded %d frames over %.2f s of a drop, still moving at the end\n", frame_count, (double)frame_count / RECORD_FPS);
    } else {
        printf("recorded %d frames over %.2f s of a drop, at rest from %.2f s\n", frame_count, (double)frame_count / RECORD_FPS, asleep_seconds);
    }
    return 1;
}

// reads the drop seconds for a snapshot from the environment, returning -1 when unset and 0 when invalid
static int read_drop_seconds(double *out_seconds) {
    const char *text = getenv(DROP_ENV_VAR);
    if (!text) return -1;

    char *end = NULL;
    *out_seconds = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(*out_seconds) || *out_seconds < 0.0) {
        fprintf(stderr, "error: %s must be a number of seconds of at least 0, not '%s'\n", DROP_ENV_VAR, text);
        return 0;
    }
    return 1;
}

// reads the traced samples per pixel for a snapshot, returning -1 when unset and 0 when invalid
static int read_trace_samples(int *out_samples) {
    const char *text = getenv(TRACE_SAMPLES_ENV_VAR);
    if (!text || !*text) return -1;

    char *end = NULL;
    long samples = strtol(text, &end, 10);
    if (end == text || *end != '\0' || samples < 1 || samples > INT_MAX) {
        fprintf(stderr, "error: %s must be a whole number of samples of at least 1, not '%s'\n", TRACE_SAMPLES_ENV_VAR, text);
        return 0;
    }
    *out_samples = (int)samples;
    return 1;
}

// reads the traced material and colour names from the environment into look, returning 0 for an unknown name
static int read_trace_look(trace_look *look) {
    const char *material = getenv(MATERIAL_ENV_VAR);
    if (material && *material) {
        int found = -1;
        for (int i = 0; i < RENDERER_MATERIAL_COUNT; i++) {
            if (strcmp(material, MATERIAL_NAMES[i]) == 0) found = i;
        }
        if (found < 0) {
            fprintf(stderr, "error: %s must be matte, plastic, metal or glass, not '%s'\n", MATERIAL_ENV_VAR, material);
            return 0;
        }
        look->material = found;
    }

    const char *colour = getenv(COLOUR_ENV_VAR);
    if (colour && *colour) {
        int found = -1;
        for (int i = 0; i < COLOUR_PRESET_COUNT; i++) {
            if (strcmp(colour, COLOUR_PRESETS[i].name) == 0) found = i;
        }
        if (found < 0) {
            fprintf(stderr, "error: %s must be grey, red, blue, gold or green, not '%s'\n", COLOUR_ENV_VAR, colour);
            return 0;
        }
        look->colour = found;
    }
    return 1;
}

// runs input and rendering for the active model
int main(int argc, char *argv[]) {
    trace_look look = {RENDERER_MATERIAL_MATTE, 0, {0, 0, 0}};
    int trace_target = 0;
    if (read_trace_samples(&trace_target) == 0 || !read_trace_look(&look)) return 1;

    // fall back to a default model if none is given
    const char *model_name = (argc > 1) ? argv[1] : DEFAULT_MODEL_NAME;

    char model_filepath[MODEL_PATH_BUFFER_SIZE];
    snprintf(model_filepath, sizeof(model_filepath), MODEL_PATH_FORMAT, model_name);

    // read model from disk
    mesh loaded_mesh = load_obj(model_filepath);
    if (!loaded_mesh.point_count) return 1;

    // standardise position and size
    centre(&loaded_mesh);
    scale_to_radius(&loaded_mesh, MODEL_RADIUS);

    // keep the camera outside the model bounds to avoid near-plane warping artifacts
    float model_radius = compute_mesh_radius(&loaded_mesh);
    float minimum_camera_distance = model_radius + MIN_CAMERA_DISTANCE_PADDING;

    // set default camera and light distance from the model centre
    float camera_orbit_distance = fmaxf(MIN_CAMERA_ORBIT_DISTANCE, minimum_camera_distance + LIGHT_DISTANCE_OFFSET);
    point default_camera_position = (point){0.0f, 0.0f, -camera_orbit_distance, 1.0f};
    point fixed_world_light_position = (point){0.0f, 0.0f, -camera_orbit_distance, 1.0f};
    float model_angle_x = INITIAL_MODEL_ANGLE_X;
    float model_angle_y = INITIAL_MODEL_ANGLE_Y;
    float model_angle_z = INITIAL_MODEL_ANGLE_Z;

    // set up the display window
    if (!init_renderer(WINDOW_WIDTH, WINDOW_HEIGHT, "Graphix")) return 1;

    subdivision_cache subdivisions;
    if (!init_subdivision_cache(&loaded_mesh, &subdivisions)) {
        free_subdivision_cache(&subdivisions);
        quit_renderer();
        free_mesh(&loaded_mesh);
        fprintf(stderr, "error: failed to build base gpu mesh\n");
        return 1;
    }

    double drop_seconds = 0.0;
    int drop_seconds_given = read_drop_seconds(&drop_seconds);

    // with drop seconds set, the recording is of a drop, made once the floor is ready
    const char *record_dir = getenv(RECORD_ENV_VAR);
    if (record_dir && drop_seconds_given < 0) {
        int recorded = record_demo(record_dir, &subdivisions, default_camera_position, fixed_world_light_position);
        free_subdivision_cache(&subdivisions);
        quit_renderer();
        free_mesh(&loaded_mesh);
        return recorded ? 0 : 1;
    }

    if (getenv(BENCH_ENV_VAR)) {
        int benchmarked = run_benchmark(&subdivisions, default_camera_position, fixed_world_light_position);
        free_subdivision_cache(&subdivisions);
        quit_renderer();
        free_mesh(&loaded_mesh);
        return benchmarked ? 0 : 1;
    }

    // drop mode sets the model on a floor under gravity, lit from high to one side so it casts a shadow
    float floor_height = -FLOOR_DEPTH_RADII * model_radius;
    rigid_body body;
    int body_ready = drop_seconds_given != 0
        && init_rigid_body(&body, &loaded_mesh, floor_height, model_radius / MODEL_RADIUS_METRES);
    int floor_mesh_id = body_ready ? upload_floor_mesh(
        floor_height,
        FLOOR_HALF_SIZE_RADII * model_radius,
        FLOOR_GRID_SPACING_RADII * model_radius,
        FLOOR_GRID_LIFT_RADII * model_radius
    ) : -1;
    if (floor_mesh_id < 0) {
        if (body_ready) free_rigid_body(&body);
        free_subdivision_cache(&subdivisions);
        quit_renderer();
        free_mesh(&loaded_mesh);
        return 1;
    }

    point towards_drop_light = normalise_vector(TOWARDS_DROP_LIGHT, WORLD_UP);
    point drop_light_world_position = (point){
        towards_drop_light.x * DROP_LIGHT_DISTANCE_RADII * model_radius,
        towards_drop_light.y * DROP_LIGHT_DISTANCE_RADII * model_radius,
        towards_drop_light.z * DROP_LIGHT_DISTANCE_RADII * model_radius,
        1.0f
    };
    // a large model would push the fade past the far plane, so the whole fade shrinks to end just inside it
    float fade_end = fminf(FLOOR_FADE_END_RADII * model_radius, FLOOR_FADE_FAR_FRACTION * RENDERER_FAR_DEPTH);
    float fade_start = fade_end * FLOOR_FADE_START_RADII / FLOOR_FADE_END_RADII;
    drop_stage stage = {
        floor_mesh_id,
        subdivision_level_buffers(&subdivisions, 0)->gpu_mesh_id,
        build_planar_shadow_matrix(towards_drop_light, floor_height + SHADOW_LIFT_RADII * model_radius),
        SHADOW_MAX_ALPHA,
        FLOOR_GRID_SPACING_RADII * model_radius,
        fade_start,
        fade_end
    };
    point drop_camera_default = drop_camera_position(model_radius);
    float spin_camera_reach = maximum_camera_distance(camera_orbit_distance, model_radius);
    float drop_camera_reach = maximum_camera_distance(vector_length(drop_camera_default), model_radius);
    float camera_floor_height = floor_height + CAMERA_FLOOR_CLEARANCE_RADII * model_radius;
    int drop_mode = 0;
    int was_p_down = 0;
    point followed_body_position = ORIGIN_POSITION;
    // the picked body point and its depth from the camera, fixed for the length of a grab
    point grab_offset = {0.0f, 0.0f, 0.0f, 0.0f};
    float grab_depth = 0.0f;

    if (record_dir) {
        int recorded = record_drop(
            record_dir,
            drop_seconds,
            &body,
            quaternion_from_euler(model_angle_x, model_angle_y, model_angle_z),
            spin_angular_velocity(model_angle_x, model_angle_y, model_angle_z),
            model_radius,
            drop_camera_default,
            drop_light_world_position,
            &stage
        );
        free_rigid_body(&body);
        free_subdivision_cache(&subdivisions);
        quit_renderer();
        free_mesh(&loaded_mesh);
        return recorded ? 0 : 1;
    }

    // a snapshot of a drop runs the fixed steps up front, so the frame is the same on every machine
    if (drop_seconds_given > 0) {
        drop_mode = 1;
        drop_rigid_body(&body, quaternion_from_euler(model_angle_x, model_angle_y, model_angle_z), spin_angular_velocity(model_angle_x, model_angle_y, model_angle_z));
        long step_count = lround(drop_seconds * PHYSICS_STEPS_PER_SECOND);
        for (long i = 0; i < step_count; i++) step_rigid_body(&body);
    }

    // track frame time for frame-rate independent camera movement
    double last_time = glfwGetTime();

    const char *autoshot_ppm_path = getenv(AUTOSHOT_ENV_VAR);
    int autoshot_done = 0;

    // toggles pure wireframe mode (off by default)
    int wireframe_view = 0;
    int was_space_down = 0;

    // t path traces the shaded view, m and c step its material and colour, and shift c opens the colour panel; a traced snapshot waits for its samples
    int trace_view = trace_target > 0;
    if (trace_target > 0) renderer_trace_for_snapshot(trace_target);
    int trace_samples = 0;
    int was_t_down = 0;
    int was_m_down = 0;
    int was_c_down = 0;

    // subdivision raises the triangle count by four per level to stress the renderer
    int subdivision_level = 0;
    int was_plus_down = 0;
    int was_minus_down = 0;

    // camera controls in first-person style
    point camera_position = drop_mode ? drop_camera_default : default_camera_position;
    float camera_yaw = 0.0f;
    float camera_pitch = drop_mode ? DROP_CAMERA_PITCH : 0.0f;
    float max_camera_pitch = PI * MAX_CAMERA_PITCH_FACTOR;
    int was_r_down = 0;

    // a hand turn is an offset on top of the spin; it keeps the drag's momentum after release while the spin eases back in, and r clears it
    int model_handled = 0;
    quaternion model_offset = NO_TURN;
    point offset_spin = NO_SPIN;
    point drag_turn_velocity = NO_SPIN;
    // in drop mode the same drag carries the body across the view and throws it with the drag's recent velocity
    float spin_weight = 1.0f;
    point model_position = ORIGIN_POSITION;

    // primary game loop
    while (1) {
        double current_time = glfwGetTime();
        float dt = (float)(current_time - last_time);
        last_time = current_time;
        // handle quit events like closing window or pressing escape
        if (events_quit()) {
            break;
        }

        // toggle pure wireframe view on space key press edge
        int is_space_down = key_down(GLFW_KEY_SPACE);
        if (is_space_down && !was_space_down) {
            wireframe_view = !wireframe_view;
        }
        was_space_down = is_space_down;

        int is_t_down = key_down(GLFW_KEY_T);
        int is_m_down = key_down(GLFW_KEY_M);
        int is_c_down = key_down(GLFW_KEY_C);
        if (is_t_down && !was_t_down) {
            trace_view = !trace_view;
            printf("%s: %s %s\n", trace_view ? "path tracing" : "raster", MATERIAL_NAMES[look.material], trace_look_colour_name(&look));
        }
        if (is_m_down && !was_m_down) {
            look.material = (look.material + 1) % RENDERER_MATERIAL_COUNT;
            printf("material: %s\n", MATERIAL_NAMES[look.material]);
        }
        int is_shift_down = key_down(GLFW_KEY_LEFT_SHIFT) || key_down(GLFW_KEY_RIGHT_SHIFT);
        if (is_c_down && !was_c_down && is_shift_down) {
            const int *rgb = trace_look_rgb(&look);
            renderer_show_colour_panel(rgb[0], rgb[1], rgb[2]);
            look.colour = COLOUR_PICKED;
            printf("colour: picked in the colour panel\n");
        } else if (is_c_down && !was_c_down) {
            // the picked colour sits before the presets, so c from it goes to the first preset
            look.colour = (look.colour + 1) % COLOUR_PRESET_COUNT;
            printf("colour: %s\n", COLOUR_PRESETS[look.colour].name);
        }
        if (look.colour == COLOUR_PICKED) renderer_picked_colour(look.picked_rgb);
        was_t_down = is_t_down;
        was_m_down = is_m_down;
        was_c_down = is_c_down;

        // step the subdivision level on + and - key press edges
        int is_plus_down = key_down(GLFW_KEY_EQUAL);
        int is_minus_down = key_down(GLFW_KEY_MINUS);
        if (is_plus_down && !was_plus_down && subdivision_level < MAX_SUBDIVISION_LEVEL) {
            if (ensure_subdivision_level(&subdivisions, subdivision_level + 1)) {
                subdivision_level++;
            }
        }
        if (is_minus_down && !was_minus_down && subdivision_level > 0) {
            subdivision_level--;
        }
        was_plus_down = is_plus_down;
        was_minus_down = is_minus_down;

        // drop the model from its current spin, or return it to spinning, on p key press edge
        int is_p_down = key_down(GLFW_KEY_P);
        int is_r_down = key_down(GLFW_KEY_R);
        if (is_p_down && !was_p_down) {
            drop_mode = !drop_mode;
            if (drop_mode) {
                // the body leaves with the spin it has on screen, the eased default spin carried by the offset plus the offset's own
                quaternion pose = quaternion_multiply(model_offset, quaternion_from_euler(model_angle_x, model_angle_y, model_angle_z));
                point base_spin = quaternion_rotate(model_offset, spin_angular_velocity(model_angle_x, model_angle_y, model_angle_z));
                point spin = {
                    offset_spin.x + base_spin.x * spin_weight,
                    offset_spin.y + base_spin.y * spin_weight,
                    offset_spin.z + base_spin.z * spin_weight,
                    0.0f
                };
                drop_rigid_body(&body, pose, spin);
            }
        }
        if (is_r_down && !was_r_down) {
            model_handled = 0;
            model_offset = NO_TURN;
            offset_spin = NO_SPIN;
            drag_turn_velocity = NO_SPIN;
            spin_weight = 1.0f;
            model_position = ORIGIN_POSITION;
        }

        // reset camera to the current mode's view on r key press edge, or when the mode changes
        if ((is_r_down && !was_r_down) || (is_p_down && !was_p_down)) {
            camera_position = drop_mode ? drop_camera_default : default_camera_position;
            camera_yaw = 0.0f;
            camera_pitch = drop_mode ? DROP_CAMERA_PITCH : 0.0f;
            // the default drop view frames the origin, so the body's offset from it is still to follow
            followed_body_position = ORIGIN_POSITION;
        }
        was_p_down = is_p_down;
        was_r_down = is_r_down;

        // rotate camera while left mouse button is held and dragged; with shift held, or with the right button, the drag turns the model
        float drag_delta_x = 0.0f;
        float drag_delta_y = 0.0f;
        int left_held = get_left_mouse_drag_delta(&drag_delta_x, &drag_delta_y);
        float turn_delta_x = 0.0f;
        float turn_delta_y = 0.0f;
        int grab_held = get_right_mouse_drag_delta(&turn_delta_x, &turn_delta_y) || (is_shift_down && left_held);
        if (is_shift_down) {
            turn_delta_x += drag_delta_x;
            turn_delta_y += drag_delta_y;
            drag_delta_x = 0.0f;
            drag_delta_y = 0.0f;
        }
        camera_yaw += drag_delta_x * MOUSE_LOOK_SENSITIVITY;
        camera_pitch -= drag_delta_y * MOUSE_LOOK_SENSITIVITY;

        if (camera_pitch > max_camera_pitch) camera_pitch = max_camera_pitch;
        if (camera_pitch < -max_camera_pitch) camera_pitch = -max_camera_pitch;
        camera_yaw = fmodf(camera_yaw, TAU);

        point camera_forward = normalise_vector(
            (point){
                cosf(camera_pitch) * sinf(camera_yaw),
                sinf(camera_pitch),
                cosf(camera_pitch) * cosf(camera_yaw),
                0.0f
            },
            FORWARD_FALLBACK
        );
        point move_forward = normalise_vector(
            (point){camera_forward.x, 0.0f, camera_forward.z, 0.0f},
            FORWARD_FALLBACK
        );
        point move_right = normalise_vector(
            cross(WORLD_UP, move_forward),
            RIGHT_FALLBACK
        );

        // move camera in first-person style with wasdqe
        if (key_down(GLFW_KEY_W)) {
            camera_position.x += move_forward.x * CAMERA_MOVE_SPEED * dt;
            camera_position.z += move_forward.z * CAMERA_MOVE_SPEED * dt;
        }
        if (key_down(GLFW_KEY_S)) {
            camera_position.x -= move_forward.x * CAMERA_MOVE_SPEED * dt;
            camera_position.z -= move_forward.z * CAMERA_MOVE_SPEED * dt;
        }
        if (key_down(GLFW_KEY_A)) {
            camera_position.x -= move_right.x * CAMERA_MOVE_SPEED * dt;
            camera_position.z -= move_right.z * CAMERA_MOVE_SPEED * dt;
        }
        if (key_down(GLFW_KEY_D)) {
            camera_position.x += move_right.x * CAMERA_MOVE_SPEED * dt;
            camera_position.z += move_right.z * CAMERA_MOVE_SPEED * dt;
        }
        if (key_down(GLFW_KEY_Q)) camera_position.y += CAMERA_MOVE_SPEED * dt;
        if (key_down(GLFW_KEY_E)) camera_position.y -= CAMERA_MOVE_SPEED * dt;

        // handle camera zoom (scroll wheel)
        float scroll = get_scroll_offset();
        if (scroll != 0.0f) {
            camera_position.x += camera_forward.x * scroll * CAMERA_ZOOM_SPEED;
            camera_position.y += camera_forward.y * scroll * CAMERA_ZOOM_SPEED;
            camera_position.z += camera_forward.z * scroll * CAMERA_ZOOM_SPEED;
        }

        // the model turns about the camera's up and right axes and moves across the view; in drop mode the drag carries the body instead
        float move_across = (float)(key_down(GLFW_KEY_RIGHT) - key_down(GLFW_KEY_LEFT));
        float move_up = (float)(key_down(GLFW_KEY_UP) - key_down(GLFW_KEY_DOWN));
        point camera_up = normalise_vector(cross(camera_forward, move_right), WORLD_UP);
        float drag_smoothing = 1.0f - expf(-dt / DRAG_SMOOTHING_SECONDS);
        if (!drop_mode && !grab_held) drag_turn_velocity = NO_SPIN;
        if (!drop_mode && grab_held) {
            model_handled = 1;
            // a turn about up by a positive angle carries the side facing the camera to its left, so a rightward drag turns by a negative one
            float turn_up = -turn_delta_x * MODEL_TURN_SENSITIVITY;
            float turn_right = -turn_delta_y * MODEL_TURN_SENSITIVITY;
            point turn = {
                camera_up.x * turn_up + move_right.x * turn_right,
                camera_up.y * turn_up + move_right.y * turn_right,
                camera_up.z * turn_up + move_right.z * turn_right,
                0.0f
            };
            model_offset = quaternion_integrate(model_offset, turn, 1.0f);

            // the grabbed model holds still apart from the drag, and lets go with the drag's recent turn rate
            float frame_seconds = fmaxf(dt, MIN_FRAME_SECONDS);
            drag_turn_velocity.x += (turn.x / frame_seconds - drag_turn_velocity.x) * drag_smoothing;
            drag_turn_velocity.y += (turn.y / frame_seconds - drag_turn_velocity.y) * drag_smoothing;
            drag_turn_velocity.z += (turn.z / frame_seconds - drag_turn_velocity.z) * drag_smoothing;
            offset_spin = drag_turn_velocity;
            spin_weight = 0.0f;
        }
        // the cursor's ray reaches depth d at camera + towards_cursor * d, as the projection divides by depth
        if (drop_mode && !grab_held && body.grabbed) release_rigid_body(&body);
        if (drop_mode && grab_held) {
            float cursor_x = 0.0f;
            float cursor_y = 0.0f;
            get_cursor_offset(&cursor_x, &cursor_y);
            float across = cursor_x / RENDERER_PROJECTION_SCALE;
            float down = cursor_y / RENDERER_PROJECTION_SCALE;
            point towards_cursor = {
                camera_forward.x + move_right.x * across - camera_up.x * down,
                camera_forward.y + move_right.y * across - camera_up.y * down,
                camera_forward.z + move_right.z * across - camera_up.z * down,
                0.0f
            };
            // the grab takes the point under the cursor, or the centre of mass when the cursor misses the body
            if (!body.grabbed) {
                point offset = {0.0f, 0.0f, 0.0f, 0.0f};
                float depth = pick_rigid_body(&body, loaded_mesh.triangles, loaded_mesh.triangle_count, camera_position, towards_cursor, &offset);
                if (depth < 0.0f) depth = dot(subtract(body.position, camera_position), camera_forward);
                grab_depth = fmaxf(depth, MIN_GRAB_DEPTH);
                grab_offset = offset;
            }
            point target = {
                camera_position.x + towards_cursor.x * grab_depth,
                camera_position.y + towards_cursor.y * grab_depth,
                camera_position.z + towards_cursor.z * grab_depth,
                1.0f
            };
            grab_rigid_body(&body, grab_offset, target);
        }
        if (!drop_mode && (move_across != 0.0f || move_up != 0.0f)) {
            model_handled = 1;
            model_position.x += (move_right.x * move_across + camera_up.x * move_up) * MODEL_MOVE_SPEED * dt;
            model_position.y += (move_right.y * move_across + camera_up.y * move_up) * MODEL_MOVE_SPEED * dt;
            model_position.z += (move_right.z * move_across + camera_up.z * move_up) * MODEL_MOVE_SPEED * dt;
        }

        // the drop camera slides with the body across the floor, so a spinning drop stays in frame; a held body moves under a still camera
        if (drop_mode) {
            if (!grab_held) {
                camera_position.x += body.position.x - followed_body_position.x;
                camera_position.z += body.position.z - followed_body_position.z;
            }
            followed_body_position = body.position;
        }

        // keep the camera outside the model volume, which moves with the body in drop mode
        point model_centre = drop_mode ? body.position : model_position;
        point from_model = subtract(camera_position, model_centre);
        if (vector_length(from_model) < minimum_camera_distance) {
            from_model = normalise_vector(from_model, CAMERA_CLAMP_FALLBACK);
            camera_position.x = model_centre.x + from_model.x * minimum_camera_distance;
            camera_position.y = model_centre.y + from_model.y * minimum_camera_distance;
            camera_position.z = model_centre.z + from_model.z * minimum_camera_distance;
        }
        // a zoom or move out stops at the reach, and the drop camera stops at the floor, which wins over the model clearance
        float camera_reach = drop_mode ? drop_camera_reach : spin_camera_reach;
        from_model = subtract(camera_position, model_centre);
        if (vector_length(from_model) > camera_reach) {
            from_model = normalise_vector(from_model, CAMERA_CLAMP_FALLBACK);
            camera_position.x = model_centre.x + from_model.x * camera_reach;
            camera_position.y = model_centre.y + from_model.y * camera_reach;
            camera_position.z = model_centre.z + from_model.z * camera_reach;
        }
        if (drop_mode && camera_position.y < camera_floor_height) camera_position.y = camera_floor_height;
        camera_position.w = 1.0f;

        mat4 model_matrix = drop_mode
            ? rigid_body_model_matrix(&body)
            : model_handled
            ? build_rigid_transform_matrix(
                quaternion_multiply(model_offset, quaternion_from_euler(model_angle_x, model_angle_y, model_angle_z)),
                model_position,
                ORIGIN_POSITION
            )
            : build_transform_matrix(model_angle_x, model_angle_y, model_angle_z, ORIGIN_POSITION);

        stage.shadow_alpha = drop_shadow_alpha(&body, model_radius);

        trace_samples = draw_scene(
            subdivision_level_buffers(&subdivisions, subdivision_level)->gpu_mesh_id,
            wireframe_view,
            &model_matrix,
            camera_position,
            camera_forward,
            drop_mode ? drop_light_world_position : fixed_world_light_position,
            drop_mode ? &stage : NULL,
            trace_view ? &look : NULL
        );
        if (trace_samples < 0) {
            fprintf(stderr, "error: path tracing failed, so the view returns to raster\n");
            trace_view = 0;
            if (autoshot_ppm_path) {
                update_display();
                break;
            }
        }

        int trace_ready = !trace_view || wireframe_view || trace_samples >= trace_target;
        if (autoshot_ppm_path && !autoshot_done && trace_ready) {
            if (renderer_capture_framebuffer_ppm(autoshot_ppm_path)) {
                printf("saved framebuffer snapshot to %s\n", autoshot_ppm_path);
            } else {
                fprintf(stderr, "error: failed to save framebuffer snapshot to %s\n", autoshot_ppm_path);
            }
            autoshot_done = 1;
        }

        // render to the physical screen
        update_display();

        if (autoshot_done) {
            break;
        }
        // a snapshot still gathering samples holds every motion still, so each frame adds to the same image
        if (autoshot_ppm_path) continue;

        // the body falls in fixed steps while the spin pauses, so returning to spin resumes the same pose
        if (drop_mode) {
            advance_rigid_body(&body, dt);
            continue;
        }

        // a released hand turn coasts and slows while the default spin returns, both on the same time constant
        if (!grab_held) {
            float settle_keep = expf(-dt / SPIN_SETTLE_SECONDS);
            model_offset = quaternion_integrate(model_offset, offset_spin, dt);
            offset_spin.x *= settle_keep;
            offset_spin.y *= settle_keep;
            offset_spin.z *= settle_keep;
            spin_weight = 1.0f - (1.0f - spin_weight) * settle_keep;
        }

        // rotate the model so the form stays readable as 3d
        model_angle_x += MODEL_ROTATE_SPEED_X * spin_weight * dt;
        model_angle_y += MODEL_ROTATE_SPEED_Y * spin_weight * dt;
        model_angle_z += MODEL_ROTATE_SPEED_Z * spin_weight * dt;

        model_angle_x = fmodf(model_angle_x, TAU);
        model_angle_y = fmodf(model_angle_y, TAU);
        model_angle_z = fmodf(model_angle_z, TAU);
    }

    // prevent memory leaks
    free_rigid_body(&body);
    free_subdivision_cache(&subdivisions);

    quit_renderer();
    free_mesh(&loaded_mesh);
    return 0;
}
