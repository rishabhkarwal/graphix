#include "renderer.h"
#define GLFW_INCLUDE_GLCOREARB
#include <GLFW/glfw3.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define SHADER_LOG_BUFFER_SIZE 1024
#define DEFAULT_FPS_VALUE 60.0
#define MESH_INITIAL_CAPACITY 8
#define MESH_CAPACITY_GROWTH_FACTOR 2
#define RGB_COMPONENT_COUNT 3
#define TRIANGLE_VERTEX_COUNT 3
#define EDGE_VERTEX_COUNT 2
#define COLOUR_MAX_COMPONENT 255.0f
#define VIEWPORT_HALF_SCALE 0.5f
#define FPS_UPDATE_INTERVAL_SECONDS 1.0
#define WINDOW_TITLE_BUFFER_SIZE 64
#define NANOSECONDS_PER_MILLISECOND 1000000.0
#define GL_CONTEXT_MAJOR_VERSION 4
#define GL_CONTEXT_MINOR_VERSION 1
#define POSITION_ATTRIBUTE 0
#define DRAW_MODE_COUNT 2
#define FACE_NORMAL_TEXTURE_UNIT 0
#define NORMAL_EPSILON 0.000001f
#define NORMAL_FALLBACK_Z 1.0f
#define STENCIL_BITS 8
#define NO_PAN 0.0f
#define OPAQUE_ALPHA 1.0f
#define STENCIL_UNTOUCHED 0
#define STENCIL_ALL_BITS 0xFF

typedef struct {
    GLuint vao_triangles;
    GLuint vao_lines;
    GLuint vbo_positions;
    GLuint ibo_triangles;
    GLuint tbo_face_normals;
    GLuint texture_face_normals;
    GLuint ibo_lines;
    GLsizei triangle_index_count;
    GLsizei line_index_count;
    int in_use;
} gpu_mesh;

static GLFWwindow *screen = NULL;
static int screen_width = 0;
static int screen_height = 0;
static double last_time = 0;
static int frames = 0;
static double current_fps = DEFAULT_FPS_VALUE;
static float scroll_offset = 0.0f;
static double last_cursor_x = 0.0;
static double last_cursor_y = 0.0;
static int was_left_mouse_down = 0;

static GLuint shader_program = 0;
static GLuint gpu_timer_query = 0;
static GLint viewport_half_uniform = -1;
static GLint depth_range_uniform = -1;
static GLint model_to_camera_uniform = -1;
static GLint pan_uniform = -1;
static GLint use_lighting_uniform = -1;
static GLint face_normals_uniform = -1;
static GLint max_texture_buffer_texels = 0;
static GLint base_colour_uniform = -1;
static GLint wire_colour_uniform = -1;
static GLint projection_scale_uniform = -1;
static GLint lighting_mix_uniform = -1;
static GLint light_camera_uniform = -1;
static GLint flat_alpha_uniform = -1;

static const float RENDER_NEAR_DEPTH = 0.05f;
static const float RENDER_FAR_DEPTH = 200.0f;
static const float RENDER_PROJECTION_SCALE = 800.0f;
static const float RENDER_AMBIENT_LIGHT = 0.15f;
static const float RENDER_DIFFUSE_LIGHT_SCALE = 0.85f;
static const float SHADOW_RGB[RGB_COMPONENT_COUNT] = {0.0f, 0.0f, 0.0f};

static gpu_mesh *meshes = NULL;
static int mesh_count = 0;
static int mesh_capacity = 0;

static const char *vertex_shader_source =
    "#version 410\n"
    "layout(location = 0) in vec3 a_position;\n"
    "uniform mat4 u_model_to_camera;\n"
    "uniform vec2 u_viewport_half;\n"
    "uniform vec2 u_depth_range;\n"
    "uniform float u_projection_scale;\n"
    "uniform vec2 u_pan;\n"
    "out vec3 v_camera_pos;\n"
    "void main() {\n"
    "  vec4 camera_pos = u_model_to_camera * vec4(a_position, 1.0);\n"
    "  float near_depth = u_depth_range.x;\n"
    "  float far_depth = u_depth_range.y;\n"
    "  float camera_z = camera_pos.z;\n"
    "  float clip_w = camera_z;\n"
    "  const float clip_w_epsilon = 0.0001;\n"
    "  if (abs(clip_w) < clip_w_epsilon) {\n"
    "    clip_w = (clip_w < 0.0) ? -clip_w_epsilon : clip_w_epsilon;\n"
    "  }\n"
    "  float clip_x = (camera_pos.x * u_projection_scale + u_pan.x * camera_z) / u_viewport_half.x;\n"
    "  float clip_y = (camera_pos.y * u_projection_scale + u_pan.y * camera_z) / u_viewport_half.y;\n"
    "  // depth after the divide must be affine in 1/z, as the rasteriser interpolates it linearly across the screen\n"
    "  float clip_z = ((far_depth + near_depth) * camera_z - 2.0 * far_depth * near_depth) / (far_depth - near_depth);\n"
    "  gl_Position = vec4(clip_x, clip_y, clip_z, clip_w);\n"
    "  v_camera_pos = camera_pos.xyz;\n"
    "}\n";

static const char *fragment_shader_source =
    "#version 410\n"
    "uniform vec2 u_lighting_mix;\n"
    "uniform vec3 u_light_camera;\n"
    "uniform int u_use_lighting;\n"
    "uniform vec3 u_base_colour;\n"
    "uniform vec3 u_wire_colour;\n"
    "uniform float u_flat_alpha;\n"
    "uniform mat4 u_model_to_camera;\n"
    "uniform samplerBuffer u_face_normals;\n"
    "in vec3 v_camera_pos;\n"
    "out vec4 frag_colour;\n"
    "void main() {\n"
    "  if (u_use_lighting == 0) {\n"
    "    frag_colour = vec4(u_wire_colour, u_flat_alpha);\n"
    "    return;\n"
    "  }\n"
    "  // triangles share vertices, so the flat normal comes per triangle from a buffer rather than per vertex\n"
    "  vec3 normal_camera = normalize(mat3(u_model_to_camera) * texelFetch(u_face_normals, gl_PrimitiveID).xyz);\n"
    "  vec3 to_light_camera = normalize(u_light_camera - v_camera_pos);\n"
    "  float diffuse = max(dot(normal_camera, to_light_camera), 0.0);\n"
    "  float intensity = min(1.0, u_lighting_mix.x + u_lighting_mix.y * diffuse);\n"
    "  frag_colour = vec4(u_base_colour * intensity, 1.0);\n"
    "}\n";

// compiles a single shader stage and reports compile errors
static GLuint compile_shader(GLenum type, const char *source) {
    GLuint shader = glCreateShader(type);
    if (!shader) return 0;

    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);

    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        char log[SHADER_LOG_BUFFER_SIZE];
        GLsizei log_length = 0;
        glGetShaderInfoLog(shader, sizeof(log), &log_length, log);
        fprintf(stderr, "error: shader compile failed: %.*s\n", (int)log_length, log);
        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

// links vertex and fragment stages into one shader program
static GLuint create_shader_program(void) {
    GLuint vertex_shader = compile_shader(GL_VERTEX_SHADER, vertex_shader_source);
    if (!vertex_shader) return 0;

    GLuint fragment_shader = compile_shader(GL_FRAGMENT_SHADER, fragment_shader_source);
    if (!fragment_shader) {
        glDeleteShader(vertex_shader);
        return 0;
    }

    GLuint program = glCreateProgram();
    if (!program) {
        glDeleteShader(vertex_shader);
        glDeleteShader(fragment_shader);
        return 0;
    }

    glAttachShader(program, vertex_shader);
    glAttachShader(program, fragment_shader);
    glLinkProgram(program);

    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[SHADER_LOG_BUFFER_SIZE];
        GLsizei log_length = 0;
        glGetProgramInfoLog(program, sizeof(log), &log_length, log);
        fprintf(stderr, "error: program link failed: %.*s\n", (int)log_length, log);
        glDeleteProgram(program);
        program = 0;
    }

    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);
    return program;
}

// grows the mesh slot array to fit the requested count
static int ensure_mesh_capacity(int required_count) {
    if (required_count <= mesh_capacity) return 1;

    int new_capacity = (mesh_capacity > 0) ? mesh_capacity : MESH_INITIAL_CAPACITY;
    while (new_capacity < required_count) {
        new_capacity *= MESH_CAPACITY_GROWTH_FACTOR;
    }

    gpu_mesh *resized = realloc(meshes, (size_t)new_capacity * sizeof(gpu_mesh));
    if (!resized) return 0;

    for (int i = mesh_capacity; i < new_capacity; i++) {
        resized[i] = (gpu_mesh){0};
    }

    meshes = resized;
    mesh_capacity = new_capacity;
    return 1;
}

// writes the unit face normal of one triangle, or +z for a degenerate one
static void write_triangle_normal(point a, point b, point c, float *out_normal) {
    float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
    float acx = c.x - a.x, acy = c.y - a.y, acz = c.z - a.z;
    float x = aby * acz - abz * acy;
    float y = abz * acx - abx * acz;
    float z = abx * acy - aby * acx;
    float length = sqrtf(x * x + y * y + z * z);
    if (length <= NORMAL_EPSILON) {
        out_normal[0] = 0.0f;
        out_normal[1] = 0.0f;
        out_normal[2] = NORMAL_FALLBACK_Z;
        return;
    }
    out_normal[0] = x / length;
    out_normal[1] = y / length;
    out_normal[2] = z / length;
}

// releases opengl buffers associated with one gpu mesh
static void free_mesh_gpu_resources(gpu_mesh *mesh) {
    if (!mesh || !mesh->in_use) return;

    if (mesh->vao_triangles) glDeleteVertexArrays(1, &mesh->vao_triangles);
    if (mesh->vao_lines) glDeleteVertexArrays(1, &mesh->vao_lines);
    if (mesh->vbo_positions) glDeleteBuffers(1, &mesh->vbo_positions);
    if (mesh->ibo_triangles) glDeleteBuffers(1, &mesh->ibo_triangles);
    if (mesh->texture_face_normals) glDeleteTextures(1, &mesh->texture_face_normals);
    if (mesh->tbo_face_normals) glDeleteBuffers(1, &mesh->tbo_face_normals);
    if (mesh->ibo_lines) glDeleteBuffers(1, &mesh->ibo_lines);

    *mesh = (gpu_mesh){0};
}

// finds or allocates a free gpu mesh slot
static int allocate_mesh_slot(void) {
    for (int i = 0; i < mesh_count; i++) {
        if (!meshes[i].in_use) return i;
    }

    if (!ensure_mesh_capacity(mesh_count + 1)) return -1;
    return mesh_count++;
}

// accumulates scroll input for frame-based consumption
static void scroll_callback(GLFWwindow *window, double xoffset, double yoffset) {
    (void)window;
    (void)xoffset;
    // accumulate wheel movement so the main loop can consume it once per frame
    scroll_offset += (float)yoffset;
}

// initialises glfw, opengl state, and shader handles
int init_renderer(int width, int height, const char *title) {
    screen_width = width;
    screen_height = height;
    if (!glfwInit()) return 0;
    
    // minimal opengl config to lock aspect ratio
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
    // macos only offers 4.1 as a forward-compatible core profile
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, GL_CONTEXT_MAJOR_VERSION);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, GL_CONTEXT_MINOR_VERSION);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    // the drop shadow uses the stencil buffer to darken each pixel once
    glfwWindowHint(GLFW_STENCIL_BITS, STENCIL_BITS);
    screen = glfwCreateWindow(width, height, title, NULL, NULL);
    if (!screen) {
        fprintf(stderr, "error: could not create an opengl %d.%d core window\n", GL_CONTEXT_MAJOR_VERSION, GL_CONTEXT_MINOR_VERSION);
        return 0;
    }
    
    glfwMakeContextCurrent(screen);
    glfwSwapInterval(0); // 0 = unlocked fps, 1 = vsync (monitor refresh rate)
    
    // enable anti-aliasing for smooth lines
    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glClearDepth(1.0);

    GLint stencil_bits = 0;
    glGetFramebufferAttachmentParameteriv(GL_DRAW_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE, &stencil_bits);
    if (stencil_bits < STENCIL_BITS) {
        fprintf(stderr, "error: the window has %d stencil bits, %d needed\n", stencil_bits, STENCIL_BITS);
        return 0;
    }

    shader_program = create_shader_program();
    if (!shader_program) return 0;

    viewport_half_uniform = glGetUniformLocation(shader_program, "u_viewport_half");
    depth_range_uniform = glGetUniformLocation(shader_program, "u_depth_range");
    model_to_camera_uniform = glGetUniformLocation(shader_program, "u_model_to_camera");
    pan_uniform = glGetUniformLocation(shader_program, "u_pan");
    use_lighting_uniform = glGetUniformLocation(shader_program, "u_use_lighting");
    face_normals_uniform = glGetUniformLocation(shader_program, "u_face_normals");
    glUseProgram(shader_program);
    glUniform1i(face_normals_uniform, FACE_NORMAL_TEXTURE_UNIT);
    glUseProgram(0);
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &max_texture_buffer_texels);
    base_colour_uniform = glGetUniformLocation(shader_program, "u_base_colour");
    wire_colour_uniform = glGetUniformLocation(shader_program, "u_wire_colour");
    projection_scale_uniform = glGetUniformLocation(shader_program, "u_projection_scale");
    lighting_mix_uniform = glGetUniformLocation(shader_program, "u_lighting_mix");
    light_camera_uniform = glGetUniformLocation(shader_program, "u_light_camera");
    flat_alpha_uniform = glGetUniformLocation(shader_program, "u_flat_alpha");
    
    // set scroll callback for camera zoom
    glfwSetScrollCallback(screen, scroll_callback);

    // initialise drag tracking from current cursor position
    glfwGetCursorPos(screen, &last_cursor_x, &last_cursor_y);
    was_left_mouse_down = 0;
    
    last_time = glfwGetTime();
    return 1;
}

// tears down gpu state and closes the window
void quit_renderer(void) {
    // cleans up glfw resources
    for (int i = 0; i < mesh_count; i++) {
        free_mesh_gpu_resources(&meshes[i]);
    }

    if (shader_program) glDeleteProgram(shader_program);
    if (gpu_timer_query) glDeleteQueries(1, &gpu_timer_query);
    gpu_timer_query = 0;
    if (meshes) free(meshes);

    meshes = NULL;
    mesh_count = 0;
    mesh_capacity = 0;

    if (screen) glfwDestroyWindow(screen);
    glfwTerminate();
}

// polls events and reports whether the app should exit
int events_quit(void) {
    // handles system events and checks for escape key
    glfwPollEvents();
    if (glfwWindowShouldClose(screen) || glfwGetKey(screen, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        return 1;
    }
    return 0;
}

// returns whether a key is currently pressed
int key_down(int key) {
    if (!screen) return 0;
    return glfwGetKey(screen, key) == GLFW_PRESS;
}

// returns cursor delta while left mouse button is held
void get_left_mouse_drag_delta(float *out_delta_x, float *out_delta_y) {
    if (!out_delta_x || !out_delta_y) return;

    *out_delta_x = 0.0f;
    *out_delta_y = 0.0f;
    if (!screen) return;

    double cursor_x = 0.0;
    double cursor_y = 0.0;
    glfwGetCursorPos(screen, &cursor_x, &cursor_y);

    int is_left_mouse_down = glfwGetMouseButton(screen, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    if (is_left_mouse_down && was_left_mouse_down) {
        *out_delta_x = (float)(cursor_x - last_cursor_x);
        *out_delta_y = (float)(cursor_y - last_cursor_y);
    }

    last_cursor_x = cursor_x;
    last_cursor_y = cursor_y;
    was_left_mouse_down = is_left_mouse_down;
}

// returns and resets accumulated scroll delta
float get_scroll_offset(void) {
    float result = scroll_offset;
    scroll_offset = 0.0f;
    return result;
}

// writes the framebuffer size in pixels, which is a multiple of the window size on retina displays
void renderer_framebuffer_size(int *out_width, int *out_height) {
    *out_width = 0;
    *out_height = 0;
    if (screen) glfwGetFramebufferSize(screen, out_width, out_height);
}

// starts timing gpu work, creating the query on first use
int renderer_begin_gpu_timer(void) {
    if (!gpu_timer_query) {
        glGenQueries(1, &gpu_timer_query);
        if (!gpu_timer_query) {
            fprintf(stderr, "error: could not create a gpu timer query\n");
            return 0;
        }
    }
    glBeginQuery(GL_TIME_ELAPSED, gpu_timer_query);
    return 1;
}

// stops timing gpu work and waits for the result in milliseconds
double renderer_end_gpu_timer_ms(void) {
    glEndQuery(GL_TIME_ELAPSED);
    GLuint64 nanoseconds = 0;
    glGetQueryObjectui64v(gpu_timer_query, GL_QUERY_RESULT, &nanoseconds);
    return (double)nanoseconds / NANOSECONDS_PER_MILLISECOND;
}

// captures the back buffer and writes it as a binary ppm image
int renderer_capture_framebuffer_ppm(const char *path) {
    if (!path || !screen) return 0;

    // read at framebuffer size, which is a multiple of the window size on retina displays
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(screen, &width, &height);
    int byte_count = width * height * RGB_COMPONENT_COUNT;
    if (byte_count <= 0) return 0;

    unsigned char *pixels = malloc((size_t)byte_count);
    if (!pixels) return 0;

    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels);

    FILE *out = fopen(path, "wb");
    if (!out) {
        free(pixels);
        return 0;
    }

    fprintf(out, "P6\n%d %d\n255\n", width, height);

    // glReadPixels returns bottom-up rows, so write top-down for normal image orientation
    for (int y = height - 1; y >= 0; y--) {
        fwrite(
            pixels + (size_t)y * (size_t)width * RGB_COMPONENT_COUNT,
            1,
            (size_t)width * RGB_COMPONENT_COUNT,
            out
        );
    }

    fclose(out);
    free(pixels);
    return 1;
}

// uploads mesh buffers for shaded and wireframe render paths
int renderer_upload_mesh(
    const point *positions,
    int point_count,
    const triangle *triangles,
    int triangle_count,
    const edge *edges,
    int edge_count
) {
    if (!positions || !triangles || !edges) return -1;
    if (point_count <= 0 || triangle_count <= 0 || edge_count < 0) return -1;

    int mesh_id = allocate_mesh_slot();
    if (mesh_id < 0) return -1;

    if (triangle_count > max_texture_buffer_texels) {
        fprintf(stderr, "error: %d triangles exceed the %d face normals a texture buffer can hold\n", triangle_count, max_texture_buffer_texels);
        return -1;
    }

    float *position_data = malloc((size_t)point_count * RGB_COMPONENT_COUNT * sizeof(float));
    unsigned int *triangle_indices = malloc((size_t)triangle_count * TRIANGLE_VERTEX_COUNT * sizeof(unsigned int));
    float *face_normals = malloc((size_t)triangle_count * RGB_COMPONENT_COUNT * sizeof(float));
    unsigned int *line_indices = malloc((size_t)edge_count * EDGE_VERTEX_COUNT * sizeof(unsigned int));

    if (!position_data || !triangle_indices || !face_normals || (!line_indices && edge_count > 0)) {
        free(position_data);
        free(triangle_indices);
        free(face_normals);
        free(line_indices);
        return -1;
    }

    for (int i = 0; i < point_count; i++) {
        position_data[i * RGB_COMPONENT_COUNT + 0] = positions[i].x;
        position_data[i * RGB_COMPONENT_COUNT + 1] = positions[i].y;
        position_data[i * RGB_COMPONENT_COUNT + 2] = positions[i].z;
    }

    for (int i = 0; i < triangle_count; i++) {
        triangle_indices[i * TRIANGLE_VERTEX_COUNT + 0] = (unsigned int)triangles[i].a;
        triangle_indices[i * TRIANGLE_VERTEX_COUNT + 1] = (unsigned int)triangles[i].b;
        triangle_indices[i * TRIANGLE_VERTEX_COUNT + 2] = (unsigned int)triangles[i].c;
        write_triangle_normal(positions[triangles[i].a], positions[triangles[i].b], positions[triangles[i].c], &face_normals[i * RGB_COMPONENT_COUNT]);
    }

    for (int i = 0; i < edge_count; i++) {
        line_indices[i * EDGE_VERTEX_COUNT + 0] = (unsigned int)edges[i].start;
        line_indices[i * EDGE_VERTEX_COUNT + 1] = (unsigned int)edges[i].end;
    }

    gpu_mesh mesh = {0};
    glGenVertexArrays(1, &mesh.vao_triangles);
    glGenVertexArrays(1, &mesh.vao_lines);
    glGenBuffers(1, &mesh.vbo_positions);
    glGenBuffers(1, &mesh.ibo_triangles);
    glGenBuffers(1, &mesh.ibo_lines);
    glGenBuffers(1, &mesh.tbo_face_normals);
    glGenTextures(1, &mesh.texture_face_normals);
    mesh.in_use = 1;
    if (!mesh.vao_triangles || !mesh.vao_lines || !mesh.vbo_positions || !mesh.ibo_triangles || !mesh.ibo_lines
        || !mesh.tbo_face_normals || !mesh.texture_face_normals) {
        fprintf(stderr, "error: could not create mesh buffers\n");
        free_mesh_gpu_resources(&mesh);
        free(position_data);
        free(triangle_indices);
        free(face_normals);
        free(line_indices);
        return -1;
    }

    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo_positions);
    glBufferData(GL_ARRAY_BUFFER, (size_t)point_count * RGB_COMPONENT_COUNT * sizeof(float), position_data, GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ibo_triangles);
    glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        (size_t)triangle_count * TRIANGLE_VERTEX_COUNT * sizeof(unsigned int),
        triangle_indices,
        GL_STATIC_DRAW
    );

    glBindBuffer(GL_TEXTURE_BUFFER, mesh.tbo_face_normals);
    glBufferData(GL_TEXTURE_BUFFER, (size_t)triangle_count * RGB_COMPONENT_COUNT * sizeof(float), face_normals, GL_STATIC_DRAW);
    glBindTexture(GL_TEXTURE_BUFFER, mesh.texture_face_normals);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, mesh.tbo_face_normals);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.ibo_lines);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (size_t)edge_count * EDGE_VERTEX_COUNT * sizeof(unsigned int), line_indices, GL_STATIC_DRAW);

    // each draw mode keeps its own vertex array, so drawing binds one object instead of setting up attributes
    GLuint vertex_arrays[] = {mesh.vao_triangles, mesh.vao_lines};
    GLuint index_buffers[] = {mesh.ibo_triangles, mesh.ibo_lines};
    for (int i = 0; i < DRAW_MODE_COUNT; i++) {
        glBindVertexArray(vertex_arrays[i]);
        glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo_positions);
        glEnableVertexAttribArray(POSITION_ATTRIBUTE);
        glVertexAttribPointer(POSITION_ATTRIBUTE, RGB_COMPONENT_COUNT, GL_FLOAT, GL_FALSE, 0, (const void *)0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffers[i]);
    }
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

    free(position_data);
    free(triangle_indices);
    free(face_normals);
    free(line_indices);

    mesh.triangle_index_count = (GLsizei)(triangle_count * TRIANGLE_VERTEX_COUNT);
    mesh.line_index_count = (GLsizei)(edge_count * EDGE_VERTEX_COUNT);
    mesh.in_use = 1;
    meshes[mesh_id] = mesh;

    return mesh_id;
}

// frees one uploaded gpu mesh by id
void renderer_free_gpu_mesh(int mesh_id) {
    if (mesh_id < 0 || mesh_id >= mesh_count) return;
    free_mesh_gpu_resources(&meshes[mesh_id]);
}

// draws one mesh in shaded or wireframe mode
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
    int wire_b
) {
    if (mesh_id < 0 || mesh_id >= mesh_count || !model_to_camera) return;

    gpu_mesh *mesh = &meshes[mesh_id];
    if (!mesh->in_use) return;

    glUseProgram(shader_program);
    glUniformMatrix4fv(model_to_camera_uniform, 1, GL_TRUE, model_to_camera);
    glUniform2f(viewport_half_uniform, screen_width * VIEWPORT_HALF_SCALE, screen_height * VIEWPORT_HALF_SCALE);
    glUniform2f(depth_range_uniform, RENDER_NEAR_DEPTH, RENDER_FAR_DEPTH);
    glUniform1f(projection_scale_uniform, RENDER_PROJECTION_SCALE);
    glUniform2f(lighting_mix_uniform, RENDER_AMBIENT_LIGHT, RENDER_DIFFUSE_LIGHT_SCALE);
    glUniform2f(pan_uniform, pan_x, pan_y);
    glUniform3f(light_camera_uniform, light_camera_x, light_camera_y, light_camera_z);
    glUniform3f(base_colour_uniform, base_r / COLOUR_MAX_COMPONENT, base_g / COLOUR_MAX_COMPONENT, base_b / COLOUR_MAX_COMPONENT);
    glUniform3f(wire_colour_uniform, wire_r / COLOUR_MAX_COMPONENT, wire_g / COLOUR_MAX_COMPONENT, wire_b / COLOUR_MAX_COMPONENT);
    glUniform1f(flat_alpha_uniform, OPAQUE_ALPHA);

    if (wireframe) {
        glUniform1i(use_lighting_uniform, 0);
        glDisable(GL_CULL_FACE);
        glBindVertexArray(mesh->vao_lines);
        glDrawElements(GL_LINES, mesh->line_index_count, GL_UNSIGNED_INT, (const void *)0);
    } else {
        glUniform1i(use_lighting_uniform, 1);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glFrontFace(GL_CW);

        glActiveTexture(GL_TEXTURE0 + FACE_NORMAL_TEXTURE_UNIT);
        glBindTexture(GL_TEXTURE_BUFFER, mesh->texture_face_normals);
        glBindVertexArray(mesh->vao_triangles);
        glDrawElements(GL_TRIANGLES, mesh->triangle_index_count, GL_UNSIGNED_INT, (const void *)0);
    }

    glBindVertexArray(0);
    glUseProgram(0);
}

// draws a mesh flattened by model_to_camera as a flat black shadow that darkens each pixel once
void renderer_draw_shadow(int mesh_id, const float *model_to_camera, float alpha) {
    if (mesh_id < 0 || mesh_id >= mesh_count || !model_to_camera) return;

    gpu_mesh *mesh = &meshes[mesh_id];
    if (!mesh->in_use) return;

    glUseProgram(shader_program);
    glUniformMatrix4fv(model_to_camera_uniform, 1, GL_TRUE, model_to_camera);
    glUniform2f(viewport_half_uniform, screen_width * VIEWPORT_HALF_SCALE, screen_height * VIEWPORT_HALF_SCALE);
    glUniform2f(depth_range_uniform, RENDER_NEAR_DEPTH, RENDER_FAR_DEPTH);
    glUniform1f(projection_scale_uniform, RENDER_PROJECTION_SCALE);
    glUniform2f(pan_uniform, NO_PAN, NO_PAN);
    glUniform1i(use_lighting_uniform, 0);
    glUniform3f(wire_colour_uniform, SHADOW_RGB[0], SHADOW_RGB[1], SHADOW_RGB[2]);
    glUniform1f(flat_alpha_uniform, alpha);

    // a flattened closed mesh covers most pixels twice, so the stencil lets only the first blend through
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL, STENCIL_UNTOUCHED, STENCIL_ALL_BITS);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    // flattening turns about half the triangles over, so both windings must draw; depth writes stay off as the shadow occludes nothing
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_FALSE);

    glBindVertexArray(mesh->vao_triangles);
    glDrawElements(GL_TRIANGLES, mesh->triangle_index_count, GL_UNSIGNED_INT, (const void *)0);

    glDepthMask(GL_TRUE);
    glDisable(GL_STENCIL_TEST);
    glBindVertexArray(0);
    glUseProgram(0);
}

// clears colour, depth and stencil buffers for a new frame
void fill_background(int r, int g, int b) {
    // clears screen using the given rgb colour
    glClearColor(r / COLOUR_MAX_COMPONENT, g / COLOUR_MAX_COMPONENT, b / COLOUR_MAX_COMPONENT, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

// presents the frame and updates fps in the title bar
void update_display(void) {
    // updates fps in the window title
    double now = glfwGetTime();
    frames++;
    if (now - last_time >= FPS_UPDATE_INTERVAL_SECONDS) {
        current_fps = frames / (now - last_time);
        frames = 0;
        last_time = now;
        
        char title[WINDOW_TITLE_BUFFER_SIZE];
        snprintf(title, sizeof(title), "FPS: %.0f", current_fps);
        glfwSetWindowTitle(screen, title); // write fps to title bar
    }

    glfwSwapBuffers(screen);
}
