#include "renderer.h"
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define DEFAULT_FPS_VALUE 60.0
#define RGB_COMPONENT_COUNT 3
#define BGRA_COMPONENT_COUNT 4
#define TRIANGLE_VERTEX_COUNT 3
#define EDGE_VERTEX_COUNT 2
#define COLOUR_MAX_COMPONENT 255.0f
#define VIEWPORT_HALF_SCALE 0.5f
#define FPS_UPDATE_INTERVAL_SECONDS 1.0
#define WINDOW_TITLE_BUFFER_SIZE 64
#define MILLISECONDS_PER_SECOND 1000.0
#define NORMAL_EPSILON 0.000001f
#define NORMAL_FALLBACK_Z 1.0f
#define NO_PAN 0.0f
#define OPAQUE_ALPHA 1.0f
#define STENCIL_UNTOUCHED 0
#define MAX_DRAWABLES_IN_FLIGHT 3
#define CLEAR_DEPTH 1.0
#define PPM_MAX_VALUE 255
#define BGRA_RED 2
#define BGRA_GREEN 1
#define BGRA_BLUE 0

// buffer slots shared by the shaders below
#define VERTEX_POSITIONS_SLOT 0
#define DRAW_UNIFORMS_SLOT 1
#define FACE_NORMALS_SLOT 0

static const float RENDER_NEAR_DEPTH = 0.05f;
static const float RENDER_FAR_DEPTH = 200.0f;
static const float RENDER_PROJECTION_SCALE = 800.0f;
static const float RENDER_AMBIENT_LIGHT = 0.15f;
static const float RENDER_DIFFUSE_LIGHT_SCALE = 0.85f;
static const float SHADOW_RGB[RGB_COMPONENT_COUNT] = {0.0f, 0.0f, 0.0f};

// per-draw values, laid out to match draw_uniforms in the shader source
typedef struct {
    float model_to_camera[16];
    float viewport_half[2];
    float depth_range[2];
    float pan[2];
    float lighting_mix[2];
    float light_camera[4];
    float base_colour[4];
    float flat_colour[4];
    float projection_scale;
    int use_lighting;
    float padding[2];
} draw_uniforms;

static NSString *const shader_source = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct draw_uniforms {\n"
    "  float4x4 model_to_camera;\n"
    "  float2 viewport_half;\n"
    "  float2 depth_range;\n"
    "  float2 pan;\n"
    "  float2 lighting_mix;\n"
    "  float4 light_camera;\n"
    "  float4 base_colour;\n"
    "  float4 flat_colour;\n"
    "  float projection_scale;\n"
    "  int use_lighting;\n"
    "};\n"
    "struct raster_vertex {\n"
    "  float4 position [[position]];\n"
    "  float3 camera_pos;\n"
    "};\n"
    "vertex raster_vertex vertex_main(uint vertex_id [[vertex_id]],\n"
    "    const device packed_float3 *positions [[buffer(0)]],\n"
    "    constant draw_uniforms &u [[buffer(1)]]) {\n"
    "  float4 camera_pos = u.model_to_camera * float4(float3(positions[vertex_id]), 1.0);\n"
    "  float near_depth = u.depth_range.x;\n"
    "  float far_depth = u.depth_range.y;\n"
    "  float camera_z = camera_pos.z;\n"
    "  float clip_w = camera_z;\n"
    "  const float clip_w_epsilon = 0.0001;\n"
    "  if (abs(clip_w) < clip_w_epsilon) {\n"
    "    clip_w = (clip_w < 0.0) ? -clip_w_epsilon : clip_w_epsilon;\n"
    "  }\n"
    "  float clip_x = (camera_pos.x * u.projection_scale + u.pan.x * camera_z) / u.viewport_half.x;\n"
    "  float clip_y = (camera_pos.y * u.projection_scale + u.pan.y * camera_z) / u.viewport_half.y;\n"
    "  // metal clips depth to 0..1 rather than -1..1, so the range maps near to 0 and far to w; it stays affine in 1/z after the divide\n"
    "  float clip_z = far_depth * (camera_z - near_depth) / (far_depth - near_depth);\n"
    "  raster_vertex out;\n"
    "  out.position = float4(clip_x, clip_y, clip_z, clip_w);\n"
    "  out.camera_pos = camera_pos.xyz;\n"
    "  return out;\n"
    "}\n"
    "fragment float4 fragment_shaded(raster_vertex in [[stage_in]],\n"
    "    uint primitive_id [[primitive_id]],\n"
    "    const device packed_float3 *face_normals [[buffer(0)]],\n"
    "    constant draw_uniforms &u [[buffer(1)]]) {\n"
    "  // triangles share vertices, so the flat normal comes per triangle from a buffer rather than per vertex\n"
    "  float3x3 rotation = float3x3(u.model_to_camera[0].xyz, u.model_to_camera[1].xyz, u.model_to_camera[2].xyz);\n"
    "  float3 normal_camera = normalize(rotation * float3(face_normals[primitive_id]));\n"
    "  float3 to_light_camera = normalize(u.light_camera.xyz - in.camera_pos);\n"
    "  float diffuse = max(dot(normal_camera, to_light_camera), 0.0);\n"
    "  float intensity = min(1.0, u.lighting_mix.x + u.lighting_mix.y * diffuse);\n"
    "  return float4(u.base_colour.rgb * intensity, 1.0);\n"
    "}\n"
    "fragment float4 fragment_flat(raster_vertex in [[stage_in]],\n"
    "    constant draw_uniforms &u [[buffer(1)]]) {\n"
    "  return u.flat_colour;\n"
    "}\n";

// one uploaded mesh: shared positions with triangle and line index lists
@interface gpu_mesh : NSObject {
@public
    id<MTLBuffer> positions;
    id<MTLBuffer> triangle_indices;
    id<MTLBuffer> face_normals;
    id<MTLBuffer> line_indices;
    NSUInteger triangle_index_count;
    NSUInteger line_index_count;
}
@end

@implementation gpu_mesh
@end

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

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> queue = nil;
static CAMetalLayer *metal_layer = nil;
static id<MTLRenderPipelineState> shaded_pipeline = nil;
static id<MTLRenderPipelineState> flat_pipeline = nil;
static id<MTLDepthStencilState> depth_write_state = nil;
static id<MTLDepthStencilState> shadow_state = nil;
static id<MTLTexture> depth_stencil_texture = nil;
static NSMutableArray<id> *meshes = nil;

// the frame being built between fill_background and update_display
static id<CAMetalDrawable> frame_drawable = nil;
static id<MTLCommandBuffer> frame_commands = nil;
static id<MTLRenderCommandEncoder> frame_encoder = nil;
static int frame_committed = 0;

// returns a pipeline drawing into the layer with depth and stencil, with alpha blending for the shadow
static id<MTLRenderPipelineState> create_pipeline(id<MTLLibrary> library, NSString *fragment_name) {
    MTLRenderPipelineDescriptor *descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction = [library newFunctionWithName:@"vertex_main"];
    descriptor.fragmentFunction = [library newFunctionWithName:fragment_name];
    descriptor.colorAttachments[0].pixelFormat = metal_layer.pixelFormat;
    descriptor.colorAttachments[0].blendingEnabled = YES;
    descriptor.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    descriptor.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    descriptor.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
    descriptor.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    descriptor.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;

    NSError *error = nil;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) fprintf(stderr, "error: could not create the %s pipeline: %s\n", fragment_name.UTF8String, error.localizedDescription.UTF8String);
    return pipeline;
}

// builds the shader library, pipelines and depth states
static int create_render_state(void) {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:shader_source options:nil error:&error];
    if (!library) {
        fprintf(stderr, "error: shader compile failed: %s\n", error.localizedDescription.UTF8String);
        return 0;
    }

    shaded_pipeline = create_pipeline(library, @"fragment_shaded");
    flat_pipeline = create_pipeline(library, @"fragment_flat");
    if (!shaded_pipeline || !flat_pipeline) return 0;

    MTLDepthStencilDescriptor *depth = [[MTLDepthStencilDescriptor alloc] init];
    depth.depthCompareFunction = MTLCompareFunctionLess;
    depth.depthWriteEnabled = YES;
    depth_write_state = [device newDepthStencilStateWithDescriptor:depth];

    // a flattened closed mesh covers most pixels twice, so the stencil lets only the first blend through
    MTLStencilDescriptor *first_only = [[MTLStencilDescriptor alloc] init];
    first_only.stencilCompareFunction = MTLCompareFunctionEqual;
    first_only.depthStencilPassOperation = MTLStencilOperationIncrementClamp;
    MTLDepthStencilDescriptor *shadow = [[MTLDepthStencilDescriptor alloc] init];
    shadow.depthCompareFunction = MTLCompareFunctionLess;
    shadow.depthWriteEnabled = NO;
    shadow.frontFaceStencil = first_only;
    shadow.backFaceStencil = first_only;
    shadow_state = [device newDepthStencilStateWithDescriptor:shadow];

    if (!depth_write_state || !shadow_state) {
        fprintf(stderr, "error: could not create depth and stencil states\n");
        return 0;
    }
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

// accumulates scroll input for frame-based consumption
static void scroll_callback(GLFWwindow *window, double xoffset, double yoffset) {
    (void)window;
    (void)xoffset;
    // accumulate wheel movement so the main loop can consume it once per frame
    scroll_offset += (float)yoffset;
}

// initialises glfw, the metal layer and render state
int init_renderer(int width, int height, const char *title) {
    @autoreleasepool {
        screen_width = width;
        screen_height = height;
        if (!glfwInit()) return 0;

        // metal draws into a layer on the window, so glfw creates no opengl context
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
        screen = glfwCreateWindow(width, height, title, NULL, NULL);
        if (!screen) {
            fprintf(stderr, "error: could not create a window\n");
            return 0;
        }

        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "error: no metal device\n");
            return 0;
        }
        queue = [device newCommandQueue];
        meshes = [NSMutableArray array];
        if (!queue || !meshes) {
            fprintf(stderr, "error: could not create a metal command queue\n");
            return 0;
        }

        int framebuffer_width = 0;
        int framebuffer_height = 0;
        glfwGetFramebufferSize(screen, &framebuffer_width, &framebuffer_height);

        NSWindow *window = glfwGetCocoaWindow(screen);
        metal_layer = [CAMetalLayer layer];
        metal_layer.device = device;
        metal_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        // snapshots copy the drawable back to the cpu, which a framebuffer-only layer forbids
        metal_layer.framebufferOnly = NO;
        // matches an unlocked frame rate rather than the monitor refresh
        metal_layer.displaySyncEnabled = NO;
        metal_layer.maximumDrawableCount = MAX_DRAWABLES_IN_FLIGHT;
        metal_layer.contentsScale = window.backingScaleFactor;
        metal_layer.drawableSize = CGSizeMake(framebuffer_width, framebuffer_height);
        window.contentView.layer = metal_layer;
        window.contentView.wantsLayer = YES;

        MTLTextureDescriptor *depth = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
            width:(NSUInteger)framebuffer_width height:(NSUInteger)framebuffer_height mipmapped:NO];
        depth.usage = MTLTextureUsageRenderTarget;
        depth.storageMode = MTLStorageModePrivate;
        depth_stencil_texture = [device newTextureWithDescriptor:depth];
        if (!depth_stencil_texture) {
            fprintf(stderr, "error: could not create a %dx%d depth buffer\n", framebuffer_width, framebuffer_height);
            return 0;
        }

        if (!create_render_state()) return 0;

        // set scroll callback for camera zoom
        glfwSetScrollCallback(screen, scroll_callback);

        // initialise drag tracking from current cursor position
        glfwGetCursorPos(screen, &last_cursor_x, &last_cursor_y);
        was_left_mouse_down = 0;

        last_time = glfwGetTime();
        return 1;
    }
}

// tears down gpu state and closes the window
void quit_renderer(void) {
    @autoreleasepool {
        if (frame_commands && !frame_committed) {
            [frame_encoder endEncoding];
            [frame_commands commit];
        }
        [frame_commands waitUntilCompleted];
        frame_encoder = nil;
        frame_commands = nil;
        frame_drawable = nil;
        meshes = nil;
        shaded_pipeline = nil;
        flat_pipeline = nil;
        depth_write_state = nil;
        shadow_state = nil;
        depth_stencil_texture = nil;
        metal_layer = nil;
        queue = nil;
        device = nil;

        if (screen) glfwDestroyWindow(screen);
        glfwTerminate();
    }
}

// polls events and reports whether the app should exit
int events_quit(void) {
    @autoreleasepool {
        // handles system events and checks for escape key
        glfwPollEvents();
        if (glfwWindowShouldClose(screen) || glfwGetKey(screen, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            return 1;
        }
        return 0;
    }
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

// ends the frame's draws and sends them to the gpu, so the caller can wait on or read back the result
static void commit_frame(void) {
    if (!frame_commands || frame_committed) return;
    [frame_encoder endEncoding];
    frame_encoder = nil;
    [frame_commands commit];
    frame_committed = 1;
}

// starts timing gpu work; the frame's command buffer carries its own gpu timestamps, so there is nothing to create
int renderer_begin_gpu_timer(void) {
    return 1;
}

// sends the frame's draws, waits for them and returns their gpu time in milliseconds
double renderer_end_gpu_timer_ms(void) {
    @autoreleasepool {
        if (!frame_commands) return 0.0;
        commit_frame();
        [frame_commands waitUntilCompleted];
        return (frame_commands.GPUEndTime - frame_commands.GPUStartTime) * MILLISECONDS_PER_SECOND;
    }
}

// captures the frame drawn so far and writes it as a binary ppm image
int renderer_capture_framebuffer_ppm(const char *path) {
    @autoreleasepool {
        if (!path || !frame_drawable || !frame_commands || frame_committed) return 0;

        id<MTLTexture> texture = frame_drawable.texture;
        NSUInteger width = texture.width;
        NSUInteger height = texture.height;
        NSUInteger row_bytes = width * BGRA_COMPONENT_COUNT;
        id<MTLBuffer> readback = [device newBufferWithLength:row_bytes * height options:MTLResourceStorageModeShared];
        if (!readback) {
            fprintf(stderr, "error: could not allocate a %lux%lu readback buffer\n", (unsigned long)width, (unsigned long)height);
            return 0;
        }

        [frame_encoder endEncoding];
        frame_encoder = nil;
        id<MTLBlitCommandEncoder> blit = [frame_commands blitCommandEncoder];
        [blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
            sourceSize:MTLSizeMake(width, height, 1) toBuffer:readback destinationOffset:0
            destinationBytesPerRow:row_bytes destinationBytesPerImage:row_bytes * height];
        [blit endEncoding];
        [frame_commands commit];
        frame_committed = 1;
        [frame_commands waitUntilCompleted];

        FILE *out = fopen(path, "wb");
        if (!out) return 0;
        fprintf(out, "P6\n%lu %lu\n%d\n", (unsigned long)width, (unsigned long)height, PPM_MAX_VALUE);

        // metal textures start at the top row, so rows go out in order; only the channel order changes
        const unsigned char *pixels = readback.contents;
        unsigned char *row = malloc(width * RGB_COMPONENT_COUNT);
        if (!row) {
            fclose(out);
            return 0;
        }
        for (NSUInteger y = 0; y < height; y++) {
            const unsigned char *source = pixels + y * row_bytes;
            for (NSUInteger x = 0; x < width; x++) {
                row[x * RGB_COMPONENT_COUNT + 0] = source[x * BGRA_COMPONENT_COUNT + BGRA_RED];
                row[x * RGB_COMPONENT_COUNT + 1] = source[x * BGRA_COMPONENT_COUNT + BGRA_GREEN];
                row[x * RGB_COMPONENT_COUNT + 2] = source[x * BGRA_COMPONENT_COUNT + BGRA_BLUE];
            }
            fwrite(row, 1, width * RGB_COMPONENT_COUNT, out);
        }
        free(row);
        return fclose(out) == 0;
    }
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
    @autoreleasepool {
        if (!positions || !triangles || !edges) return -1;
        if (point_count <= 0 || triangle_count <= 0 || edge_count < 0) return -1;

        gpu_mesh *mesh = [[gpu_mesh alloc] init];
        size_t line_index_bytes = (size_t)(edge_count > 0 ? edge_count : 1) * EDGE_VERTEX_COUNT * sizeof(uint32_t);
        mesh->positions = [device newBufferWithLength:(size_t)point_count * RGB_COMPONENT_COUNT * sizeof(float) options:MTLResourceStorageModeShared];
        mesh->triangle_indices = [device newBufferWithLength:(size_t)triangle_count * TRIANGLE_VERTEX_COUNT * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        mesh->face_normals = [device newBufferWithLength:(size_t)triangle_count * RGB_COMPONENT_COUNT * sizeof(float) options:MTLResourceStorageModeShared];
        mesh->line_indices = [device newBufferWithLength:line_index_bytes options:MTLResourceStorageModeShared];
        if (!mesh->positions || !mesh->triangle_indices || !mesh->face_normals || !mesh->line_indices) {
            fprintf(stderr, "error: could not create mesh buffers for %d triangles\n", triangle_count);
            return -1;
        }

        float *position_data = mesh->positions.contents;
        for (int i = 0; i < point_count; i++) {
            position_data[i * RGB_COMPONENT_COUNT + 0] = positions[i].x;
            position_data[i * RGB_COMPONENT_COUNT + 1] = positions[i].y;
            position_data[i * RGB_COMPONENT_COUNT + 2] = positions[i].z;
        }

        uint32_t *triangle_indices = mesh->triangle_indices.contents;
        float *face_normals = mesh->face_normals.contents;
        for (int i = 0; i < triangle_count; i++) {
            triangle_indices[i * TRIANGLE_VERTEX_COUNT + 0] = (uint32_t)triangles[i].a;
            triangle_indices[i * TRIANGLE_VERTEX_COUNT + 1] = (uint32_t)triangles[i].b;
            triangle_indices[i * TRIANGLE_VERTEX_COUNT + 2] = (uint32_t)triangles[i].c;
            write_triangle_normal(positions[triangles[i].a], positions[triangles[i].b], positions[triangles[i].c], &face_normals[i * RGB_COMPONENT_COUNT]);
        }

        uint32_t *line_indices = mesh->line_indices.contents;
        for (int i = 0; i < edge_count; i++) {
            line_indices[i * EDGE_VERTEX_COUNT + 0] = (uint32_t)edges[i].start;
            line_indices[i * EDGE_VERTEX_COUNT + 1] = (uint32_t)edges[i].end;
        }

        mesh->triangle_index_count = (NSUInteger)triangle_count * TRIANGLE_VERTEX_COUNT;
        mesh->line_index_count = (NSUInteger)edge_count * EDGE_VERTEX_COUNT;

        // freed slots are reused, so mesh ids stay small and stable
        NSUInteger slot = [meshes indexOfObject:[NSNull null]];
        if (slot == NSNotFound) {
            [meshes addObject:mesh];
            return (int)meshes.count - 1;
        }
        meshes[slot] = mesh;
        return (int)slot;
    }
}

// returns the uploaded mesh with the given id, or nil when the id is free or out of range
static gpu_mesh *mesh_for_id(int mesh_id) {
    if (mesh_id < 0 || (NSUInteger)mesh_id >= meshes.count) return nil;
    id mesh = meshes[(NSUInteger)mesh_id];
    return mesh == [NSNull null] ? nil : mesh;
}

// frees one uploaded gpu mesh by id
void renderer_free_gpu_mesh(int mesh_id) {
    @autoreleasepool {
        if (!mesh_for_id(mesh_id)) return;
        meshes[(NSUInteger)mesh_id] = [NSNull null];
    }
}

// fills the uniforms every draw shares, from a row-major model_to_camera matrix
static draw_uniforms base_uniforms(const float *model_to_camera, float pan_x, float pan_y) {
    draw_uniforms uniforms = {0};
    // metal matrices are column-major, so the row-major input goes in transposed
    for (int row = 0; row < 4; row++) {
        for (int column = 0; column < 4; column++) {
            uniforms.model_to_camera[column * 4 + row] = model_to_camera[row * 4 + column];
        }
    }
    uniforms.viewport_half[0] = screen_width * VIEWPORT_HALF_SCALE;
    uniforms.viewport_half[1] = screen_height * VIEWPORT_HALF_SCALE;
    uniforms.depth_range[0] = RENDER_NEAR_DEPTH;
    uniforms.depth_range[1] = RENDER_FAR_DEPTH;
    uniforms.pan[0] = pan_x;
    uniforms.pan[1] = pan_y;
    uniforms.lighting_mix[0] = RENDER_AMBIENT_LIGHT;
    uniforms.lighting_mix[1] = RENDER_DIFFUSE_LIGHT_SCALE;
    uniforms.projection_scale = RENDER_PROJECTION_SCALE;
    return uniforms;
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
    @autoreleasepool {
        gpu_mesh *mesh = mesh_for_id(mesh_id);
        if (!mesh || !model_to_camera || !frame_encoder) return;

        draw_uniforms uniforms = base_uniforms(model_to_camera, pan_x, pan_y);
        uniforms.light_camera[0] = light_camera_x;
        uniforms.light_camera[1] = light_camera_y;
        uniforms.light_camera[2] = light_camera_z;
        uniforms.base_colour[0] = base_r / COLOUR_MAX_COMPONENT;
        uniforms.base_colour[1] = base_g / COLOUR_MAX_COMPONENT;
        uniforms.base_colour[2] = base_b / COLOUR_MAX_COMPONENT;
        uniforms.flat_colour[0] = wire_r / COLOUR_MAX_COMPONENT;
        uniforms.flat_colour[1] = wire_g / COLOUR_MAX_COMPONENT;
        uniforms.flat_colour[2] = wire_b / COLOUR_MAX_COMPONENT;
        uniforms.flat_colour[3] = OPAQUE_ALPHA;
        uniforms.use_lighting = !wireframe;

        [frame_encoder setDepthStencilState:depth_write_state];
        [frame_encoder setVertexBuffer:mesh->positions offset:0 atIndex:VERTEX_POSITIONS_SLOT];
        [frame_encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:DRAW_UNIFORMS_SLOT];
        [frame_encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:DRAW_UNIFORMS_SLOT];

        if (wireframe) {
            if (mesh->line_index_count == 0) return;
            [frame_encoder setRenderPipelineState:flat_pipeline];
            [frame_encoder setCullMode:MTLCullModeNone];
            [frame_encoder drawIndexedPrimitives:MTLPrimitiveTypeLine indexCount:mesh->line_index_count
                indexType:MTLIndexTypeUInt32 indexBuffer:mesh->line_indices indexBufferOffset:0];
        } else {
            [frame_encoder setRenderPipelineState:shaded_pipeline];
            [frame_encoder setCullMode:MTLCullModeBack];
            [frame_encoder setFrontFacingWinding:MTLWindingClockwise];
            [frame_encoder setFragmentBuffer:mesh->face_normals offset:0 atIndex:FACE_NORMALS_SLOT];
            [frame_encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh->triangle_index_count
                indexType:MTLIndexTypeUInt32 indexBuffer:mesh->triangle_indices indexBufferOffset:0];
        }
    }
}

// draws a mesh flattened by model_to_camera as a flat black shadow that darkens each pixel once
void renderer_draw_shadow(int mesh_id, const float *model_to_camera, float alpha) {
    @autoreleasepool {
        gpu_mesh *mesh = mesh_for_id(mesh_id);
        if (!mesh || !model_to_camera || !frame_encoder) return;

        draw_uniforms uniforms = base_uniforms(model_to_camera, NO_PAN, NO_PAN);
        uniforms.flat_colour[0] = SHADOW_RGB[0];
        uniforms.flat_colour[1] = SHADOW_RGB[1];
        uniforms.flat_colour[2] = SHADOW_RGB[2];
        uniforms.flat_colour[3] = alpha;

        [frame_encoder setRenderPipelineState:flat_pipeline];
        [frame_encoder setDepthStencilState:shadow_state];
        [frame_encoder setStencilReferenceValue:STENCIL_UNTOUCHED];
        // flattening turns about half the triangles over, so both windings must draw
        [frame_encoder setCullMode:MTLCullModeNone];
        [frame_encoder setVertexBuffer:mesh->positions offset:0 atIndex:VERTEX_POSITIONS_SLOT];
        [frame_encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:DRAW_UNIFORMS_SLOT];
        [frame_encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:DRAW_UNIFORMS_SLOT];
        [frame_encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh->triangle_index_count
            indexType:MTLIndexTypeUInt32 indexBuffer:mesh->triangle_indices indexBufferOffset:0];
    }
}

// starts a new frame on the next drawable, cleared to the given colour with depth and stencil reset
void fill_background(int r, int g, int b) {
    @autoreleasepool {
        // a frame left open by a caller that never presented is sent without being shown
        if (frame_commands && !frame_committed) commit_frame();

        frame_drawable = [metal_layer nextDrawable];
        if (!frame_drawable) {
            fprintf(stderr, "error: the metal layer gave no drawable\n");
            frame_commands = nil;
            return;
        }
        frame_commands = [queue commandBuffer];
        frame_committed = 0;

        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = frame_drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(r / COLOUR_MAX_COMPONENT, g / COLOUR_MAX_COMPONENT, b / COLOUR_MAX_COMPONENT, 1.0);
        pass.depthAttachment.texture = depth_stencil_texture;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionDontCare;
        pass.depthAttachment.clearDepth = CLEAR_DEPTH;
        pass.stencilAttachment.texture = depth_stencil_texture;
        pass.stencilAttachment.loadAction = MTLLoadActionClear;
        pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
        pass.stencilAttachment.clearStencil = STENCIL_UNTOUCHED;
        frame_encoder = [frame_commands renderCommandEncoderWithDescriptor:pass];
    }
}

// presents the frame and updates fps in the title bar
void update_display(void) {
    @autoreleasepool {
        if (frame_drawable) {
            // a capture or gpu timer has already sent the draws, so presenting needs a command buffer of its own
            if (frame_committed) {
                id<MTLCommandBuffer> present = [queue commandBuffer];
                [present presentDrawable:frame_drawable];
                [present commit];
            } else {
                [frame_encoder endEncoding];
                [frame_commands presentDrawable:frame_drawable];
                [frame_commands commit];
            }
        }
        frame_encoder = nil;
        frame_commands = nil;
        frame_drawable = nil;
        frame_committed = 0;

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
    }
}
