#include "renderer.h"
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#import <MetalFX/MetalFX.h>
#include <simd/simd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
#define SHADER_LIBRARY_PATH "graphix.metallib"
#define MAX_TRACE_INSTANCES 8
#define TRACE_SAMPLES_PER_FRAME 4
// a moving frame without the denoiser is replaced by the next, so it takes fewer samples to keep motion smooth
#define TRACE_MOVING_SAMPLES_PER_FRAME 2
// one sample's radiance cap; a lit white surface is about 1.3, so the moving cap cuts the specks of rare paths through glass to the sun
#define TRACE_SAMPLE_CLAMP 16.0f
#define TRACE_MOVING_SAMPLE_CLAMP 2.0f
// a still view stops tracing at this many samples per pixel, so a converged frame leaves the gpu idle
#define TRACE_STILL_SAMPLE_LIMIT 1024
// the traced view runs the gpu for at most this share of the time, so the window server keeps gpu time to draw the desktop
#define TRACE_GPU_SHARE 0.5
// a rest never runs longer than this, so a slow frame cannot stall input
#define TRACE_MAX_REST_SECONDS 0.1
#define TRACE_THREADGROUP_SIDE 8
#define TRACE_MATERIAL_FLOOR 4
#define TRACE_LIGHT_HALF_ANGLE_RADIANS 0.05f
#define TRACE_INSTANCE_MASK 0xFF
// each traced triangle carries its face normal, then one smoothed normal per corner
#define TRACE_NORMALS_PER_TRIANGLE 4
// neighbours more than 60 degrees from a face keep a hard edge, so a cube stays sharp
#define TRACE_CREASE_COSINE 0.5f
// a moving traced frame is this many times smaller in each axis, then denoised and scaled back up
#define DENOISE_SCALE 2
// two changed frames in a row count as motion, so a one-off change such as a new material still accumulates
#define DENOISE_MOVING_FRAMES 2
// after motion stops, the last denoised frame stays on screen until the full-size sum has this many samples
#define DENOISE_HOLD_SAMPLES 32
#define DENOISE_JITTER_PERIOD 32
#define HALTON_X_BASE 2
#define HALTON_Y_BASE 3
#define MOTION_ROWS_PER_INSTANCE 3
#define SRGB_LINEAR_LIMIT 0.04045f
#define SRGB_LINEAR_SLOPE 12.92f
#define SRGB_OFFSET 0.055f
#define SRGB_SCALE 1.055f
#define SRGB_EXPONENT 2.4f

// buffer slots shared with src/shaders.metal
#define VERTEX_POSITIONS_SLOT 0
#define DRAW_UNIFORMS_SLOT 1
#define FACE_NORMALS_SLOT 0
#define TRACE_FRAME_SLOT 0
#define TRACE_INSTANCES_SLOT 1
#define TRACE_SCENE_SLOT 2
#define TRACE_MOTION_SLOT 3
#define TRACE_SUM_TEXTURE_SLOT 0
#define DENOISE_COLOUR_TEXTURE_SLOT 0
#define DENOISE_DEPTH_TEXTURE_SLOT 1
#define DENOISE_MOTION_TEXTURE_SLOT 2
#define DENOISE_NORMAL_TEXTURE_SLOT 3
#define DENOISE_DIFFUSE_TEXTURE_SLOT 4
#define DENOISE_SPECULAR_TEXTURE_SLOT 5
#define DENOISE_ROUGHNESS_TEXTURE_SLOT 6
#define TONE_MAP_WEIGHT_SLOT 0
#define TONE_MAP_INPUT_TEXTURE_SLOT 0
#define TONE_MAP_OUTPUT_TEXTURE_SLOT 1

static const float RENDER_NEAR_DEPTH = 0.05f;
static const float RENDER_AMBIENT_LIGHT = 0.15f;
static const float RENDER_DIFFUSE_LIGHT_SCALE = 0.85f;
static const float SHADOW_RGB[RGB_COMPONENT_COUNT] = {0.0f, 0.0f, 0.0f};

// per-draw values, laid out to match draw_uniforms in src/shaders.metal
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
    float fade_range[2];
} draw_uniforms;

// one traced instance, laid out to match trace_instance in src/shaders.metal
typedef struct {
    float normal_columns[3][4];
    float camera_to_object_rows[3][4];
    float albedo[4];
    float grid[4];
    float fade[4];
    uint32_t material;
    uint32_t padding;
    uint64_t normals;
} trace_instance;

// per-frame values, laid out to match trace_frame in src/shaders.metal
typedef struct {
    float light_camera[4];
    float up_camera[4];
    float pixel_to_camera[2];
    uint32_t size[2];
    uint32_t sample_index;
    uint32_t sample_count;
    float depth_range[2];
    float jitter[2];
    float sample_clamp;
    float padding;
    float backdrop[4];
} trace_frame;

// everything a traced frame depends on, so an unchanged scene keeps adding to the same image
typedef struct {
    trace_instance instances[MAX_TRACE_INSTANCES];
    MTLPackedFloat4x3 transforms[MAX_TRACE_INSTANCES];
    int mesh_ids[MAX_TRACE_INSTANCES];
    int instance_count;
    float light_camera[3];
    float up_camera[3];
} trace_scene;

// one uploaded mesh: shared positions with triangle and line index lists, and its ray tracing structure once traced
@interface gpu_mesh : NSObject {
@public
    id<MTLBuffer> positions;
    id<MTLBuffer> triangle_indices;
    id<MTLBuffer> face_normals;
    id<MTLBuffer> line_indices;
    id<MTLAccelerationStructure> acceleration;
    id<MTLBuffer> trace_normals;
    NSUInteger triangle_index_count;
    NSUInteger line_index_count;
}
@end

@implementation gpu_mesh
@end

// the colour picked in the system colour panel, as 0-255 srgb, written only when the panel changes it
static int picked_rgb[RGB_COMPONENT_COUNT] = {0, 0, 0};

// receives the colour panel's changes
@interface colour_listener : NSObject
- (void)colour_changed:(NSColorPanel *)panel;
@end

@implementation colour_listener
- (void)colour_changed:(NSColorPanel *)panel {
    NSColor *colour = [panel.color colorUsingColorSpace:NSColorSpace.sRGBColorSpace];
    // a pattern or other colour with no srgb form keeps the last pick
    if (!colour) return;
    picked_rgb[0] = (int)lround(colour.redComponent * COLOUR_MAX_COMPONENT);
    picked_rgb[1] = (int)lround(colour.greenComponent * COLOUR_MAX_COMPONENT);
    picked_rgb[2] = (int)lround(colour.blueComponent * COLOUR_MAX_COMPONENT);
}
@end

static colour_listener *colour_panel_listener = nil;

static GLFWwindow *screen = NULL;
static int screen_width = 0;
static int screen_height = 0;
static double last_time = 0;
static int frames = 0;
static double current_fps = DEFAULT_FPS_VALUE;
static float scroll_offset = 0.0f;
// where the cursor was on the last read of one mouse button's drag, and whether the button was down then
typedef struct {
    int was_down;
    double last_x;
    double last_y;
} mouse_drag;

static mouse_drag left_drag = {0};
static mouse_drag right_drag = {0};

static id<MTLDevice> device = nil;
static id<MTLCommandQueue> queue = nil;
static CAMetalLayer *metal_layer = nil;
static id<MTLRenderPipelineState> shaded_pipeline = nil;
static id<MTLRenderPipelineState> flat_pipeline = nil;
static id<MTLDepthStencilState> depth_write_state = nil;
static id<MTLDepthStencilState> shadow_state = nil;
static id<MTLTexture> depth_stencil_texture = nil;
static NSMutableArray<id> *meshes = nil;

// path tracing state: the scene being gathered this frame, the last traced one and its running sum
static id<MTLComputePipelineState> trace_pipeline = nil;
static id<MTLComputePipelineState> tone_map_pipeline = nil;
static id<MTLComputePipelineState> trace_denoise_pipeline = nil;
static id<MTLFXTemporalDenoisedScaler> denoiser = nil;
static id<MTLTexture> denoise_colour, denoise_depth, denoise_motion, denoise_normal;
static id<MTLTexture> denoise_diffuse, denoise_specular, denoise_roughness, denoise_output;
static int trace_changed_frames = 0;
static uint32_t denoise_frame_index = 0;
// the denoiser's history and its output both match the scene of the last traced frame
static BOOL denoise_history_valid = NO;
static BOOL denoise_output_current = NO;
static id<MTLTexture> trace_sum_texture = nil;
static trace_scene trace_pending;
static trace_scene trace_previous;
static uint32_t trace_sample_index = 0;
static uint32_t trace_sample_limit = TRACE_STILL_SAMPLE_LIMIT;
static BOOL trace_snapshot = NO;
// written by the completion handler of the last traced frame, read on the main thread
static _Atomic double trace_gpu_seconds = 0.0;
static double trace_resume_seconds = 0.0;
static BOOL frame_traced = NO;

// the instance structure is rebuilt each frame, so each frame in flight gets its own copy
static id<MTLBuffer> trace_descriptor_buffers[MAX_DRAWABLES_IN_FLIGHT];
static id<MTLAccelerationStructure> trace_scenes[MAX_DRAWABLES_IN_FLIGHT];
static id<MTLBuffer> trace_scratch_buffers[MAX_DRAWABLES_IN_FLIGHT];
static int trace_slot = 0;
static dispatch_semaphore_t trace_slots_free = nil;

// the frame being built between fill_background and update_display
static id<CAMetalDrawable> frame_drawable = nil;
static id<MTLCommandBuffer> frame_commands = nil;
static id<MTLRenderCommandEncoder> frame_encoder = nil;
static int frame_committed = 0;
static int background_rgb[RGB_COMPONENT_COUNT] = {0};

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

// loads the shader library that make builds, then creates the pipelines and depth states
static int create_render_state(void) {
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@SHADER_LIBRARY_PATH] error:&error];
    if (!library) {
        fprintf(stderr, "error: could not load %s: %s\n", SHADER_LIBRARY_PATH, error.localizedDescription.UTF8String);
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

    // without ray tracing support the raster views still work, so only tracing reports the gap
    if (!device.supportsRaytracing) return 1;
    id<MTLFunction> trace_function = [library newFunctionWithName:@"trace_kernel"];
    trace_pipeline = trace_function ? [device newComputePipelineStateWithFunction:trace_function error:&error] : nil;
    if (!trace_pipeline) {
        fprintf(stderr, "error: could not create the trace pipeline: %s\n", error ? error.localizedDescription.UTF8String : "no trace_kernel");
        return 0;
    }
    id<MTLFunction> trace_denoise_function = [library newFunctionWithName:@"trace_denoise_kernel"];
    trace_denoise_pipeline = trace_denoise_function ? [device newComputePipelineStateWithFunction:trace_denoise_function error:&error] : nil;
    if (!trace_denoise_pipeline) {
        fprintf(stderr, "error: could not create the denoise trace pipeline: %s\n", error ? error.localizedDescription.UTF8String : "no trace_denoise_kernel");
        return 0;
    }
    id<MTLFunction> tone_map_function = [library newFunctionWithName:@"tone_map_kernel"];
    tone_map_pipeline = tone_map_function ? [device newComputePipelineStateWithFunction:tone_map_function error:&error] : nil;
    if (!tone_map_pipeline) {
        fprintf(stderr, "error: could not create the tone map pipeline: %s\n", error ? error.localizedDescription.UTF8String : "no tone_map_kernel");
        return 0;
    }
    return 1;
}

// returns a private texture the gpu can read and write, or nil
static id<MTLTexture> new_gpu_texture(MTLPixelFormat format, NSUInteger width, NSUInteger height, MTLTextureUsage usage) {
    MTLTextureDescriptor *descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
    descriptor.usage = usage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    descriptor.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:descriptor];
}

// creates the metalfx denoiser and its textures for a framebuffer, or leaves tracing at full size where metalfx cannot denoise
static void create_denoiser(NSUInteger width, NSUInteger height) {
    if (![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:device]) {
        fprintf(stderr, "note: metalfx cannot denoise on this gpu, so moving traced frames stay at full size\n");
        return;
    }
    NSUInteger input_width = (width + DENOISE_SCALE - 1) / DENOISE_SCALE;
    NSUInteger input_height = (height + DENOISE_SCALE - 1) / DENOISE_SCALE;
    MTLFXTemporalDenoisedScalerDescriptor *descriptor = [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
    descriptor.colorTextureFormat = MTLPixelFormatRGBA16Float;
    descriptor.depthTextureFormat = MTLPixelFormatR32Float;
    descriptor.motionTextureFormat = MTLPixelFormatRG16Float;
    descriptor.normalTextureFormat = MTLPixelFormatRGBA16Float;
    descriptor.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
    descriptor.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
    descriptor.roughnessTextureFormat = MTLPixelFormatR16Float;
    descriptor.outputTextureFormat = MTLPixelFormatRGBA16Float;
    descriptor.inputWidth = input_width;
    descriptor.inputHeight = input_height;
    descriptor.outputWidth = width;
    descriptor.outputHeight = height;
    id<MTLFXTemporalDenoisedScaler> scaler = [descriptor newTemporalDenoisedScalerWithDevice:device];
    if (!scaler) {
        fprintf(stderr, "error: could not create the metalfx denoiser, so moving traced frames stay at full size\n");
        return;
    }

    denoise_colour = new_gpu_texture(MTLPixelFormatRGBA16Float, input_width, input_height, scaler.colorTextureUsage);
    denoise_depth = new_gpu_texture(MTLPixelFormatR32Float, input_width, input_height, scaler.depthTextureUsage);
    denoise_motion = new_gpu_texture(MTLPixelFormatRG16Float, input_width, input_height, scaler.motionTextureUsage);
    denoise_normal = new_gpu_texture(MTLPixelFormatRGBA16Float, input_width, input_height, scaler.normalTextureUsage);
    denoise_diffuse = new_gpu_texture(MTLPixelFormatRGBA16Float, input_width, input_height, scaler.diffuseAlbedoTextureUsage);
    denoise_specular = new_gpu_texture(MTLPixelFormatRGBA16Float, input_width, input_height, scaler.specularAlbedoTextureUsage);
    denoise_roughness = new_gpu_texture(MTLPixelFormatR16Float, input_width, input_height, scaler.roughnessTextureUsage);
    denoise_output = new_gpu_texture(MTLPixelFormatRGBA16Float, width, height, scaler.outputTextureUsage);
    if (!denoise_colour || !denoise_depth || !denoise_motion || !denoise_normal
        || !denoise_diffuse || !denoise_specular || !denoise_roughness || !denoise_output) {
        fprintf(stderr, "error: could not create %lux%lu denoiser textures, so moving traced frames stay at full size\n",
            (unsigned long)input_width, (unsigned long)input_height);
        return;
    }
    scaler.colorTexture = denoise_colour;
    scaler.depthTexture = denoise_depth;
    scaler.motionTexture = denoise_motion;
    scaler.normalTexture = denoise_normal;
    scaler.diffuseAlbedoTexture = denoise_diffuse;
    scaler.specularAlbedoTexture = denoise_specular;
    scaler.roughnessTexture = denoise_roughness;
    scaler.outputTexture = denoise_output;
    // motion is written in input pixels, and depth grows away from the camera
    scaler.motionVectorScaleX = 1.0f;
    scaler.motionVectorScaleY = 1.0f;
    scaler.depthReversed = NO;
    scaler.preExposure = 1.0f;
    denoiser = scaler;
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

        MTLTextureDescriptor *sum = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
            width:(NSUInteger)framebuffer_width height:(NSUInteger)framebuffer_height mipmapped:NO];
        sum.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        sum.storageMode = MTLStorageModePrivate;
        trace_sum_texture = [device newTextureWithDescriptor:sum];
        trace_slots_free = dispatch_semaphore_create(MAX_DRAWABLES_IN_FLIGHT);
        if (!trace_sum_texture || !trace_slots_free) {
            fprintf(stderr, "error: could not create a %dx%d trace buffer\n", framebuffer_width, framebuffer_height);
            return 0;
        }
        if (device.supportsRaytracing) create_denoiser((NSUInteger)framebuffer_width, (NSUInteger)framebuffer_height);
        for (int i = 0; i < MAX_DRAWABLES_IN_FLIGHT; i++) {
            trace_descriptor_buffers[i] = [device newBufferWithLength:MAX_TRACE_INSTANCES * sizeof(MTLAccelerationStructureInstanceDescriptor)
                options:MTLResourceStorageModeShared];
            if (!trace_descriptor_buffers[i]) {
                fprintf(stderr, "error: could not create trace instance buffers\n");
                return 0;
            }
        }

        // set scroll callback for camera zoom
        glfwSetScrollCallback(screen, scroll_callback);

        left_drag = (mouse_drag){0};
        right_drag = (mouse_drag){0};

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
        trace_pipeline = nil;
        tone_map_pipeline = nil;
        trace_denoise_pipeline = nil;
        denoiser = nil;
        denoise_colour = denoise_depth = denoise_motion = denoise_normal = nil;
        denoise_diffuse = denoise_specular = denoise_roughness = denoise_output = nil;
        trace_sum_texture = nil;
        for (int i = 0; i < MAX_DRAWABLES_IN_FLIGHT; i++) {
            trace_descriptor_buffers[i] = nil;
            trace_scenes[i] = nil;
            trace_scratch_buffers[i] = nil;
        }
        trace_slots_free = nil;
        if (colour_panel_listener) {
            NSColorPanel.sharedColorPanel.target = nil;
            colour_panel_listener = nil;
        }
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

// writes the cursor's movement since the last read while the button stays held, or zero, and returns whether it is held
static int read_mouse_drag(int button, mouse_drag *drag, float *out_delta_x, float *out_delta_y) {
    *out_delta_x = 0.0f;
    *out_delta_y = 0.0f;
    if (!screen) return 0;

    double cursor_x = 0.0;
    double cursor_y = 0.0;
    glfwGetCursorPos(screen, &cursor_x, &cursor_y);

    int is_down = glfwGetMouseButton(screen, button) == GLFW_PRESS;
    if (is_down && drag->was_down) {
        *out_delta_x = (float)(cursor_x - drag->last_x);
        *out_delta_y = (float)(cursor_y - drag->last_y);
    }

    drag->last_x = cursor_x;
    drag->last_y = cursor_y;
    drag->was_down = is_down;
    return is_down;
}

// writes cursor delta while left mouse button is held, and returns whether it is held
int get_left_mouse_drag_delta(float *out_delta_x, float *out_delta_y) {
    if (!out_delta_x || !out_delta_y) return 0;
    return read_mouse_drag(GLFW_MOUSE_BUTTON_LEFT, &left_drag, out_delta_x, out_delta_y);
}

// writes the cursor position in window points from the window centre, x rightwards and y downwards
void get_cursor_offset(float *out_x, float *out_y) {
    *out_x = 0.0f;
    *out_y = 0.0f;
    if (!screen) return;
    double cursor_x = 0.0;
    double cursor_y = 0.0;
    int width = 0;
    int height = 0;
    glfwGetCursorPos(screen, &cursor_x, &cursor_y);
    glfwGetWindowSize(screen, &width, &height);
    *out_x = (float)(cursor_x - width * VIEWPORT_HALF_SCALE);
    *out_y = (float)(cursor_y - height * VIEWPORT_HALF_SCALE);
}

// writes cursor delta while right mouse button is held, and returns whether it is held
int get_right_mouse_drag_delta(float *out_delta_x, float *out_delta_y) {
    if (!out_delta_x || !out_delta_y) return 0;
    return read_mouse_drag(GLFW_MOUSE_BUTTON_RIGHT, &right_drag, out_delta_x, out_delta_y);
}

// shows the system colour panel starting from the given 0-255 colour, which becomes the picked colour
void renderer_show_colour_panel(int r, int g, int b) {
    @autoreleasepool {
        if (!colour_panel_listener) colour_panel_listener = [colour_listener new];
        picked_rgb[0] = r;
        picked_rgb[1] = g;
        picked_rgb[2] = b;
        NSColorPanel *panel = NSColorPanel.sharedColorPanel;
        panel.showsAlpha = NO;
        panel.continuous = YES;
        panel.target = nil;
        panel.color = [NSColor colorWithSRGBRed:r / COLOUR_MAX_COMPONENT green:g / COLOUR_MAX_COMPONENT blue:b / COLOUR_MAX_COMPONENT alpha:OPAQUE_ALPHA];
        // the target is set after the colour, so the starting colour does not come back as a pick
        panel.target = colour_panel_listener;
        panel.action = @selector(colour_changed:);
        [panel orderFront:nil];
    }
}

// writes the colour last picked in the colour panel as 0-255 srgb
void renderer_picked_colour(int out_rgb[3]) {
    for (int i = 0; i < RGB_COMPONENT_COUNT; i++) out_rgb[i] = picked_rgb[i];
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
    uniforms.depth_range[1] = RENDERER_FAR_DEPTH;
    uniforms.pan[0] = pan_x;
    uniforms.pan[1] = pan_y;
    uniforms.lighting_mix[0] = RENDER_AMBIENT_LIGHT;
    uniforms.lighting_mix[1] = RENDER_DIFFUSE_LIGHT_SCALE;
    uniforms.projection_scale = RENDERER_PROJECTION_SCALE;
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
    int wire_b,
    float fade_start,
    float fade_end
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
        uniforms.fade_range[0] = fade_start;
        uniforms.fade_range[1] = fade_end;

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
        background_rgb[0] = r;
        background_rgb[1] = g;
        background_rgb[2] = b;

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
                // traced frames wait for the display, so a converged view that only tone maps does not redraw faster than it is shown
                metal_layer.displaySyncEnabled = frame_traced && !trace_snapshot;
                [frame_commands presentDrawable:frame_drawable];
                [frame_commands commit];
            }
        }
        frame_encoder = nil;
        frame_commands = nil;
        frame_drawable = nil;
        frame_committed = 0;
        frame_traced = NO;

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

// returns the linear value of one 0-255 srgb colour component
static float srgb_to_linear(int component) {
    float c = component / COLOUR_MAX_COMPONENT;
    if (c <= SRGB_LINEAR_LIMIT) return c / SRGB_LINEAR_SLOPE;
    return powf((c + SRGB_OFFSET) / SRGB_SCALE, SRGB_EXPONENT);
}

// adds one instance of a mesh to the scene being traced this frame, from a row-major rigid model_to_camera matrix
static trace_instance *add_trace_instance(int mesh_id, const float *model_to_camera, int r, int g, int b) {
    if (!mesh_for_id(mesh_id) || !model_to_camera) return NULL;
    if (trace_pending.instance_count >= MAX_TRACE_INSTANCES) {
        fprintf(stderr, "error: more than %d traced instances in one frame\n", MAX_TRACE_INSTANCES);
        return NULL;
    }
    int index = trace_pending.instance_count++;
    trace_instance *instance = &trace_pending.instances[index];
    MTLPackedFloat4x3 *transform = &trace_pending.transforms[index];
    memset(instance, 0, sizeof(*instance));
    memset(transform, 0, sizeof(*transform));
    trace_pending.mesh_ids[index] = mesh_id;

    for (int column = 0; column < 4; column++) {
        transform->columns[column].x = model_to_camera[0 * 4 + column];
        transform->columns[column].y = model_to_camera[1 * 4 + column];
        transform->columns[column].z = model_to_camera[2 * 4 + column];
    }
    // the transforms are rigid, so the rotation turns normals and its transpose undoes it
    for (int i = 0; i < 3; i++) {
        float undo_translation = 0.0f;
        for (int k = 0; k < 3; k++) {
            instance->normal_columns[i][k] = model_to_camera[k * 4 + i];
            instance->camera_to_object_rows[i][k] = model_to_camera[k * 4 + i];
            undo_translation -= model_to_camera[k * 4 + i] * model_to_camera[k * 4 + 3];
        }
        instance->camera_to_object_rows[i][3] = undo_translation;
    }
    instance->albedo[0] = srgb_to_linear(r);
    instance->albedo[1] = srgb_to_linear(g);
    instance->albedo[2] = srgb_to_linear(b);
    instance->albedo[3] = OPAQUE_ALPHA;
    return instance;
}

// adds a mesh in one material and srgb colour to the scene traced this frame
void renderer_trace_mesh(int mesh_id, const float *model_to_camera, int material, int r, int g, int b) {
    if (material < 0 || material >= RENDERER_MATERIAL_COUNT) return;
    trace_instance *instance = add_trace_instance(mesh_id, model_to_camera, r, g, b);
    if (instance) instance->material = (uint32_t)material;
}

// adds a floor mesh, with grid lines every grid_spacing along world x and z, to the scene traced this frame
void renderer_trace_floor(int mesh_id, const float *world_to_camera, float grid_spacing, int r, int g, int b, int grid_r, int grid_g, int grid_b, float fade_start, float fade_end) {
    trace_instance *instance = add_trace_instance(mesh_id, world_to_camera, r, g, b);
    if (!instance) return;
    instance->material = TRACE_MATERIAL_FLOOR;
    instance->grid[0] = srgb_to_linear(grid_r);
    instance->grid[1] = srgb_to_linear(grid_g);
    instance->grid[2] = srgb_to_linear(grid_b);
    instance->grid[3] = grid_spacing;
    instance->fade[0] = fade_start;
    instance->fade[1] = fade_end;
}

// builds a ray tracing structure on the gpu and waits for it, or returns nil with a message
static id<MTLAccelerationStructure> build_acceleration_structure(MTLAccelerationStructureDescriptor *descriptor) {
    MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:descriptor];
    id<MTLAccelerationStructure> structure = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 1) options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    if (!structure || !scratch || !commands) {
        fprintf(stderr, "error: could not allocate a %lu byte ray tracing structure\n", (unsigned long)sizes.accelerationStructureSize);
        return nil;
    }
    id<MTLAccelerationStructureCommandEncoder> encoder = [commands accelerationStructureCommandEncoder];
    [encoder buildAccelerationStructure:structure descriptor:descriptor scratchBuffer:scratch scratchBufferOffset:0];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "error: building a ray tracing structure failed: %s\n", commands.error.localizedDescription.UTF8String);
        return nil;
    }
    return structure;
}

// returns four normals per triangle for tracing: the face normal, then each corner's, averaged by area over the faces round that corner within the crease angle
static id<MTLBuffer> build_trace_normals(gpu_mesh *mesh) {
    NSUInteger point_count = mesh->positions.length / (RGB_COMPONENT_COUNT * sizeof(float));
    NSUInteger corner_count = mesh->triangle_index_count;
    NSUInteger triangle_count = corner_count / TRIANGLE_VERTEX_COUNT;
    const float *positions = mesh->positions.contents;
    const uint32_t *corners = mesh->triangle_indices.contents;

    id<MTLBuffer> normals = [device newBufferWithLength:triangle_count * TRACE_NORMALS_PER_TRIANGLE * RGB_COMPONENT_COUNT * sizeof(float) options:MTLResourceStorageModeShared];
    simd_float3 *weighted = malloc(triangle_count * sizeof(simd_float3));
    uint32_t *first_face = calloc(point_count + 1, sizeof(uint32_t));
    uint32_t *next_slot = malloc(point_count * sizeof(uint32_t));
    uint32_t *faces_round = malloc(corner_count * sizeof(uint32_t));
    if (!normals || !weighted || !first_face || !next_slot || !faces_round) {
        fprintf(stderr, "error: could not allocate tracing normals for %lu triangles\n", (unsigned long)triangle_count);
        free(weighted);
        free(first_face);
        free(next_slot);
        free(faces_round);
        return nil;
    }

    // the cross product's length is twice the face's area, which weights bigger faces more
    for (NSUInteger t = 0; t < triangle_count; t++) {
        const float *a = &positions[corners[t * TRIANGLE_VERTEX_COUNT + 0] * RGB_COMPONENT_COUNT];
        const float *b = &positions[corners[t * TRIANGLE_VERTEX_COUNT + 1] * RGB_COMPONENT_COUNT];
        const float *c = &positions[corners[t * TRIANGLE_VERTEX_COUNT + 2] * RGB_COMPONENT_COUNT];
        simd_float3 ab = simd_make_float3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        simd_float3 ac = simd_make_float3(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
        weighted[t] = simd_cross(ab, ac);
    }

    // faces round each point, packed one point after another
    for (NSUInteger i = 0; i < corner_count; i++) first_face[corners[i] + 1]++;
    for (NSUInteger p = 0; p < point_count; p++) {
        first_face[p + 1] += first_face[p];
        next_slot[p] = first_face[p];
    }
    for (NSUInteger i = 0; i < corner_count; i++) faces_round[next_slot[corners[i]]++] = (uint32_t)(i / TRIANGLE_VERTEX_COUNT);

    float *out = normals.contents;
    for (NSUInteger t = 0; t < triangle_count; t++) {
        float face_length = simd_length(weighted[t]);
        simd_float3 face = face_length > NORMAL_EPSILON ? weighted[t] / face_length : simd_make_float3(0.0f, 0.0f, NORMAL_FALLBACK_Z);
        simd_float3 written[TRACE_NORMALS_PER_TRIANGLE] = {face};
        for (int k = 0; k < TRIANGLE_VERTEX_COUNT; k++) {
            uint32_t p = corners[t * TRIANGLE_VERTEX_COUNT + (NSUInteger)k];
            simd_float3 sum = simd_make_float3(0.0f, 0.0f, 0.0f);
            for (uint32_t j = first_face[p]; j < first_face[p + 1]; j++) {
                simd_float3 other = weighted[faces_round[j]];
                if (simd_dot(face, other) >= TRACE_CREASE_COSINE * simd_length(other)) sum += other;
            }
            float sum_length = simd_length(sum);
            written[k + 1] = sum_length > NORMAL_EPSILON ? sum / sum_length : face;
        }
        for (int k = 0; k < TRACE_NORMALS_PER_TRIANGLE; k++) {
            float *slot = &out[(t * TRACE_NORMALS_PER_TRIANGLE + (NSUInteger)k) * RGB_COMPONENT_COUNT];
            slot[0] = written[k].x;
            slot[1] = written[k].y;
            slot[2] = written[k].z;
        }
    }

    free(weighted);
    free(first_face);
    free(next_slot);
    free(faces_round);
    return normals;
}

// returns the mesh's ray tracing structure, building it and its tracing normals the first time the mesh is traced
static id<MTLAccelerationStructure> mesh_acceleration(gpu_mesh *mesh) {
    if (mesh->acceleration) return mesh->acceleration;
    mesh->trace_normals = build_trace_normals(mesh);
    if (!mesh->trace_normals) return nil;
    MTLAccelerationStructureTriangleGeometryDescriptor *geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geometry.vertexBuffer = mesh->positions;
    geometry.vertexStride = RGB_COMPONENT_COUNT * sizeof(float);
    geometry.indexBuffer = mesh->triangle_indices;
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.triangleCount = mesh->triangle_index_count / TRIANGLE_VERTEX_COUNT;
    geometry.opaque = YES;
    MTLPrimitiveAccelerationStructureDescriptor *descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    descriptor.geometryDescriptors = @[geometry];
    mesh->acceleration = build_acceleration_structure(descriptor);
    return mesh->acceleration;
}

// traces the scene gathered since the last call into the frame, lit by a small sun at the camera-space light position
// returns the radical inverse of index in base, a low-discrepancy value in [0, 1)
static float halton(uint32_t index, uint32_t base) {
    float value = 0.0f;
    float digit_scale = 1.0f / (float)base;
    for (uint32_t i = index; i > 0; i /= base) {
        value += (float)(i % base) * digit_scale;
        digit_scale /= (float)base;
    }
    return value;
}

// writes, per instance, the rows that take a point from this frame's camera space to where it was last frame
static void write_motion_rows(const trace_scene *now, const trace_scene *before, float rows[][4]) {
    // a changed instance list has no last frame to point back to, so its points stay still
    BOOL same_instances = before->instance_count == now->instance_count
        && memcmp(before->mesh_ids, now->mesh_ids, sizeof(now->mesh_ids)) == 0;
    for (int i = 0; i < now->instance_count; i++) {
        const MTLPackedFloat4x3 *previous = same_instances ? &before->transforms[i] : &now->transforms[i];
        const trace_instance *instance = &now->instances[i];
        for (int r = 0; r < MOTION_ROWS_PER_INSTANCE; r++) {
            float *row = rows[i * MOTION_ROWS_PER_INSTANCE + r];
            for (int c = 0; c < 4; c++) {
                float value = c == 3 ? previous->columns[3].elements[r] : 0.0f;
                for (int k = 0; k < 3; k++) value += previous->columns[k].elements[r] * instance->camera_to_object_rows[k][c];
                row[c] = value;
            }
        }
    }
}

// returns the projection the denoiser assumes, matching the trace's rays and the depth it writes
static simd_float4x4 trace_view_to_clip(const trace_frame *frame) {
    float near = frame->depth_range[0];
    float far = frame->depth_range[1];
    simd_float4x4 clip = {0};
    clip.columns[0][0] = 1.0f / frame->pixel_to_camera[0];
    clip.columns[1][1] = 1.0f / frame->pixel_to_camera[1];
    clip.columns[2][2] = far / (far - near);
    clip.columns[2][3] = 1.0f;
    clip.columns[3][2] = -near * far / (far - near);
    return clip;
}

// maps a radiance texture, divided by weight, onto the drawable
static void encode_tone_map(id<MTLComputeCommandEncoder> encoder, id<MTLTexture> radiance, float weight, id<MTLTexture> output) {
    [encoder setComputePipelineState:tone_map_pipeline];
    [encoder setBytes:&weight length:sizeof(weight) atIndex:TONE_MAP_WEIGHT_SLOT];
    [encoder setTexture:radiance atIndex:TONE_MAP_INPUT_TEXTURE_SLOT];
    [encoder setTexture:output atIndex:TONE_MAP_OUTPUT_TEXTURE_SLOT];
    [encoder dispatchThreads:MTLSizeMake(output.width, output.height, 1)
        threadsPerThreadgroup:MTLSizeMake(TRACE_THREADGROUP_SIDE, TRACE_THREADGROUP_SIDE, 1)];
}

// lets a snapshot trace at full speed until it reaches its target
void renderer_trace_for_snapshot(int samples) {
    trace_snapshot = YES;
    if ((uint32_t)samples > trace_sample_limit) trace_sample_limit = (uint32_t)samples;
}

int renderer_trace_frame(float light_camera_x, float light_camera_y, float light_camera_z, float up_camera_x, float up_camera_y, float up_camera_z, int backdrop_b) {
    @autoreleasepool {
        trace_scene scene = trace_pending;
        trace_pending.instance_count = 0;
        if (!trace_pipeline) {
            fprintf(stderr, "error: this gpu has no metal ray tracing\n");
            return -1;
        }
        if (!frame_commands || frame_committed || scene.instance_count == 0) return 0;

        // unused slots stay zero so the scene compares by its bytes
        memset(&scene.instances[scene.instance_count], 0, sizeof(trace_instance) * (size_t)(MAX_TRACE_INSTANCES - scene.instance_count));
        memset(&scene.transforms[scene.instance_count], 0, sizeof(MTLPackedFloat4x3) * (size_t)(MAX_TRACE_INSTANCES - scene.instance_count));
        memset(&scene.mesh_ids[scene.instance_count], 0, sizeof(int) * (size_t)(MAX_TRACE_INSTANCES - scene.instance_count));
        scene.light_camera[0] = light_camera_x;
        scene.light_camera[1] = light_camera_y;
        scene.light_camera[2] = light_camera_z;
        scene.up_camera[0] = up_camera_x;
        scene.up_camera[1] = up_camera_y;
        scene.up_camera[2] = up_camera_z;

        NSMutableArray<id<MTLAccelerationStructure>> *structures = [NSMutableArray arrayWithCapacity:(NSUInteger)scene.instance_count];
        NSMutableArray<id<MTLBuffer>> *normal_buffers = [NSMutableArray arrayWithCapacity:(NSUInteger)scene.instance_count];
        for (int i = 0; i < scene.instance_count; i++) {
            gpu_mesh *mesh = mesh_for_id(scene.mesh_ids[i]);
            id<MTLAccelerationStructure> structure = mesh ? mesh_acceleration(mesh) : nil;
            if (!structure) return -1;
            scene.instances[i].normals = mesh->trace_normals.gpuAddress;
            [structures addObject:structure];
            [normal_buffers addObject:mesh->trace_normals];
        }

        BOOL changed = memcmp(&scene, &trace_previous, sizeof(scene)) != 0;
        frame_traced = YES;
        if (!changed && trace_sample_index >= trace_sample_limit) {
            // the background clear's encoder ends without drawing, as the tone map covers every pixel
            [frame_encoder endEncoding];
            frame_encoder = nil;
            id<MTLComputeCommandEncoder> tone_map = [frame_commands computeCommandEncoder];
            encode_tone_map(tone_map, trace_sum_texture, (float)trace_sample_index, frame_drawable.texture);
            [tone_map endEncoding];
            return (int)trace_sample_index;
        }

        double now = CACurrentMediaTime();
        double rest_seconds = MIN(trace_resume_seconds - now, TRACE_MAX_REST_SECONDS);
        if (!trace_snapshot && rest_seconds > 0.0) {
            [NSThread sleepForTimeInterval:rest_seconds];
            now = CACurrentMediaTime();
        }

        float motion_rows[MAX_TRACE_INSTANCES * MOTION_ROWS_PER_INSTANCE][4];
        write_motion_rows(&scene, &trace_previous, motion_rows);
        trace_previous = scene;
        trace_changed_frames = changed ? trace_changed_frames + 1 : 0;
        // the denoiser blurs refraction into a frosted look, so moving glass shows raw full-size samples instead
        BOOL has_glass = NO;
        for (int i = 0; i < scene.instance_count; i++) {
            if (scene.instances[i].material == RENDERER_MATERIAL_GLASS) has_glass = YES;
        }
        BOOL denoise = denoiser && !has_glass && trace_changed_frames >= DENOISE_MOVING_FRAMES;
        if (changed) {
            trace_sample_index = 0;
            if (!denoise) denoise_output_current = NO;
        }

        dispatch_semaphore_wait(trace_slots_free, DISPATCH_TIME_FOREVER);
        trace_slot = (trace_slot + 1) % MAX_DRAWABLES_IN_FLIGHT;
        id<MTLBuffer> descriptor_buffer = trace_descriptor_buffers[trace_slot];
        MTLAccelerationStructureInstanceDescriptor *descriptors = descriptor_buffer.contents;
        for (int i = 0; i < scene.instance_count; i++) {
            descriptors[i] = (MTLAccelerationStructureInstanceDescriptor){0};
            descriptors[i].transformationMatrix = scene.transforms[i];
            descriptors[i].options = MTLAccelerationStructureInstanceOptionOpaque;
            descriptors[i].mask = TRACE_INSTANCE_MASK;
            descriptors[i].accelerationStructureIndex = (uint32_t)i;
        }

        MTLInstanceAccelerationStructureDescriptor *scene_descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
        scene_descriptor.instancedAccelerationStructures = structures;
        scene_descriptor.instanceCount = (NSUInteger)scene.instance_count;
        scene_descriptor.instanceDescriptorBuffer = descriptor_buffer;
        scene_descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:scene_descriptor];
        // the slot's structure only grows, so a steady scene allocates nothing per frame
        if (!trace_scenes[trace_slot] || trace_scenes[trace_slot].size < sizes.accelerationStructureSize) {
            trace_scenes[trace_slot] = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        }
        if (!trace_scratch_buffers[trace_slot] || trace_scratch_buffers[trace_slot].length < sizes.buildScratchBufferSize) {
            trace_scratch_buffers[trace_slot] = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 1) options:MTLResourceStorageModePrivate];
        }
        if (!trace_scenes[trace_slot] || !trace_scratch_buffers[trace_slot]) {
            dispatch_semaphore_signal(trace_slots_free);
            fprintf(stderr, "error: could not allocate the traced scene structure\n");
            return -1;
        }
        dispatch_semaphore_t slots_free = trace_slots_free;
        [frame_commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            trace_gpu_seconds = done.GPUEndTime - done.GPUStartTime;
            dispatch_semaphore_signal(slots_free);
        }];
        // frames overlap on the gpu, so traced frames start at least their gpu time over the share apart, taken from the last finished frame
        trace_resume_seconds = now + trace_gpu_seconds / TRACE_GPU_SHARE;

        // the trace covers every pixel, so the background clear's encoder ends without drawing
        [frame_encoder endEncoding];
        frame_encoder = nil;

        id<MTLAccelerationStructureCommandEncoder> build = [frame_commands accelerationStructureCommandEncoder];
        [build buildAccelerationStructure:trace_scenes[trace_slot] descriptor:scene_descriptor scratchBuffer:trace_scratch_buffers[trace_slot] scratchBufferOffset:0];
        [build endEncoding];

        id<MTLTexture> output = frame_drawable.texture;
        trace_frame frame = {0};
        frame.light_camera[0] = light_camera_x;
        frame.light_camera[1] = light_camera_y;
        frame.light_camera[2] = light_camera_z;
        frame.light_camera[3] = cosf(TRACE_LIGHT_HALF_ANGLE_RADIANS);
        frame.up_camera[0] = up_camera_x;
        frame.up_camera[1] = up_camera_y;
        frame.up_camera[2] = up_camera_z;
        frame.pixel_to_camera[0] = screen_width * VIEWPORT_HALF_SCALE / RENDERER_PROJECTION_SCALE;
        frame.pixel_to_camera[1] = screen_height * VIEWPORT_HALF_SCALE / RENDERER_PROJECTION_SCALE;
        frame.depth_range[0] = RENDER_NEAR_DEPTH;
        frame.depth_range[1] = RENDERER_FAR_DEPTH;
        frame.sample_count = TRACE_SAMPLES_PER_FRAME;
        frame.sample_clamp = TRACE_SAMPLE_CLAMP;
        frame.backdrop[0] = srgb_to_linear(background_rgb[0]);
        frame.backdrop[1] = srgb_to_linear(background_rgb[1]);
        frame.backdrop[2] = srgb_to_linear(background_rgb[2]);
        frame.backdrop[3] = backdrop_b ? 1.0f : 0.0f;
        MTLSize group = MTLSizeMake(TRACE_THREADGROUP_SIDE, TRACE_THREADGROUP_SIDE, 1);

        id<MTLComputeCommandEncoder> trace = [frame_commands computeCommandEncoder];
        [trace setBytes:scene.instances length:sizeof(trace_instance) * (size_t)scene.instance_count atIndex:TRACE_INSTANCES_SLOT];
        [trace setAccelerationStructure:trace_scenes[trace_slot] atBufferIndex:TRACE_SCENE_SLOT];
        // the scene reaches the mesh structures and normals only through addresses, so they must be made resident here
        for (NSUInteger i = 0; i < structures.count; i++) {
            [trace useResource:structures[i] usage:MTLResourceUsageRead];
            [trace useResource:normal_buffers[i] usage:MTLResourceUsageRead];
        }

        if (denoise) {
            uint32_t jitter_index = denoise_frame_index % DENOISE_JITTER_PERIOD + 1;
            frame.size[0] = (uint32_t)denoise_colour.width;
            frame.size[1] = (uint32_t)denoise_colour.height;
            frame.sample_index = denoise_frame_index * TRACE_SAMPLES_PER_FRAME;
            frame.jitter[0] = halton(jitter_index, HALTON_X_BASE) - 0.5f;
            frame.jitter[1] = halton(jitter_index, HALTON_Y_BASE) - 0.5f;
            [trace setComputePipelineState:trace_denoise_pipeline];
            [trace setBytes:&frame length:sizeof(frame) atIndex:TRACE_FRAME_SLOT];
            [trace setBytes:motion_rows length:sizeof(motion_rows[0]) * MOTION_ROWS_PER_INSTANCE * (size_t)scene.instance_count atIndex:TRACE_MOTION_SLOT];
            [trace setTexture:denoise_colour atIndex:DENOISE_COLOUR_TEXTURE_SLOT];
            [trace setTexture:denoise_depth atIndex:DENOISE_DEPTH_TEXTURE_SLOT];
            [trace setTexture:denoise_motion atIndex:DENOISE_MOTION_TEXTURE_SLOT];
            [trace setTexture:denoise_normal atIndex:DENOISE_NORMAL_TEXTURE_SLOT];
            [trace setTexture:denoise_diffuse atIndex:DENOISE_DIFFUSE_TEXTURE_SLOT];
            [trace setTexture:denoise_specular atIndex:DENOISE_SPECULAR_TEXTURE_SLOT];
            [trace setTexture:denoise_roughness atIndex:DENOISE_ROUGHNESS_TEXTURE_SLOT];
            [trace dispatchThreads:MTLSizeMake(denoise_colour.width, denoise_colour.height, 1) threadsPerThreadgroup:group];
            [trace endEncoding];

            // metalfx takes the jitter as the pixel centre's offset from the sample, the opposite sign to ours
            denoiser.jitterOffsetX = -frame.jitter[0];
            denoiser.jitterOffsetY = -frame.jitter[1];
            denoiser.shouldResetHistory = !denoise_history_valid;
            denoiser.worldToViewMatrix = matrix_identity_float4x4;
            denoiser.viewToClipMatrix = trace_view_to_clip(&frame);
            [denoiser encodeToCommandBuffer:frame_commands];
            denoise_history_valid = YES;
            denoise_output_current = YES;
            denoise_frame_index++;

            id<MTLComputeCommandEncoder> tone_map = [frame_commands computeCommandEncoder];
            encode_tone_map(tone_map, denoise_output, 1.0f, output);
            [tone_map endEncoding];
            return 0;
        }

        denoise_history_valid = NO;
        frame.size[0] = (uint32_t)output.width;
        frame.size[1] = (uint32_t)output.height;
        frame.sample_index = trace_sample_index;
        if (changed && !trace_snapshot) {
            frame.sample_count = TRACE_MOVING_SAMPLES_PER_FRAME;
            frame.sample_clamp = TRACE_MOVING_SAMPLE_CLAMP;
        }
        [trace setComputePipelineState:trace_pipeline];
        [trace setBytes:&frame length:sizeof(frame) atIndex:TRACE_FRAME_SLOT];
        [trace setTexture:trace_sum_texture atIndex:TRACE_SUM_TEXTURE_SLOT];
        [trace dispatchThreads:MTLSizeMake(output.width, output.height, 1) threadsPerThreadgroup:group];
        trace_sample_index += frame.sample_count;

        // a few samples are noisier than the denoised frame of the same still scene, so that frame stays up until the sum overtakes it
        if (denoise_output_current && trace_sample_index < DENOISE_HOLD_SAMPLES) {
            encode_tone_map(trace, denoise_output, 1.0f, output);
        } else {
            denoise_output_current = NO;
            encode_tone_map(trace, trace_sum_texture, (float)trace_sample_index, output);
        }
        [trace endEncoding];
        return (int)trace_sample_index;
    }
}
