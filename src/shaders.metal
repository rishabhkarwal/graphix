#include <metal_stdlib>
using namespace metal;

// per-draw values, laid out to match draw_uniforms in src/renderer.m
struct draw_uniforms {
    float4x4 model_to_camera;
    float2 viewport_half;
    float2 depth_range;
    float2 pan;
    float2 lighting_mix;
    float4 light_camera;
    float4 base_colour;
    float4 flat_colour;
    float projection_scale;
    int use_lighting;
    float2 fade_range;
};

struct raster_vertex {
    float4 position [[position]];
    float3 camera_pos;
};

// projects one vertex with the viewer's own perspective, keeping its camera-space position for lighting
vertex raster_vertex vertex_main(
    uint vertex_id [[vertex_id]],
    const device packed_float3 *positions [[buffer(0)]],
    constant draw_uniforms &u [[buffer(1)]]
) {
    float4 camera_pos = u.model_to_camera * float4(float3(positions[vertex_id]), 1.0);
    float near_depth = u.depth_range.x;
    float far_depth = u.depth_range.y;
    float camera_z = camera_pos.z;
    float clip_w = camera_z;
    const float clip_w_epsilon = 0.0001;
    if (abs(clip_w) < clip_w_epsilon) {
        clip_w = (clip_w < 0.0) ? -clip_w_epsilon : clip_w_epsilon;
    }
    float clip_x = (camera_pos.x * u.projection_scale + u.pan.x * camera_z) / u.viewport_half.x;
    float clip_y = (camera_pos.y * u.projection_scale + u.pan.y * camera_z) / u.viewport_half.y;
    // metal clips depth to 0..1 rather than -1..1, so the range maps near to 0 and far to w; it stays affine in 1/z after the divide
    float clip_z = far_depth * (camera_z - near_depth) / (far_depth - near_depth);
    raster_vertex out;
    out.position = float4(clip_x, clip_y, clip_z, clip_w);
    out.camera_pos = camera_pos.xyz;
    return out;
}

// returns how far a camera-space point has faded into the background, from 0 at the range's start to 1 at its end, or 0 with no range
static float distance_fade(float3 camera_pos, float2 fade_range) {
    if (fade_range.y <= 0.0) return 0.0;
    return smoothstep(fade_range.x, fade_range.y, length(camera_pos));
}

// lights one flat-shaded triangle with ambient plus diffuse from the point light
fragment float4 fragment_shaded(
    raster_vertex in [[stage_in]],
    uint primitive_id [[primitive_id]],
    const device packed_float3 *face_normals [[buffer(0)]],
    constant draw_uniforms &u [[buffer(1)]]
) {
    // triangles share vertices, so the flat normal comes per triangle from a buffer rather than per vertex
    float3x3 rotation = float3x3(u.model_to_camera[0].xyz, u.model_to_camera[1].xyz, u.model_to_camera[2].xyz);
    float3 normal_camera = normalize(rotation * float3(face_normals[primitive_id]));
    float3 to_light_camera = normalize(u.light_camera.xyz - in.camera_pos);
    float diffuse = max(dot(normal_camera, to_light_camera), 0.0);
    float intensity = min(1.0, u.lighting_mix.x + u.lighting_mix.y * diffuse);
    // the raster background is black, so fading is darkening
    return float4(u.base_colour.rgb * intensity * (1.0 - distance_fade(in.camera_pos, u.fade_range)), 1.0);
}

// returns one flat colour, for lines and the planar shadow
fragment float4 fragment_flat(
    raster_vertex in [[stage_in]],
    constant draw_uniforms &u [[buffer(1)]]
) {
    return float4(u.flat_colour.rgb * (1.0 - distance_fade(in.camera_pos, u.fade_range)), u.flat_colour.a);
}

// the path tracer runs one compute thread per pixel, adding to a running sum while the scene holds still

#include <metal_raytracing>
using namespace metal::raytracing;

#define MATERIAL_MATTE 0
#define MATERIAL_PLASTIC 1
#define MATERIAL_METAL 2
#define MATERIAL_GLASS 3
#define MATERIAL_FLOOR 4

constant int MAX_BOUNCES = 8;
constant uint NORMALS_PER_TRIANGLE = 4;
constant int ROULETTE_FROM_BOUNCE = 3;
constant int MAX_SHADOW_CROSSINGS = 8;
constant float MIN_SURVIVAL = 0.05;
constant float RAY_OFFSET = 0.0005;
constant float FAR_DISTANCE = 1.0e6;
constant float GLASS_INDEX = 1.5;
constant float PLASTIC_REFLECTANCE = 0.04;
constant float PLASTIC_ROUGHNESS = 0.04;
constant float METAL_ROUGHNESS = 0.18;
constant float GRID_HALF_WIDTH = 0.015;
// light arriving from the whole sun on a surface facing it, so its size changes only how soft shadows are
constant float SUN_IRRADIANCE = 4.0;
// after a diffuse bounce a mirror path can only find the sun by chance, so it sees a wider, dimmer sun with the same irradiance
constant float CAUSTIC_SUN_HALF_ANGLE = 0.4;
constant float3 SKY_ZENITH = float3(0.30, 0.36, 0.45);
constant float3 SKY_HORIZON = float3(0.55, 0.55, 0.55);
constant float3 SKY_GROUND = float3(0.06, 0.06, 0.06);
constant float PI_F = 3.14159265;

// one traced instance, laid out to match trace_instance in src/renderer.m
struct trace_instance {
    float4 normal_columns[3];
    float4 camera_to_object_rows[3];
    float4 albedo;
    float4 grid;
    float4 fade;
    uint material;
    uint padding;
    // per triangle: the face normal, then the smoothed normal at each corner
    const device packed_float3 *normals;
};

// per-frame values, laid out to match trace_frame in src/renderer.m
struct trace_frame {
    float4 light_camera;
    float4 up_camera;
    float2 pixel_to_camera;
    uint2 size;
    uint sample_index;
    uint sample_count;
    float2 depth_range;
    float2 jitter;
    // the brightest one sample may be, lower while moving, as no later samples average a speck away
    float sample_clamp;
    float padding;
    // rgb, and w above zero when camera rays that miss show it instead of the sky
    float4 backdrop;
};

// what the first hit of a pixel's ray looks like, for the denoiser
struct primary_surface {
    float3 position;
    float3 normal;
    float3 diffuse;
    float3 specular;
    float roughness;
    uint instance;
    bool hit;
};

// returns a well-mixed hash of v, after the pcg hash in jarzynski and olano 2020
static uint hash_pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// returns a uniform random number in [0, 1) and advances the seed
static float random_unit(thread uint &seed) {
    seed = hash_pcg(seed);
    return float(seed) * (1.0 / 4294967296.0);
}

// returns two unit vectors that complete n to a right-handed basis, after duff et al. 2017
static void basis_around(float3 n, thread float3 &tangent, thread float3 &bitangent) {
    float sign = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sign + n.z);
    float b = n.x * n.y * a;
    tangent = float3(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    bitangent = float3(b, sign + n.y * n.y * a, -n.y);
}

// returns a cosine-weighted direction about n
static float3 sample_cosine(float3 n, thread uint &seed) {
    float r = sqrt(random_unit(seed));
    float phi = 2.0 * PI_F * random_unit(seed);
    float3 t, b;
    basis_around(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - r * r)));
}

// returns a uniform direction inside the cone of the given cosine about axis
static float3 sample_cone(float3 axis, float cos_max, thread uint &seed) {
    float cos_theta = mix(cos_max, 1.0, random_unit(seed));
    float sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    float phi = 2.0 * PI_F * random_unit(seed);
    float3 t, b;
    basis_around(axis, t, b);
    return normalize(t * (sin_theta * cos(phi)) + b * (sin_theta * sin(phi)) + axis * cos_theta);
}

// returns a uniform point inside the unit sphere
static float3 sample_ball(thread uint &seed) {
    float3 p = float3(random_unit(seed), random_unit(seed), random_unit(seed)) * 2.0 - 1.0;
    return p * (pow(random_unit(seed), 1.0 / 3.0) / max(length(p), 1.0e-6));
}

// returns schlick's fresnel reflectance for normal-incidence reflectance f0
static float fresnel_schlick(float cos_theta, float f0) {
    float m = 1.0 - cos_theta;
    return f0 + (1.0 - f0) * m * m * m * m * m;
}

// returns the direction leaving glass about a normal, reflected or refracted by chance in fresnel proportion
static float3 glass_scatter(float3 direction, float3 normal, float eta, thread uint &seed, thread bool &reflected) {
    float cos_in = min(1.0, dot(-direction, normal));
    float3 refracted = refract(direction, normal, eta);
    float reflectance = length_squared(refracted) == 0.0 ? 1.0 : fresnel_schlick(cos_in, PLASTIC_REFLECTANCE);
    reflected = random_unit(seed) < reflectance;
    return reflected ? reflect(direction, normal) : normalize(refracted);
}

// returns the sky seen along a camera-space direction, without the sun
static float3 sky_radiance(float3 direction, float3 up) {
    float height = dot(direction, up);
    if (height < 0.0) return mix(SKY_HORIZON, SKY_GROUND, smoothstep(0.0, 0.25, -height));
    return mix(SKY_HORIZON, SKY_ZENITH, smoothstep(0.0, 0.6, height));
}

// turns an object-space normal into camera space
static float3 normal_to_camera(constant trace_instance &instance, float3 normal) {
    return normalize(
        instance.normal_columns[0].xyz * normal.x
        + instance.normal_columns[1].xyz * normal.y
        + instance.normal_columns[2].xyz * normal.z
    );
}

// returns how much light from origin reaches the light along direction, with glass passing a tinted share
static float3 light_transmittance(float3 origin, float3 direction, float distance, instance_acceleration_structure scene, constant trace_instance *instances) {
    intersector<triangle_data, instancing> shadow;
    shadow.assume_geometry_type(geometry_type::triangle);
    shadow.force_opacity(forced_opacity::opaque);
    float3 transmittance = float3(1.0);
    ray r(origin, direction, RAY_OFFSET, distance);
    for (int i = 0; i < MAX_SHADOW_CROSSINGS; i++) {
        auto hit = shadow.intersect(r, scene);
        if (hit.type == intersection_type::none) return transmittance;
        constant trace_instance &instance = instances[hit.instance_id];
        if (instance.material != MATERIAL_GLASS) return float3(0.0);
        // light only enters a glass model through its tint, so each surface crossed keeps the tinted share
        transmittance *= sqrt(instance.albedo.rgb) * (1.0 - PLASTIC_REFLECTANCE);
        r.min_distance = hit.distance + RAY_OFFSET;
    }
    return float3(0.0);
}

// returns the light carried back along one camera ray through a jittered point of the pixel
static float3 trace_path(float2 ndc, constant trace_frame &frame, constant trace_instance *instances, instance_acceleration_structure scene, thread uint &seed, thread primary_surface &surface) {
    float3 origin = float3(0.0);
    float3 direction = normalize(float3(ndc * frame.pixel_to_camera, 1.0));
    float3 up = frame.up_camera.xyz;
    float3 light = frame.light_camera.xyz;
    float cos_light = frame.light_camera.w;
    float sun_radiance = SUN_IRRADIANCE / (2.0 * PI_F * (1.0 - cos_light));
    float cos_caustic_sun = cos(CAUSTIC_SUN_HALF_ANGLE);
    float caustic_sun_radiance = SUN_IRRADIANCE / (2.0 * PI_F * (1.0 - cos_caustic_sun));

    intersector<triangle_data, instancing> closest;
    closest.assume_geometry_type(geometry_type::triangle);
    closest.force_opacity(forced_opacity::opaque);

    float3 radiance = float3(0.0);
    float3 throughput = float3(1.0);
    // diffuse hits sample the sun directly through any glass, so after one only a mirror bounce may find it again
    bool sun_visible = true;
    bool after_diffuse = false;
    // a floor seen far off fades into the horizon, so its edge never shows
    float floor_fade = 0.0;
    float3 horizon = float3(0.0);

    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        auto hit = closest.intersect(ray(origin, direction, bounce == 0 ? 0.0 : RAY_OFFSET, FAR_DISTANCE), scene);
        if (hit.type == intersection_type::none) {
            if (bounce == 0 && frame.backdrop.w > 0.0) return frame.backdrop.rgb;
            radiance += throughput * sky_radiance(direction, up);
            float cos_to_sun = dot(direction, normalize(light - origin));
            if (sun_visible && !after_diffuse && cos_to_sun >= cos_light) radiance += throughput * sun_radiance;
            if (sun_visible && after_diffuse && cos_to_sun >= cos_caustic_sun) radiance += throughput * caustic_sun_radiance;
            break;
        }

        constant trace_instance &instance = instances[hit.instance_id];
        const device packed_float3 *normals = instance.normals + hit.primitive_id * NORMALS_PER_TRIANGLE;
        float2 weights = hit.triangle_barycentric_coord;
        float3 face = normal_to_camera(instance, float3(normals[0]));
        float3 smooth = normal_to_camera(instance,
            float3(normals[1]) * (1.0 - weights.x - weights.y) + float3(normals[2]) * weights.x + float3(normals[3]) * weights.y);
        float3 position = origin + direction * hit.distance;
        // the true face decides which side the ray is on, so a smoothed normal cannot let light leak through
        bool entering = dot(direction, face) < 0.0;
        float3 outside = entering ? face : -face;
        float3 facing = entering ? smooth : -smooth;
        // near a silhouette the smoothed normal can tilt away from the ray, so the true face takes over there
        if (dot(facing, -direction) <= 0.0) facing = outside;
        float3 albedo = instance.albedo.rgb;

        if (instance.material == MATERIAL_FLOOR && instance.grid.w > 0.0) {
            float3 object_position = float3(
                dot(instance.camera_to_object_rows[0], float4(position, 1.0)),
                dot(instance.camera_to_object_rows[1], float4(position, 1.0)),
                dot(instance.camera_to_object_rows[2], float4(position, 1.0))
            );
            float2 cell = fract(object_position.xz / instance.grid.w + 0.5) - 0.5;
            if (any(abs(cell) < GRID_HALF_WIDTH)) albedo = instance.grid.rgb;
        }

        if (bounce == 0 && instance.fade.y > 0.0) {
            floor_fade = smoothstep(instance.fade.x, instance.fade.y, hit.distance);
            horizon = frame.backdrop.w > 0.0 ? frame.backdrop.rgb : sky_radiance(direction, up);
            // past the fade the pixel is all horizon, so the path stops there and the denoiser sees sky
            if (floor_fade >= 1.0) return horizon;
        }

        if (bounce == 0) {
            surface.hit = true;
            surface.position = position;
            surface.normal = facing;
            surface.instance = hit.instance_id;
            surface.diffuse = albedo;
            surface.specular = float3(PLASTIC_REFLECTANCE);
            surface.roughness = 1.0;
            if (instance.material == MATERIAL_PLASTIC) surface.roughness = PLASTIC_ROUGHNESS;
            if (instance.material == MATERIAL_METAL || instance.material == MATERIAL_GLASS) {
                surface.diffuse = float3(0.0);
                surface.specular = instance.material == MATERIAL_METAL ? albedo : float3(1.0);
                surface.roughness = instance.material == MATERIAL_METAL ? METAL_ROUGHNESS : 0.0;
            }
        }

        if (instance.material == MATERIAL_GLASS) {
            float eta = entering ? 1.0 / GLASS_INDEX : GLASS_INDEX;
            bool reflected;
            float3 next = glass_scatter(direction, facing, eta, seed, reflected);
            // a smoothed normal can send the ray to the wrong side of the true face, so that bounce uses the true face instead of ending dark
            if ((dot(next, outside) > 0.0) != reflected) next = glass_scatter(direction, outside, eta, seed, reflected);
            direction = next;
            if (!reflected && entering) throughput *= albedo;
            // a path still bouncing through glass at the last bounce would end black, so it takes the sky along its way out instead
            if (bounce == MAX_BOUNCES - 1) radiance += throughput * sky_radiance(direction, up);
            origin = position;
            continue;
        }

        if (instance.material == MATERIAL_METAL) {
            direction = normalize(reflect(direction, facing) + sample_ball(seed) * METAL_ROUGHNESS);
            if (dot(direction, outside) <= 0.0) break;
            throughput *= albedo;
            origin = position;
            sun_visible = true;
            continue;
        }

        if (instance.material == MATERIAL_PLASTIC) {
            float reflectance = fresnel_schlick(max(0.0, dot(-direction, facing)), PLASTIC_REFLECTANCE);
            if (random_unit(seed) < reflectance) {
                direction = normalize(reflect(direction, facing) + sample_ball(seed) * PLASTIC_ROUGHNESS);
                if (dot(direction, outside) <= 0.0) break;
                origin = position;
                sun_visible = true;
                continue;
            }
        }

        // diffuse: sample the sun directly, then bounce in a cosine-weighted direction
        float3 to_light = normalize(light - position);
        float3 sun_direction = sample_cone(to_light, cos_light, seed);
        float cos_sun = dot(sun_direction, facing);
        if (cos_sun > 0.0 && dot(sun_direction, outside) > 0.0) {
            float3 visible = light_transmittance(position, sun_direction, length(light - position), scene, instances);
            radiance += throughput * albedo * visible * (SUN_IRRADIANCE * cos_sun / PI_F);
        }
        throughput *= albedo;
        direction = sample_cosine(facing, seed);
        if (dot(direction, outside) <= 0.0) break;
        origin = position;
        sun_visible = false;
        after_diffuse = true;

        if (bounce >= ROULETTE_FROM_BOUNCE) {
            float survival = max(MIN_SURVIVAL, min(1.0, max(throughput.r, max(throughput.g, throughput.b))));
            if (random_unit(seed) >= survival) break;
            throughput /= survival;
        }
    }

    // rare paths that find the sun through glass are clamped, so one sample cannot leave a bright speck
    return mix(min(radiance, float3(frame.sample_clamp)), horizon, floor_fade);
}

// adds the frame's samples for one pixel to its running sum
kernel void trace_kernel(
    uint2 pixel [[thread_position_in_grid]],
    constant trace_frame &frame [[buffer(0)]],
    constant trace_instance *instances [[buffer(1)]],
    instance_acceleration_structure scene [[buffer(2)]],
    texture2d<float, access::read_write> sum [[texture(0)]]
) {
    if (pixel.x >= frame.size.x || pixel.y >= frame.size.y) return;

    float4 total = frame.sample_index == 0 ? float4(0.0) : sum.read(pixel);
    uint pixel_seed = hash_pcg(pixel.x + frame.size.x * pixel.y);
    primary_surface surface = {};
    for (uint i = 0; i < frame.sample_count; i++) {
        uint seed = pixel_seed ^ hash_pcg(frame.sample_index + i);
        // the jitter spreads samples over the pixel, which smooths edges as they add up
        float2 ndc = float2(
            (float(pixel.x) + random_unit(seed)) / float(frame.size.x) * 2.0 - 1.0,
            1.0 - (float(pixel.y) + random_unit(seed)) / float(frame.size.y) * 2.0
        );
        total += float4(trace_path(ndc, frame, instances, scene, seed, surface), 1.0);
    }
    sum.write(total, pixel);
}

// returns where a camera-space point lands on the frame, in pixels from the top left
static float2 camera_to_pixel(float3 position, constant trace_frame &frame) {
    float2 ndc = position.xy / (position.z * frame.pixel_to_camera);
    return float2(ndc.x + 1.0, 1.0 - ndc.y) * 0.5 * float2(frame.size);
}

// traces one moving frame for the denoiser: every sample shares the frame's jitter, and the first hit fills the guide textures
kernel void trace_denoise_kernel(
    uint2 pixel [[thread_position_in_grid]],
    constant trace_frame &frame [[buffer(0)]],
    constant trace_instance *instances [[buffer(1)]],
    instance_acceleration_structure scene [[buffer(2)]],
    constant float4 *motion_rows [[buffer(3)]],
    texture2d<float, access::write> colour [[texture(0)]],
    texture2d<float, access::write> depth [[texture(1)]],
    texture2d<float, access::write> motion [[texture(2)]],
    texture2d<float, access::write> normal [[texture(3)]],
    texture2d<float, access::write> diffuse [[texture(4)]],
    texture2d<float, access::write> specular [[texture(5)]],
    texture2d<float, access::write> roughness [[texture(6)]]
) {
    if (pixel.x >= frame.size.x || pixel.y >= frame.size.y) return;

    float2 ndc = float2(
        (float(pixel.x) + 0.5 + frame.jitter.x) / float(frame.size.x) * 2.0 - 1.0,
        1.0 - (float(pixel.y) + 0.5 + frame.jitter.y) / float(frame.size.y) * 2.0
    );
    uint pixel_seed = hash_pcg(pixel.x + frame.size.x * pixel.y);
    float3 total = float3(0.0);
    primary_surface surface = {};
    for (uint i = 0; i < frame.sample_count; i++) {
        uint seed = pixel_seed ^ hash_pcg(frame.sample_index + i);
        total += trace_path(ndc, frame, instances, scene, seed, surface);
    }
    colour.write(float4(total / float(frame.sample_count), 1.0), pixel);

    // the sky has no surface: far depth, no motion, and a white diffuse albedo so its colour passes through
    float far_depth = 1.0;
    float2 moved = float2(0.0);
    float3 facing = float3(0.0, 0.0, -1.0);
    float3 diffuse_albedo = float3(1.0);
    float3 specular_albedo = float3(0.0);
    float surface_roughness = 1.0;
    if (surface.hit) {
        float near = frame.depth_range.x;
        float far = frame.depth_range.y;
        far_depth = saturate(far / (far - near) * (1.0 - near / surface.position.z));
        float4 point = float4(surface.position, 1.0);
        uint rows = surface.instance * 3;
        float3 previous = float3(dot(motion_rows[rows], point), dot(motion_rows[rows + 1], point), dot(motion_rows[rows + 2], point));
        if (previous.z > near) moved = camera_to_pixel(previous, frame) - camera_to_pixel(surface.position, frame);
        facing = surface.normal;
        diffuse_albedo = surface.diffuse;
        specular_albedo = surface.specular;
        surface_roughness = surface.roughness;
    }
    depth.write(float4(far_depth), pixel);
    motion.write(float4(moved, 0.0, 0.0), pixel);
    normal.write(float4(facing, 0.0), pixel);
    diffuse.write(float4(diffuse_albedo, 1.0), pixel);
    specular.write(float4(specular_albedo, 1.0), pixel);
    roughness.write(float4(surface_roughness), pixel);
}

// maps a sum of linear radiance, divided by its weight, to the display
kernel void tone_map_kernel(
    uint2 pixel [[thread_position_in_grid]],
    constant float &weight [[buffer(0)]],
    texture2d<float, access::read> radiance [[texture(0)]],
    texture2d<float, access::write> output [[texture(1)]]
) {
    if (pixel.x >= output.get_width() || pixel.y >= output.get_height()) return;

    // filmic curve after narkowicz 2015, then the srgb transfer the unorm drawable expects
    float3 x = radiance.read(pixel).rgb / weight;
    float3 mapped = saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
    float3 encoded = select(1.055 * pow(mapped, 1.0 / 2.4) - 0.055, mapped * 12.92, mapped <= 0.0031308);
    output.write(float4(encoded, 1.0), pixel);
}
