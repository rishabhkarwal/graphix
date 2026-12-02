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
    return float4(u.base_colour.rgb * intensity, 1.0);
}

// returns one flat colour, for lines and the planar shadow
fragment float4 fragment_flat(
    raster_vertex in [[stage_in]],
    constant draw_uniforms &u [[buffer(1)]]
) {
    return u.flat_colour;
}
