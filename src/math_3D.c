#include "math_3D.h"
#include <math.h>

#define MAT4_DIMENSION 4
#define VECTOR_NORMALISE_EPSILON 0.000001f
#define MIDPOINT_SCALE 0.5f
#define HALF_ANGLE 0.5f

static const point WORLD_UP_VECTOR = {0.0f, 1.0f, 0.0f, 0.0f};
static const point FORWARD_FALLBACK_VECTOR = {0.0f, 0.0f, 1.0f, 0.0f};
static const point RIGHT_FALLBACK_VECTOR = {1.0f, 0.0f, 0.0f, 0.0f};

// returns a 4x4 identity matrix
mat4 mat4_identity(void) {
    mat4 out = {{{0}}};
    out.m[0][0] = 1.0f;
    out.m[1][1] = 1.0f;
    out.m[2][2] = 1.0f;
    out.m[3][3] = 1.0f;
    return out;
}

// builds a single model-to-camera transform from euler rotation and translation
mat4 build_transform_matrix(float pitch, float yaw, float roll, point translation) {
    // combined rotation (rz * ry * rx) plus translation in one matrix
    float sx = sinf(pitch), cx = cosf(pitch);
    float sy = sinf(yaw), cy = cosf(yaw);
    float sz = sinf(roll), cz = cosf(roll);

    mat4 out = mat4_identity();

    out.m[0][0] = cz * cy;
    out.m[0][1] = cz * sy * sx - sz * cx;
    out.m[0][2] = cz * sy * cx + sz * sx;

    out.m[1][0] = sz * cy;
    out.m[1][1] = sz * sy * sx + cz * cx;
    out.m[1][2] = sz * sy * cx - cz * sx;

    out.m[2][0] = -sy;
    out.m[2][1] = cy * sx;
    out.m[2][2] = cy * cx;

    out.m[0][3] = translation.x;
    out.m[1][3] = translation.y;
    out.m[2][3] = translation.z;
    return out;
}

// flattens a mat4 into a contiguous float array for uniform upload
void mat4_to_array(const mat4 *m, float out[16]) {
    for (int row = 0; row < MAT4_DIMENSION; row++) {
        for (int col = 0; col < MAT4_DIMENSION; col++) {
            out[row * MAT4_DIMENSION + col] = m->m[row][col];
        }
    }
}

// returns the euclidean length of a 3d vector
float vector_length(point v) {
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

// normalises a vector and falls back if length is near zero
point normalise_vector(point v, point fallback) {
    float length = vector_length(v);
    if (length <= VECTOR_NORMALISE_EPSILON) {
        return fallback;
    }

    return (point){
        v.x / length,
        v.y / length,
        v.z / length,
        0.0f
    };
}

// multiplies two 4x4 matrices (a * b)
mat4 mat4_multiply(const mat4 *a, const mat4 *b) {
    mat4 out = {{{0}}};
    for (int row = 0; row < MAT4_DIMENSION; row++) {
        for (int col = 0; col < MAT4_DIMENSION; col++) {
            float sum = 0.0f;
            for (int i = 0; i < MAT4_DIMENSION; i++) {
                sum += a->m[row][i] * b->m[i][col];
            }
            out.m[row][col] = sum;
        }
    }
    return out;
}

// builds a camera matrix that always looks at the target point
mat4 build_look_at_matrix(point camera_position, point target) {
    point forward = normalise_vector(
        subtract(target, camera_position),
        FORWARD_FALLBACK_VECTOR
    );

    point right = cross(WORLD_UP_VECTOR, forward);
    right = normalise_vector(right, RIGHT_FALLBACK_VECTOR);

    point up = cross(forward, right);
    up = normalise_vector(up, WORLD_UP_VECTOR);

    mat4 out = mat4_identity();

    out.m[0][0] = right.x;
    out.m[0][1] = right.y;
    out.m[0][2] = right.z;
    out.m[0][3] = -dot(right, camera_position);

    out.m[1][0] = up.x;
    out.m[1][1] = up.y;
    out.m[1][2] = up.z;
    out.m[1][3] = -dot(up, camera_position);

    out.m[2][0] = forward.x;
    out.m[2][1] = forward.y;
    out.m[2][2] = forward.z;
    out.m[2][3] = -dot(forward, camera_position);

    return out;
}

// subtracts one point/vector from another
point subtract(point a, point b) {
    return (point){a.x - b.x, a.y - b.y, a.z - b.z, 0.0f};
}

// returns the 3d cross product of two vectors
point cross(point a, point b) {
    return (point){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
        0.0f
    };
}

// returns the 3d dot product of two vectors
float dot(point a, point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// returns the midpoint between two positions
point midpoint(point a, point b) {
    return (point){
        (a.x + b.x) * MIDPOINT_SCALE,
        (a.y + b.y) * MIDPOINT_SCALE,
        (a.z + b.z) * MIDPOINT_SCALE,
        1.0f
    };
}

// returns the orientation of build_transform_matrix for the same angles, rz * ry * rx
quaternion quaternion_from_euler(float pitch, float yaw, float roll) {
    quaternion qx = {cosf(pitch * HALF_ANGLE), sinf(pitch * HALF_ANGLE), 0.0f, 0.0f};
    quaternion qy = {cosf(yaw * HALF_ANGLE), 0.0f, sinf(yaw * HALF_ANGLE), 0.0f};
    quaternion qz = {cosf(roll * HALF_ANGLE), 0.0f, 0.0f, sinf(roll * HALF_ANGLE)};
    return quaternion_multiply(qz, quaternion_multiply(qy, qx));
}

// returns the hamilton product a * b, which rotates by b then by a
quaternion quaternion_multiply(quaternion a, quaternion b) {
    return (quaternion){
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

// returns the inverse rotation of a unit quaternion
quaternion quaternion_conjugate(quaternion q) {
    return (quaternion){q.w, -q.x, -q.y, -q.z};
}

// scales a quaternion to unit length, or returns the identity if it is near zero
quaternion quaternion_normalise(quaternion q) {
    float length = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (length <= VECTOR_NORMALISE_EPSILON) return (quaternion){1.0f, 0.0f, 0.0f, 0.0f};
    return (quaternion){q.w / length, q.x / length, q.y / length, q.z / length};
}

// rotates a direction by a unit quaternion
point quaternion_rotate(quaternion q, point v) {
    quaternion turned = quaternion_multiply(
        quaternion_multiply(q, (quaternion){0.0f, v.x, v.y, v.z}),
        quaternion_conjugate(q)
    );
    return (point){turned.x, turned.y, turned.z, 0.0f};
}

// advances an orientation by a world-space angular velocity in rad/s over the given seconds
quaternion quaternion_integrate(quaternion q, point angular_velocity, float seconds) {
    // dq/dt = 0.5 * (0, w) * q, then renormalise to stop drift off the unit sphere
    quaternion spin = quaternion_multiply(
        (quaternion){0.0f, angular_velocity.x, angular_velocity.y, angular_velocity.z},
        q
    );
    float scale = HALF_ANGLE * seconds;
    return quaternion_normalise((quaternion){
        q.w + spin.w * scale,
        q.x + spin.x * scale,
        q.y + spin.y * scale,
        q.z + spin.z * scale
    });
}

// builds a transform that rotates points about the pivot, then moves the pivot to the position
mat4 build_rigid_transform_matrix(quaternion orientation, point position, point pivot) {
    float w = orientation.w, x = orientation.x, y = orientation.y, z = orientation.z;
    mat4 out = mat4_identity();

    out.m[0][0] = 1.0f - 2.0f * (y * y + z * z);
    out.m[0][1] = 2.0f * (x * y - w * z);
    out.m[0][2] = 2.0f * (x * z + w * y);

    out.m[1][0] = 2.0f * (x * y + w * z);
    out.m[1][1] = 1.0f - 2.0f * (x * x + z * z);
    out.m[1][2] = 2.0f * (y * z - w * x);

    out.m[2][0] = 2.0f * (x * z - w * y);
    out.m[2][1] = 2.0f * (y * z + w * x);
    out.m[2][2] = 1.0f - 2.0f * (x * x + y * y);

    out.m[0][3] = position.x - (out.m[0][0] * pivot.x + out.m[0][1] * pivot.y + out.m[0][2] * pivot.z);
    out.m[1][3] = position.y - (out.m[1][0] * pivot.x + out.m[1][1] * pivot.y + out.m[1][2] * pivot.z);
    out.m[2][3] = position.z - (out.m[2][0] * pivot.x + out.m[2][1] * pivot.y + out.m[2][2] * pivot.z);
    return out;
}

// builds a matrix that flattens points onto the plane y = plane_height along a directional light
mat4 build_planar_shadow_matrix(point towards_light, float plane_height) {
    // each point slides along the light direction until it meets the plane, so x and z shift by height over slope
    float slope_x = towards_light.x / towards_light.y;
    float slope_z = towards_light.z / towards_light.y;
    mat4 out = mat4_identity();

    out.m[0][1] = -slope_x;
    out.m[0][3] = slope_x * plane_height;

    out.m[1][1] = 0.0f;
    out.m[1][3] = plane_height;

    out.m[2][1] = -slope_z;
    out.m[2][3] = slope_z * plane_height;
    return out;
}

// returns the maximum distance from origin to any mesh point
float compute_mesh_radius(const mesh *m) {
    if (!m || !m->points || m->point_count <= 0) return 0.0f;

    float max_radius_squared = 0.0f;
    for (int i = 0; i < m->point_count; i++) {
        point p = m->points[i];
        float radius_squared = p.x * p.x + p.y * p.y + p.z * p.z;
        if (radius_squared > max_radius_squared) {
            max_radius_squared = radius_squared;
        }
    }

    return sqrtf(max_radius_squared);
}
