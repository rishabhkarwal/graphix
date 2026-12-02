#ifndef MATH_3D_H
#define MATH_3D_H

#include "types.h"

typedef struct {
    float m[4][4];
} mat4;

// unit quaternion for orientation, w being the scalar part
typedef struct {
    float w, x, y, z;
} quaternion;

point subtract(point a, point b);
point cross(point a, point b);
float dot(point a, point b);
point midpoint(point a, point b);

mat4 mat4_identity(void);
mat4 build_transform_matrix(float pitch, float yaw, float roll, point translation);
void mat4_to_array(const mat4 *m, float out[16]);

float vector_length(point v);
point normalise_vector(point v, point fallback);
mat4 mat4_multiply(const mat4 *a, const mat4 *b);
mat4 build_look_at_matrix(point camera_position, point target);

quaternion quaternion_from_euler(float pitch, float yaw, float roll);
quaternion quaternion_multiply(quaternion a, quaternion b);
quaternion quaternion_conjugate(quaternion q);
quaternion quaternion_normalise(quaternion q);
point quaternion_rotate(quaternion q, point v);
quaternion quaternion_integrate(quaternion q, point angular_velocity, float seconds);
mat4 build_rigid_transform_matrix(quaternion orientation, point position, point pivot);
mat4 build_planar_shadow_matrix(point towards_light, float plane_height);

float compute_mesh_radius(const mesh *m);

#endif
