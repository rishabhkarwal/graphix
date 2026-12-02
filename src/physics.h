#ifndef PHYSICS_H
#define PHYSICS_H

#include "types.h"
#include "math_3D.h"

#define PHYSICS_STEPS_PER_SECOND 240
#define MAX_CONTACTS 4

// one vertex touching the floor, with the impulses the solver has gathered for it this step
typedef struct {
    point offset;
    float depth;
    float normal_mass;
    float tangent_mass[2];
    float bias;
    float normal_impulse;
    float tangent_impulse[2];
} contact;

// a rigid body dropped onto the horizontal floor y = floor_height
typedef struct {
    float inverse_mass;
    float inverse_inertia_body[3][3];
    point centre_of_mass;
    point *body_points;
    int body_point_count;
    float bounding_radius;

    float floor_height;
    float units_per_metre;

    point position;
    quaternion orientation;
    point velocity;
    point angular_velocity;

    double unstepped_seconds;
    float still_seconds;
    int sleeping;

    // a held point, as an offset from the centre of mass in the body frame, pulled towards a world target by a soft spring
    int grabbed;
    point grab_offset;
    point grab_target;

    contact contacts[MAX_CONTACTS];
    int contact_count;
    float *candidate_depths;
    point *candidate_offsets;
} rigid_body;

int init_rigid_body(rigid_body *body, const mesh *source, float floor_height, float units_per_metre);
void drop_rigid_body(rigid_body *body, quaternion orientation, point angular_velocity);
float pick_rigid_body(const rigid_body *body, const triangle *triangles, int triangle_count, point origin, point direction, point *out_grab_offset);
void grab_rigid_body(rigid_body *body, point grab_offset, point target);
void release_rigid_body(rigid_body *body);
void step_rigid_body(rigid_body *body);
void advance_rigid_body(rigid_body *body, double seconds);
mat4 rigid_body_model_matrix(const rigid_body *body);
void free_rigid_body(rigid_body *body);

#endif
