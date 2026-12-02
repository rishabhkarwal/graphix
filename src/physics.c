#include "physics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define STEP_SECONDS (1.0f / PHYSICS_STEPS_PER_SECOND)
#define MAX_STEPS_PER_ADVANCE 16
#define SOLVER_ITERATIONS 10
#define GRAVITY_METRES_PER_SECOND_SQUARED 9.81f
#define RESTITUTION 0.45f
#define RESTITUTION_THRESHOLD_METRES_PER_SECOND 0.5f
#define FRICTION 0.6f
#define BAUMGARTE_FACTOR 0.2f
#define PENETRATION_SLOP_METRES 0.002f
#define LINEAR_DAMPING_PER_SECOND 0.05f
#define ANGULAR_DAMPING_PER_SECOND 0.3f
#define SLEEP_LINEAR_METRES_PER_SECOND 0.02f
#define SLEEP_ANGULAR_RADIANS_PER_SECOND 0.1f
#define SLEEP_SECONDS 0.5f
#define MIN_VOLUME_BOX_FRACTION 0.01
#define MAX_VOLUME_BOX_FRACTION 1.001
#define BOX_INERTIA_DIVISOR 12.0
#define CONTACT_AREA_EPSILON 0.000001f
#define AXIS_COUNT 3
#define INTEGRAL_COUNT 10
#define TANGENT_COUNT 2
#define GRAB_FREQUENCY_HZ 4.0f
#define GRAB_DAMPING_RATIO 0.7f
#define GRAB_MAX_FORCE_GRAVITIES 30.0f
#define GRAB_ANGULAR_DAMPING_PER_SECOND 1.5f
#define MAX_RELEASE_METRES_PER_SECOND 12.0f
#define RAY_PARALLEL_EPSILON 1e-12f
#define TWO_PI 6.28318531f

static const point ORIGIN = {0.0f, 0.0f, 0.0f, 1.0f};
static const point ZERO_VECTOR = {0.0f, 0.0f, 0.0f, 0.0f};
static const point FLOOR_NORMAL = {0.0f, 1.0f, 0.0f, 0.0f};
static const point FLOOR_TANGENTS[TANGENT_COUNT] = {
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, 0.0f}
};

// a soft point-to-target spring for one step, solved alongside the contacts, after box2d's mouse joint
typedef struct {
    point offset;
    point bias;
    float inverse_k[AXIS_COUNT][AXIS_COUNT];
    float softness;
    float max_impulse;
    point impulse;
} grab_joint;

// mass, centre of mass and inertia about the centre of mass, at unit density
typedef struct {
    double mass;
    double centre[AXIS_COUNT];
    double inertia[AXIS_COUNT][AXIS_COUNT];
} mass_properties;

// computes the polynomial subexpressions of one coordinate over a triangle, as in eberly's pseudocode
static void subexpressions(
    double w0, double w1, double w2,
    double *f1, double *f2, double *f3,
    double *g0, double *g1, double *g2
) {
    double temp0 = w0 + w1;
    double temp1 = w0 * w0;
    double temp2 = temp1 + w1 * temp0;
    *f1 = temp0 + w2;
    *f2 = temp2 + w2 * *f1;
    *f3 = w0 * temp1 + w1 * temp2 + w2 * *f2;
    *g0 = *f2 + w0 * (*f1 + w0);
    *g1 = *f2 + w1 * (*f1 + w1);
    *g2 = *f2 + w2 * (*f1 + w2);
}

// integrates a closed triangle mesh by the divergence theorem, after eberly, polyhedral mass properties (revisited)
static mass_properties polyhedron_mass_properties(const point *points, const triangle *triangles, int triangle_count) {
    // order: 1, x, y, z, x^2, y^2, z^2, xy, yz, zx
    static const double multipliers[INTEGRAL_COUNT] = {
        1.0 / 6.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0,
        1.0 / 60.0, 1.0 / 60.0, 1.0 / 60.0,
        1.0 / 120.0, 1.0 / 120.0, 1.0 / 120.0
    };
    double integrals[INTEGRAL_COUNT] = {0.0};

    for (int t = 0; t < triangle_count; t++) {
        point p0 = points[triangles[t].a];
        point p1 = points[triangles[t].b];
        point p2 = points[triangles[t].c];
        double x0 = p0.x, y0 = p0.y, z0 = p0.z;
        double x1 = p1.x, y1 = p1.y, z1 = p1.z;
        double x2 = p2.x, y2 = p2.y, z2 = p2.z;

        double a1 = x1 - x0, b1 = y1 - y0, c1 = z1 - z0;
        double a2 = x2 - x0, b2 = y2 - y0, c2 = z2 - z0;
        double d0 = b1 * c2 - b2 * c1;
        double d1 = a2 * c1 - a1 * c2;
        double d2 = a1 * b2 - a2 * b1;

        double f1x, f2x, f3x, g0x, g1x, g2x;
        double f1y, f2y, f3y, g0y, g1y, g2y;
        double f1z, f2z, f3z, g0z, g1z, g2z;
        subexpressions(x0, x1, x2, &f1x, &f2x, &f3x, &g0x, &g1x, &g2x);
        subexpressions(y0, y1, y2, &f1y, &f2y, &f3y, &g0y, &g1y, &g2y);
        subexpressions(z0, z1, z2, &f1z, &f2z, &f3z, &g0z, &g1z, &g2z);

        integrals[0] += d0 * f1x;
        integrals[1] += d0 * f2x;
        integrals[2] += d1 * f2y;
        integrals[3] += d2 * f2z;
        integrals[4] += d0 * f3x;
        integrals[5] += d1 * f3y;
        integrals[6] += d2 * f3z;
        integrals[7] += d0 * (y0 * g0x + y1 * g1x + y2 * g2x);
        integrals[8] += d1 * (z0 * g0y + z1 * g1y + z2 * g2y);
        integrals[9] += d2 * (x0 * g0z + x1 * g1z + x2 * g2z);
    }

    // a mesh wound inward gives every integral with its sign flipped
    double sign = integrals[0] < 0.0 ? -1.0 : 1.0;
    for (int i = 0; i < INTEGRAL_COUNT; i++) {
        integrals[i] *= multipliers[i] * sign;
    }

    mass_properties out = {0};
    out.mass = integrals[0];
    if (out.mass <= 0.0) return out;

    double cx = integrals[1] / out.mass;
    double cy = integrals[2] / out.mass;
    double cz = integrals[3] / out.mass;
    out.centre[0] = cx;
    out.centre[1] = cy;
    out.centre[2] = cz;

    out.inertia[0][0] = integrals[5] + integrals[6] - out.mass * (cy * cy + cz * cz);
    out.inertia[1][1] = integrals[4] + integrals[6] - out.mass * (cz * cz + cx * cx);
    out.inertia[2][2] = integrals[4] + integrals[5] - out.mass * (cx * cx + cy * cy);
    out.inertia[0][1] = out.inertia[1][0] = -(integrals[7] - out.mass * cx * cy);
    out.inertia[1][2] = out.inertia[2][1] = -(integrals[8] - out.mass * cy * cz);
    out.inertia[0][2] = out.inertia[2][0] = -(integrals[9] - out.mass * cz * cx);
    return out;
}

// returns the mass properties of a solid box filling the bounds of the points
static mass_properties box_mass_properties(const point *points, int point_count) {
    double low[AXIS_COUNT] = {points[0].x, points[0].y, points[0].z};
    double high[AXIS_COUNT] = {points[0].x, points[0].y, points[0].z};
    for (int i = 1; i < point_count; i++) {
        double p[AXIS_COUNT] = {points[i].x, points[i].y, points[i].z};
        for (int axis = 0; axis < AXIS_COUNT; axis++) {
            if (p[axis] < low[axis]) low[axis] = p[axis];
            if (p[axis] > high[axis]) high[axis] = p[axis];
        }
    }

    double size[AXIS_COUNT];
    mass_properties out = {0};
    out.mass = 1.0;
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        size[axis] = high[axis] - low[axis];
        out.mass *= size[axis];
        out.centre[axis] = (low[axis] + high[axis]) / 2.0;
    }
    out.inertia[0][0] = out.mass * (size[1] * size[1] + size[2] * size[2]) / BOX_INERTIA_DIVISOR;
    out.inertia[1][1] = out.mass * (size[2] * size[2] + size[0] * size[0]) / BOX_INERTIA_DIVISOR;
    out.inertia[2][2] = out.mass * (size[0] * size[0] + size[1] * size[1]) / BOX_INERTIA_DIVISOR;
    return out;
}

// returns the determinant of a 3x3 matrix
static double determinant3(const double m[AXIS_COUNT][AXIS_COUNT]) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// reports whether the volume fits the bounding box and the inertia tensor is positive definite
static int mass_properties_plausible(const mass_properties *properties, double box_volume) {
    if (properties->mass < box_volume * MIN_VOLUME_BOX_FRACTION) return 0;
    if (properties->mass > box_volume * MAX_VOLUME_BOX_FRACTION) return 0;

    const double (*m)[AXIS_COUNT] = properties->inertia;
    double minor2 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    return m[0][0] > 0.0 && minor2 > 0.0 && determinant3(m) > 0.0;
}

// writes the inverse of a positive definite 3x3 matrix through its adjugate
static void invert3(const double m[AXIS_COUNT][AXIS_COUNT], float out[AXIS_COUNT][AXIS_COUNT]) {
    double inverse_determinant = 1.0 / determinant3(m);
    out[0][0] = (float)((m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inverse_determinant);
    out[0][1] = (float)((m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inverse_determinant);
    out[0][2] = (float)((m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inverse_determinant);
    out[1][0] = (float)((m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inverse_determinant);
    out[1][1] = (float)((m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inverse_determinant);
    out[1][2] = (float)((m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inverse_determinant);
    out[2][0] = (float)((m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inverse_determinant);
    out[2][1] = (float)((m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inverse_determinant);
    out[2][2] = (float)((m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inverse_determinant);
}

// returns a + b * scale as a direction
static point add_scaled(point a, point b, float scale) {
    return (point){a.x + b.x * scale, a.y + b.y * scale, a.z + b.z * scale, 0.0f};
}

// applies the rotation part of a transform to a direction
static point rotate_vector(const mat4 *rotation, point v) {
    return (point){
        rotation->m[0][0] * v.x + rotation->m[0][1] * v.y + rotation->m[0][2] * v.z,
        rotation->m[1][0] * v.x + rotation->m[1][1] * v.y + rotation->m[1][2] * v.z,
        rotation->m[2][0] * v.x + rotation->m[2][1] * v.y + rotation->m[2][2] * v.z,
        0.0f
    };
}

// multiplies a 3x3 matrix by a direction
static point multiply3(const float m[AXIS_COUNT][AXIS_COUNT], point v) {
    return (point){
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        0.0f
    };
}

// writes the world inverse inertia r * i^-1 * r^t for the current orientation
static void world_inverse_inertia(const rigid_body *body, const mat4 *rotation, float out[AXIS_COUNT][AXIS_COUNT]) {
    float body_then_back[AXIS_COUNT][AXIS_COUNT];
    for (int i = 0; i < AXIS_COUNT; i++) {
        for (int j = 0; j < AXIS_COUNT; j++) {
            float sum = 0.0f;
            for (int k = 0; k < AXIS_COUNT; k++) sum += body->inverse_inertia_body[i][k] * rotation->m[j][k];
            body_then_back[i][j] = sum;
        }
    }
    for (int i = 0; i < AXIS_COUNT; i++) {
        for (int j = 0; j < AXIS_COUNT; j++) {
            float sum = 0.0f;
            for (int k = 0; k < AXIS_COUNT; k++) sum += rotation->m[i][k] * body_then_back[k][j];
            out[i][j] = sum;
        }
    }
}

// returns the world velocity of the body point at the given offset from its centre of mass
static point contact_velocity(const rigid_body *body, point offset) {
    return add_scaled(body->velocity, cross(body->angular_velocity, offset), 1.0f);
}

// returns the mass an impulse along the direction sees at the given offset
static float effective_mass(const rigid_body *body, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT], point offset, point direction) {
    point arm = cross(offset, direction);
    return 1.0f / (body->inverse_mass + dot(arm, multiply3(inverse_inertia, arm)));
}

// changes linear and angular velocity by an impulse applied at the given offset
static void apply_impulse(rigid_body *body, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT], point offset, point impulse) {
    body->velocity = add_scaled(body->velocity, impulse, body->inverse_mass);
    body->angular_velocity = add_scaled(body->angular_velocity, multiply3(inverse_inertia, cross(offset, impulse)), 1.0f);
}

// picks up to four candidates spanning the patch: the deepest, the farthest from it, and the widest on each side of that line
static int reduce_contacts(const rigid_body *body, int candidate_count, int chosen[MAX_CONTACTS]) {
    if (candidate_count <= MAX_CONTACTS) {
        for (int i = 0; i < candidate_count; i++) chosen[i] = i;
        return candidate_count;
    }

    const point *offsets = body->candidate_offsets;
    int deepest = 0;
    for (int i = 1; i < candidate_count; i++) {
        if (body->candidate_depths[i] > body->candidate_depths[deepest]) deepest = i;
    }

    int farthest = deepest;
    float farthest_squared = 0.0f;
    for (int i = 0; i < candidate_count; i++) {
        float dx = offsets[i].x - offsets[deepest].x;
        float dz = offsets[i].z - offsets[deepest].z;
        if (dx * dx + dz * dz > farthest_squared) {
            farthest_squared = dx * dx + dz * dz;
            farthest = i;
        }
    }
    chosen[0] = deepest;
    if (farthest == deepest) return 1;
    chosen[1] = farthest;

    // twice the signed triangle area in the floor plane separates the two sides of the first edge
    float edge_x = offsets[farthest].x - offsets[deepest].x;
    float edge_z = offsets[farthest].z - offsets[deepest].z;
    float area_epsilon = CONTACT_AREA_EPSILON * body->bounding_radius * body->bounding_radius;
    float most = area_epsilon;
    float least = -area_epsilon;
    int left = -1;
    int right = -1;
    for (int i = 0; i < candidate_count; i++) {
        float area = edge_x * (offsets[i].z - offsets[deepest].z) - edge_z * (offsets[i].x - offsets[deepest].x);
        if (area > most) {
            most = area;
            left = i;
        }
        if (area < least) {
            least = area;
            right = i;
        }
    }

    int count = 2;
    if (left >= 0) chosen[count++] = left;
    if (right >= 0) chosen[count++] = right;
    return count;
}

// collects floor contacts at the current pose, reduces them and sets their targets
static void find_contacts(rigid_body *body, const mat4 *rotation, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT]) {
    body->contact_count = 0;

    int candidate_count = 0;
    for (int i = 0; i < body->body_point_count; i++) {
        point offset = rotate_vector(rotation, body->body_points[i]);
        float depth = body->floor_height - (body->position.y + offset.y);
        if (depth <= 0.0f) continue;
        body->candidate_depths[candidate_count] = depth;
        body->candidate_offsets[candidate_count] = offset;
        candidate_count++;
    }
    if (candidate_count == 0) return;

    int chosen[MAX_CONTACTS];
    int chosen_count = reduce_contacts(body, candidate_count, chosen);
    float restitution_threshold = RESTITUTION_THRESHOLD_METRES_PER_SECOND * body->units_per_metre;
    float slop = PENETRATION_SLOP_METRES * body->units_per_metre;

    for (int i = 0; i < chosen_count; i++) {
        int candidate = chosen[i];
        contact *c = &body->contacts[i];
        *c = (contact){0};
        c->offset = body->candidate_offsets[candidate];
        c->depth = body->candidate_depths[candidate];
        c->normal_mass = effective_mass(body, inverse_inertia, c->offset, FLOOR_NORMAL);
        for (int t = 0; t < TANGENT_COUNT; t++) {
            c->tangent_mass[t] = effective_mass(body, inverse_inertia, c->offset, FLOOR_TANGENTS[t]);
        }

        float normal_speed = dot(contact_velocity(body, c->offset), FLOOR_NORMAL);
        float bounce = normal_speed < -restitution_threshold ? -RESTITUTION * normal_speed : 0.0f;
        float push_out = BAUMGARTE_FACTOR / STEP_SECONDS * fmaxf(c->depth - slop, 0.0f);
        c->bias = fmaxf(bounce, push_out);
    }
    body->contact_count = chosen_count;
}

// sets up the grab spring for this step; the softness turns the stiff constraint into a damped spring of the chosen frequency
static void prepare_grab(const rigid_body *body, const mat4 *rotation, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT], grab_joint *joint) {
    float mass = 1.0f / body->inverse_mass;
    float omega = TWO_PI * GRAB_FREQUENCY_HZ;
    float damping = 2.0f * mass * GRAB_DAMPING_RATIO * omega;
    float stiffness = mass * omega * omega;
    joint->softness = 1.0f / (STEP_SECONDS * (damping + STEP_SECONDS * stiffness));
    float error_scale = STEP_SECONDS * stiffness * joint->softness;

    joint->offset = rotate_vector(rotation, body->grab_offset);
    point error = subtract(add_scaled(body->position, joint->offset, 1.0f), body->grab_target);
    joint->bias = add_scaled(ZERO_VECTOR, error, error_scale);
    joint->bias.w = 0.0f;

    // column j is the velocity change at the point from a unit impulse along axis j
    double k[AXIS_COUNT][AXIS_COUNT];
    for (int j = 0; j < AXIS_COUNT; j++) {
        point axis = ZERO_VECTOR;
        if (j == 0) axis.x = 1.0f;
        if (j == 1) axis.y = 1.0f;
        if (j == 2) axis.z = 1.0f;
        point turn = multiply3(inverse_inertia, cross(joint->offset, axis));
        point change = add_scaled(add_scaled(ZERO_VECTOR, axis, body->inverse_mass + joint->softness), cross(turn, joint->offset), 1.0f);
        k[0][j] = change.x;
        k[1][j] = change.y;
        k[2][j] = change.z;
    }
    invert3(k, joint->inverse_k);
    joint->max_impulse = GRAB_MAX_FORCE_GRAVITIES * mass * GRAVITY_METRES_PER_SECOND_SQUARED * body->units_per_metre * STEP_SECONDS;
    joint->impulse = ZERO_VECTOR;
}

// pulls the grabbed point towards its target, capping the step's total impulse so a far target cannot fling the body
static void solve_grab(rigid_body *body, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT], grab_joint *joint) {
    point speed = contact_velocity(body, joint->offset);
    point wanted = add_scaled(add_scaled(speed, joint->bias, 1.0f), joint->impulse, joint->softness);
    point change = multiply3(joint->inverse_k, wanted);
    point old_impulse = joint->impulse;
    joint->impulse = add_scaled(joint->impulse, change, -1.0f);
    float length = vector_length(joint->impulse);
    if (length > joint->max_impulse) joint->impulse = add_scaled(ZERO_VECTOR, joint->impulse, joint->max_impulse / length);
    joint->impulse.w = 0.0f;
    apply_impulse(body, inverse_inertia, joint->offset, subtract(joint->impulse, old_impulse));
}

// runs sequential impulses over the grab and the contacts, clamping each impulse accumulated over the iterations rather than each iteration's
static void solve_contacts(rigid_body *body, const float inverse_inertia[AXIS_COUNT][AXIS_COUNT], grab_joint *joint) {
    for (int iteration = 0; iteration < SOLVER_ITERATIONS; iteration++) {
        if (joint) solve_grab(body, inverse_inertia, joint);
        for (int i = 0; i < body->contact_count; i++) {
            contact *c = &body->contacts[i];

            // coulomb friction per tangent, bounded by the normal impulse found so far
            for (int t = 0; t < TANGENT_COUNT; t++) {
                float speed = dot(contact_velocity(body, c->offset), FLOOR_TANGENTS[t]);
                float limit = FRICTION * c->normal_impulse;
                float old_impulse = c->tangent_impulse[t];
                float new_impulse = fmaxf(-limit, fminf(limit, old_impulse - speed * c->tangent_mass[t]));
                c->tangent_impulse[t] = new_impulse;
                apply_impulse(body, inverse_inertia, c->offset, add_scaled(ZERO_VECTOR, FLOOR_TANGENTS[t], new_impulse - old_impulse));
            }

            float speed = dot(contact_velocity(body, c->offset), FLOOR_NORMAL);
            float old_impulse = c->normal_impulse;
            float new_impulse = fmaxf(0.0f, old_impulse + (c->bias - speed) * c->normal_mass);
            c->normal_impulse = new_impulse;
            apply_impulse(body, inverse_inertia, c->offset, add_scaled(ZERO_VECTOR, FLOOR_NORMAL, new_impulse - old_impulse));
        }
    }
}

// sets up a body from a closed mesh, with mass properties from its surface or from its bounds if the surface is not usable
int init_rigid_body(rigid_body *body, const mesh *source, float floor_height, float units_per_metre) {
    *body = (rigid_body){0};
    if (!source || !source->points || !source->triangles || source->point_count <= 0 || source->triangle_count <= 0) {
        fprintf(stderr, "error: a rigid body needs a mesh with points and triangles\n");
        return 0;
    }

    mass_properties properties = polyhedron_mass_properties(source->points, source->triangles, source->triangle_count);
    mass_properties box = box_mass_properties(source->points, source->point_count);
    if (!mass_properties_plausible(&properties, box.mass)) {
        fprintf(stderr, "note: mesh volume %.3f does not fit its %.3f bounding box, so the body uses box mass properties\n", properties.mass, box.mass);
        properties = box;
    }

    int count = source->point_count;
    body->body_points = malloc((size_t)count * sizeof(point));
    body->candidate_depths = malloc((size_t)count * sizeof(float));
    body->candidate_offsets = malloc((size_t)count * sizeof(point));
    if (!body->body_points || !body->candidate_depths || !body->candidate_offsets) {
        free_rigid_body(body);
        fprintf(stderr, "error: could not allocate %d rigid body points\n", count);
        return 0;
    }

    body->centre_of_mass = (point){
        (float)properties.centre[0],
        (float)properties.centre[1],
        (float)properties.centre[2],
        1.0f
    };
    for (int i = 0; i < count; i++) {
        body->body_points[i] = subtract(source->points[i], body->centre_of_mass);
        float distance = vector_length(body->body_points[i]);
        if (distance > body->bounding_radius) body->bounding_radius = distance;
    }
    body->body_point_count = count;

    body->inverse_mass = (float)(1.0 / properties.mass);
    invert3(properties.inertia, body->inverse_inertia_body);
    body->floor_height = floor_height;
    body->units_per_metre = units_per_metre;
    body->orientation = (quaternion){1.0f, 0.0f, 0.0f, 0.0f};
    body->position = body->centre_of_mass;
    body->sleeping = 1;
    return 1;
}

// releases the body from the pose a spinning model has about the origin, with no linear velocity
void drop_rigid_body(rigid_body *body, quaternion orientation, point angular_velocity) {
    body->orientation = quaternion_normalise(orientation);
    mat4 rotation = build_rigid_transform_matrix(body->orientation, ORIGIN, ORIGIN);
    body->position = rotate_vector(&rotation, body->centre_of_mass);
    body->position.w = 1.0f;
    body->velocity = ZERO_VECTOR;
    body->angular_velocity = angular_velocity;
    body->angular_velocity.w = 0.0f;
    body->unstepped_seconds = 0.0;
    body->still_seconds = 0.0f;
    body->sleeping = 0;
    body->grabbed = 0;
    body->contact_count = 0;
}

// returns the distance along the ray, in lengths of direction, to the nearest surface of the body, or -1 on a miss;
// the hit is written as an offset from the centre of mass in the body frame
float pick_rigid_body(const rigid_body *body, const triangle *triangles, int triangle_count, point origin, point direction, point *out_grab_offset) {
    quaternion to_body = quaternion_conjugate(body->orientation);
    point local_origin = quaternion_rotate(to_body, subtract(origin, body->position));
    point local_direction = quaternion_rotate(to_body, direction);
    local_origin.w = 0.0f;
    local_direction.w = 0.0f;

    // moller-trumbore, two-sided, so an open mesh can be picked from inside as well
    float nearest = -1.0f;
    for (int t = 0; t < triangle_count; t++) {
        point p0 = body->body_points[triangles[t].a];
        point edge1 = subtract(body->body_points[triangles[t].b], p0);
        point edge2 = subtract(body->body_points[triangles[t].c], p0);
        point across = cross(local_direction, edge2);
        float determinant = dot(edge1, across);
        if (fabsf(determinant) < RAY_PARALLEL_EPSILON) continue;
        float inverse_determinant = 1.0f / determinant;
        point from_corner = subtract(local_origin, p0);
        float u = dot(from_corner, across) * inverse_determinant;
        if (u < 0.0f || u > 1.0f) continue;
        point up = cross(from_corner, edge1);
        float v = dot(local_direction, up) * inverse_determinant;
        if (v < 0.0f || u + v > 1.0f) continue;
        float distance = dot(edge2, up) * inverse_determinant;
        if (distance > 0.0f && (nearest < 0.0f || distance < nearest)) nearest = distance;
    }
    if (nearest >= 0.0f) {
        *out_grab_offset = add_scaled(local_origin, local_direction, nearest);
        out_grab_offset->w = 0.0f;
    }
    return nearest;
}

// holds the body at a point, pulling that point towards the target under gravity and contacts, so an off-centre grab tilts it
void grab_rigid_body(rigid_body *body, point grab_offset, point target) {
    body->grabbed = 1;
    body->grab_offset = grab_offset;
    body->grab_offset.w = 0.0f;
    body->grab_target = target;
    body->grab_target.w = 1.0f;
    body->sleeping = 0;
    body->still_seconds = 0.0f;
}

// lets go of a held body, which keeps its motion, capped so a fast flick cannot launch it out of view
void release_rigid_body(rigid_body *body) {
    body->grabbed = 0;
    float speed = vector_length(body->velocity);
    float max_speed = MAX_RELEASE_METRES_PER_SECOND * body->units_per_metre;
    if (speed > max_speed) body->velocity = add_scaled(ZERO_VECTOR, body->velocity, max_speed / speed);
}

// advances the body by one fixed step: gravity into velocity, contacts, then position
void step_rigid_body(rigid_body *body) {
    if (body->sleeping) return;

    // velocity takes gravity before contacts are solved, so a resting body has it cancelled within the same step
    body->velocity.y -= GRAVITY_METRES_PER_SECOND_SQUARED * body->units_per_metre * STEP_SECONDS;

    mat4 rotation = build_rigid_transform_matrix(body->orientation, ORIGIN, ORIGIN);
    float inverse_inertia[AXIS_COUNT][AXIS_COUNT];
    world_inverse_inertia(body, &rotation, inverse_inertia);

    // no vertex can reach the floor while the bounding sphere is clear of it
    if (body->position.y - body->bounding_radius > body->floor_height) {
        body->contact_count = 0;
    } else {
        find_contacts(body, &rotation, inverse_inertia);
    }
    grab_joint joint;
    if (body->grabbed) prepare_grab(body, &rotation, inverse_inertia, &joint);
    if (body->grabbed || body->contact_count > 0) solve_contacts(body, inverse_inertia, body->grabbed ? &joint : NULL);

    body->position = add_scaled(body->position, body->velocity, STEP_SECONDS);
    body->position.w = 1.0f;
    body->orientation = quaternion_integrate(body->orientation, body->angular_velocity, STEP_SECONDS);

    float linear_keep = 1.0f / (1.0f + STEP_SECONDS * LINEAR_DAMPING_PER_SECOND);
    // a held body is steadied by the hand, so it swings down to rest rather than rocking for many seconds
    float angular_damping = ANGULAR_DAMPING_PER_SECOND + (body->grabbed ? GRAB_ANGULAR_DAMPING_PER_SECOND : 0.0f);
    float angular_keep = 1.0f / (1.0f + STEP_SECONDS * angular_damping);
    body->velocity = add_scaled(ZERO_VECTOR, body->velocity, linear_keep);
    body->angular_velocity = add_scaled(ZERO_VECTOR, body->angular_velocity, angular_keep);

    float sleep_speed = SLEEP_LINEAR_METRES_PER_SECOND * body->units_per_metre;
    int still = !body->grabbed
        && body->contact_count > 0
        && vector_length(body->velocity) < sleep_speed
        && vector_length(body->angular_velocity) < SLEEP_ANGULAR_RADIANS_PER_SECOND;
    body->still_seconds = still ? body->still_seconds + STEP_SECONDS : 0.0f;
    if (body->still_seconds >= SLEEP_SECONDS) {
        body->sleeping = 1;
        body->velocity = ZERO_VECTOR;
        body->angular_velocity = ZERO_VECTOR;
    }
}

// runs as many fixed steps as the elapsed seconds cover, carrying the remainder to the next call
void advance_rigid_body(rigid_body *body, double seconds) {
    body->unstepped_seconds += seconds;
    int steps = 0;
    while (body->unstepped_seconds >= 1.0 / PHYSICS_STEPS_PER_SECOND && steps < MAX_STEPS_PER_ADVANCE) {
        step_rigid_body(body);
        body->unstepped_seconds -= 1.0 / PHYSICS_STEPS_PER_SECOND;
        steps++;
    }

    // a stalled frame drops its backlog rather than replaying it as fast motion
    if (steps == MAX_STEPS_PER_ADVANCE) body->unstepped_seconds = 0.0;
}

// returns the model matrix that draws the mesh at the body's pose
mat4 rigid_body_model_matrix(const rigid_body *body) {
    return build_rigid_transform_matrix(body->orientation, body->position, body->centre_of_mass);
}

// frees the body's point buffers
void free_rigid_body(rigid_body *body) {
    free(body->body_points);
    free(body->candidate_depths);
    free(body->candidate_offsets);
    body->body_points = NULL;
    body->candidate_depths = NULL;
    body->candidate_offsets = NULL;
    body->body_point_count = 0;
}
