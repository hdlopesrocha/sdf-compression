#ifndef SDFC_MOTION_GLSL
#define SDFC_MOTION_GLSL

// Continuous-time rigid/similarity motion prototype.
// This header must be included after the "Params { RuntimeParams gP; }" declaration.
// CPU evaluates the closed-form oscillator trajectory at the requested timestamp and
// uploads the inverse similarity affine y = A*x + t (A = R^T / s) plus world scale s.
// Forward world transform of the static asset: x = c + s * R * (y - c) + b.
// Applying the exact similarity inverse before static field lookup keeps an exact
// local SDF an exact world SDF scaled by s.

vec3 inverseMotionPoint(vec3 p) {
    if (gP.motionTime.z < 0.5) return p;
    return vec3(
        dot(gP.motionInvRow0.xyz, p) + gP.motionInvRow0.w,
        dot(gP.motionInvRow1.xyz, p) + gP.motionInvRow1.w,
        dot(gP.motionInvRow2.xyz, p) + gP.motionInvRow2.w);
}

// Inverse rotation applied to a direction (unscaled, preserves unit length).
vec3 inverseMotionDirection(vec3 d) {
    if (gP.motionTime.z < 0.5) return d;
    float s = gP.motionTime.y;
    return vec3(
        dot(gP.motionInvRow0.xyz, d),
        dot(gP.motionInvRow1.xyz, d),
        dot(gP.motionInvRow2.xyz, d)) * s;
}

float motionWorldScale() {
    return gP.motionTime.z < 0.5 ? 1.0 : gP.motionTime.y;
}

#endif
