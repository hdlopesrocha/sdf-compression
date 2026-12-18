#ifndef SDFC_RESIDUAL_GLSL
#define SDFC_RESIDUAL_GLSL

#include "types.glsl"

float halfQuantize(float x) {
    return unpackHalf2x16(packHalf2x16(vec2(x, 0.0))).x;
}

// Adaptive trilinear residual cell evaluated at local u in [-1, 1]^3.
// Corner index k = ix + 2*iy + 4*iz with ix,iy,iz in {0,1}.
// terms: 0 = cell average constant, 1 = linearized at center, 2 = full trilinear.
float evalResidual(ResidualData r, vec3 u, int terms, bool reducedPrecision) {
    if (!reducedPrecision) {
        // Direct evaluation avoids copying the 8-corner array for the common FP32 path.
        if (terms <= 0) {
            return (r.c[0] + r.c[1] + r.c[2] + r.c[3] + r.c[4] + r.c[5] + r.c[6] + r.c[7]) * 0.125;
        }
        if (terms == 1) {
            float a0 = (r.c[0] + r.c[1] + r.c[2] + r.c[3] + r.c[4] + r.c[5] + r.c[6] + r.c[7]) * 0.125;
            float ax = ((r.c[1] + r.c[3] + r.c[5] + r.c[7]) - (r.c[0] + r.c[2] + r.c[4] + r.c[6])) * 0.125;
            float ay = ((r.c[2] + r.c[3] + r.c[6] + r.c[7]) - (r.c[0] + r.c[1] + r.c[4] + r.c[5])) * 0.125;
            float az = ((r.c[4] + r.c[5] + r.c[6] + r.c[7]) - (r.c[0] + r.c[1] + r.c[2] + r.c[3])) * 0.125;
            return a0 + ax * u.x + ay * u.y + az * u.z;
        }
        float x0 = 0.5 - 0.5 * u.x, x1 = 0.5 + 0.5 * u.x;
        float y0 = 0.5 - 0.5 * u.y, y1 = 0.5 + 0.5 * u.y;
        float z0 = 0.5 - 0.5 * u.z, z1 = 0.5 + 0.5 * u.z;
        return r.c[0] * x0 * y0 * z0 + r.c[1] * x1 * y0 * z0 + r.c[2] * x0 * y1 * z0 + r.c[3] * x1 * y1 * z0
             + r.c[4] * x0 * y0 * z1 + r.c[5] * x1 * y0 * z1 + r.c[6] * x0 * y1 * z1 + r.c[7] * x1 * y1 * z1;
    }
    float c[8];
    for (int k = 0; k < 8; ++k) c[k] = halfQuantize(r.c[k]);
    if (terms <= 0) {
        return (c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7]) * 0.125;
    }
    if (terms == 1) {
        float a0 = (c[0] + c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7]) * 0.125;
        float ax = ((c[1] + c[3] + c[5] + c[7]) - (c[0] + c[2] + c[4] + c[6])) * 0.125;
        float ay = ((c[2] + c[3] + c[6] + c[7]) - (c[0] + c[1] + c[4] + c[5])) * 0.125;
        float az = ((c[4] + c[5] + c[6] + c[7]) - (c[0] + c[1] + c[2] + c[3])) * 0.125;
        return a0 + ax * u.x + ay * u.y + az * u.z;
    }
    float x0 = 0.5 - 0.5 * u.x, x1 = 0.5 + 0.5 * u.x;
    float y0 = 0.5 - 0.5 * u.y, y1 = 0.5 + 0.5 * u.y;
    float z0 = 0.5 - 0.5 * u.z, z1 = 0.5 + 0.5 * u.z;
    return c[0] * x0 * y0 * z0 + c[1] * x1 * y0 * z0 + c[2] * x0 * y1 * z0 + c[3] * x1 * y1 * z0
         + c[4] * x0 * y0 * z1 + c[5] * x1 * y0 * z1 + c[6] * x0 * y1 * z1 + c[7] * x1 * y1 * z1;
}

#endif
