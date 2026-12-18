#ifndef SDFC_REFGRID_GLSL
#define SDFC_REFGRID_GLSL

// binding 5: sampled reference SDF grid (row-major x fastest)
layout(std430, binding = 5) readonly buffer RefGrid { float gRefGrid[]; };

float sampleRefGrid(vec3 p, vec3 gridMin, vec3 gridMax, int dim) {
    vec3 rel = (p - gridMin) / (gridMax - gridMin);
    rel = clamp(rel, vec3(0.0), vec3(1.0));
    vec3 fc = rel * float(dim - 1);
    ivec3 i0 = ivec3(floor(fc));
    ivec3 i1 = min(i0 + 1, ivec3(dim - 1));
    vec3 f = fc - vec3(i0);
    int dx = dim, dy = dim;
    int o000 = (i0.z * dy + i0.y) * dx + i0.x;
    int o100 = (i0.z * dy + i0.y) * dx + i1.x;
    int o010 = (i0.z * dy + i1.y) * dx + i0.x;
    int o110 = (i0.z * dy + i1.y) * dx + i1.x;
    int o001 = (i1.z * dy + i0.y) * dx + i0.x;
    int o101 = (i1.z * dy + i0.y) * dx + i1.x;
    int o011 = (i1.z * dy + i1.y) * dx + i0.x;
    int o111 = (i1.z * dy + i1.y) * dx + i1.x;
    float c00 = mix(gRefGrid[o000], gRefGrid[o100], f.x);
    float c10 = mix(gRefGrid[o010], gRefGrid[o110], f.x);
    float c01 = mix(gRefGrid[o001], gRefGrid[o101], f.x);
    float c11 = mix(gRefGrid[o011], gRefGrid[o111], f.x);
    float c0 = mix(c00, c10, f.y);
    float c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

#endif
