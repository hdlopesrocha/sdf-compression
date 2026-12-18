#ifndef SDFC_NODES_GLSL
#define SDFC_NODES_GLSL

#include "types.glsl"

// Compression-side standard bindings:
//   binding 3: GpuNode[]
//   binding 4: ResidualData[]
layout(std430, binding = 3) readonly buffer OctNodes { GpuNode gNodes[]; };
layout(std430, binding = 4) readonly buffer Residuals { ResidualData gResiduals[]; };

#endif
