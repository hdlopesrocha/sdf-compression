#ifndef MATCHED_SDF_MARCH_GLSL
#define MATCHED_SDF_MARCH_GLSL
struct MarchResult { bool hit; float t; int steps; };
MarchResult marchRay(vec3 ro, vec3 rd) {
    MarchResult r;
    r.hit = false; r.t = 0.0; r.steps = 0;
    float t0, t1;
    if (!intersectBox(ro, rd, pc.gridMin.xyz, pc.gridMax.xyz, t0, t1)) return r;
    float t = max(t0, 0.0);
    float tEnd = t1;
    int maxSteps = int(pc.gridMax.w + 0.5);
    float stepScale = pc.params.x;
    float eps = pc.params.y;
    for (int s = 0; s < maxSteps; ++s) {
        vec3 p = ro + rd * t;
        float d = sampleField(p);
        r.steps = s + 1;
        if (d < eps) { r.hit = true; r.t = t; return r; }
        t += max(d * stepScale, eps * 0.5);
        if (t > tEnd) break;
    }
    return r;
}
#endif
