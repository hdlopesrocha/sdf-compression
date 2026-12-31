#ifndef MATCHED_SDF_COMMON_GLSL
#define MATCHED_SDF_COMMON_GLSL
vec3 legacyBg(float rdY) {
    return mix(vec3(0.06, 0.08, 0.12), vec3(0.16, 0.20, 0.28), clamp(rdY * 0.5 + 0.5, 0.0, 1.0));
}
uint packUnorm4x8Local(vec4 v) {
    uvec4 u = uvec4(round(clamp(v, 0.0, 1.0) * 255.0));
    return u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
}
bool intersectBox(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, out float t0, out float t1) {
    vec3 inv = 1.0 / vec3(abs(rd.x) < 1e-9 ? 1e-9 : rd.x, abs(rd.y) < 1e-9 ? 1e-9 : rd.y, abs(rd.z) < 1e-9 ? 1e-9 : rd.z);
    vec3 a = (bmin - ro) * inv;
    vec3 b = (bmax - ro) * inv;
    vec3 tsm = min(a, b), tbg = max(a, b);
    t0 = max(max(tsm.x, tsm.y), tsm.z);
    t1 = min(min(tbg.x, tbg.y), tbg.z);
    return t1 >= max(t0, 0.0);
}
#endif
