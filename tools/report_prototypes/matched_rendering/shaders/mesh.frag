#version 450
layout(push_constant) uniform PC {
    vec4 camPosTan;
    vec4 camFwd;
    vec4 camRight;
    vec4 camUp;
    vec4 imgInfo;
} pc;
layout(location = 0) in vec3 vPos;
layout(location = 1) in vec3 vNormal;
layout(location = 0) out vec4 outColor;
vec3 legacyBg(float rdY) {
    return mix(vec3(0.06, 0.08, 0.12), vec3(0.16, 0.20, 0.28), clamp(rdY * 0.5 + 0.5, 0.0, 1.0));
}
void main() {
    vec3 n = normalize(vNormal);
    vec3 lp = normalize(vec3(0.55, 0.80, 0.35));
    float shade = 0.22 + 0.78 * max(dot(n, lp), 0.0);
    vec3 col = vec3(0.82, 0.79, 0.74) * shade;
    vec3 rd = normalize(vPos - pc.camPosTan.xyz);
    float t = length(vPos - pc.camPosTan.xyz);
    vec3 bg = legacyBg(rd.y);
    col = mix(col, bg, clamp((t - 1.0) * 0.12, 0.0, 0.35));
    col = pow(clamp(col, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
