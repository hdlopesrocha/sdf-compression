#version 450
layout(push_constant) uniform PC {
    vec4 camPosTan; // xyz camPos, w tanHalf
    vec4 camFwd;
    vec4 camRight;
    vec4 camUp;
    vec4 imgInfo;   // x width, y height, z aspect, w unused
} pc;
layout(location = 0) out vec4 outColor;
vec3 legacyBg(float rdY) {
    return mix(vec3(0.06, 0.08, 0.12), vec3(0.16, 0.20, 0.28), clamp(rdY * 0.5 + 0.5, 0.0, 1.0));
}
void main() {
    float W = pc.imgInfo.x, H = pc.imgInfo.y, aspect = pc.imgInfo.z;
    float ndcX = (gl_FragCoord.x / W) * 2.0 - 1.0;
    float ndcY = 1.0 - (gl_FragCoord.y / H) * 2.0;
    float tanHalf = pc.camPosTan.w;
    vec3 rd = normalize(pc.camFwd.xyz + pc.camRight.xyz * (ndcX * aspect * tanHalf) + pc.camUp.xyz * (ndcY * tanHalf));
    outColor = vec4(legacyBg(rd.y), 0.0);
}
