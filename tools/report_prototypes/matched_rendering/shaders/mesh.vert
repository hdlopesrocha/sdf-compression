#version 450
layout(push_constant) uniform PC {
    vec4 camPosTan;
    vec4 camFwd;
    vec4 camRight;
    vec4 camUp;
    vec4 imgInfo;
} pc;
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vNormal;
void main() {
    vec3 rel = inPos - pc.camPosTan.xyz;
    float x = dot(rel, pc.camRight.xyz);
    float y = dot(rel, pc.camUp.xyz);
    float z = dot(rel, pc.camFwd.xyz);
    float aspect = pc.imgInfo.z;
    float tanHalf = pc.camPosTan.w;
    float nearP = 0.01, farP = 100.0;
    float A = farP / (farP - nearP);
    float B = -farP * nearP / (farP - nearP);
    gl_Position = vec4(x / (aspect * tanHalf), -y / tanHalf, z * A + B, z);
    vPos = inPos;
    vNormal = inNormal;
}
