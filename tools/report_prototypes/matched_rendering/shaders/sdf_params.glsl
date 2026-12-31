layout(push_constant) uniform PC {
    vec4 camPosTan; // xyz camPos, w tanHalf
    vec4 camFwd;    // xyz forward
    vec4 camRight;  // xyz right
    vec4 camUp;     // xyz up
    vec4 gridMin;   // xyz domain min, w grid dim
    vec4 gridMax;   // xyz domain max, w maxSteps
    vec4 params;    // x stepScale, y eps, z width, w height
    vec4 extra;     // x torus R, y torus r, z/w reserved
} pc;
