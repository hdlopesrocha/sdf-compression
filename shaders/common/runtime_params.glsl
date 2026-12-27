#ifndef SDFC_RUNTIME_PARAMS_GLSL
#define SDFC_RUNTIME_PARAMS_GLSL

struct RuntimeParams {
    vec4 camPos;
    vec4 camForward;    // xyz = forward, w = tanHalfFov
    vec4 camRight;      // xyz = right, w = viewportHeight
    vec4 camUp;         // xyz = up, w = orthoHeight
    vec4 camTarget;     // xyz = target, w = cameraDistance
    vec4 targetParams;  // x = targetPixelError, y = hysteresis, z = transitionDuration, w = distanceFalloff
    vec4 rootCenterHalf;
    vec4 imgInfo;       // x = width, y = height, z = deltaTime, w = aspect
    ivec4 lodParams;    // x = mode (0 auto, 1 manual, 2 distance), y = manualLod, z = minLod, w = maxLod
    ivec4 lodInfo;      // x = lodCount, y = availableLods, z = nodeCount, w = reserved
    ivec4 misc;         // x = useOrtho, y = useTransitions, z = transitionSafe, w = debugMode
    ivec4 symFlags;     // x = symmetryEnabled, y = mirrorAxis (-1 none), z = rotationCount, w = repetitionEnabled
    vec4 symPlane;      // xyz = mirrorNormal, w = mirrorOffset
    vec4 symPeriod;     // xyz = period, w = radialCount
    ivec4 lodDepths0;   // depth thresholds for LOD 0..3
    ivec4 lodDepths1;   // depth thresholds for LOD 4..7
    vec4 evalA[7];      // x = residualTerms, y = maxPrimitiveEval, z = reducedPrecision, w = maxSteps
    vec4 evalB[7];      // x = stepScale, y = epsilon, z = shadowSteps, w = samplingEffort
    vec4 refInfo;       // x = refGridDim, y = gridMinX, ... (unused, use refMin/refMax)
    vec4 refMin;
    vec4 refMax;
    vec4 extra;
    ivec4 evalFlags[7]; // x = conservativeFallback enabled
    // Continuous-time rigid/similarity motion ABI.
    // motionTime.x = timestamp t (s), y = world scale s(t), z = active flag, w = reserved.
    // Rows encode the inverse similarity affine y = A*x + t for closed-form random access.
    vec4 motionTime;
    vec4 motionInvRow0;
    vec4 motionInvRow1;
    vec4 motionInvRow2;
};

#endif
