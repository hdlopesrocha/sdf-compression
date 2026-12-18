#ifndef SDFC_TYPES_GLSL
#define SDFC_TYPES_GLSL

struct GpuPrimDef {
    uint type;
    uint reserved;
    float p[8];
};

struct GpuPrimInstance {
    uint primDef;
    uint foldFlags;
    float invM[12]; // local = M*p + t (3x4 row major)
    float distScale;
    float foldParams[4];
};

struct GpuExprInst {
    uint op;
    uint arg;
    float k;
    float pad;
};

struct GpuNode {
    vec4 centerHalf; // xyz center, w half extent
    ivec4 cp;        // x firstChild (-1 leaf), y parent, z residualIndex (-1 none), w flags
    ivec4 info;      // x maxAvailableLod, y depth, z primitiveCount, w explanation class
};

struct ResidualData {
    float c[8]; // trilinear corner values, index = ix + 2*iy + 4*iz
};

struct GpuLodState {
    int selectedLod;
    int prevLod;
    int overrideLod;
    float transition;
};

struct NodeStats {
    float fitErrorBefore;
    float fitErrorAfter;
    float rmsBefore;
    float rmsAfter;
    float gradientMean;
    float gradientMax;
    float curvatureMean;
    float curvatureMax;
    float waveletDetail;
    float minAbsRef;
    float surfaceProximity;
    int primitiveCount;
    int explanation;
    int pad0;
    float pad1;
    float pad2;
};

struct SurfaceSample {
    vec4 pos;
    vec4 normal;
};

struct ExprView {
    int opOffset;
    int opCount;
    int instOffset;
    int instCount;
    int defOffset;
    int defCount;
};

const uint NODE_FLAG_LEAF        = 1u;
const uint NODE_FLAG_HAS_RESIDUAL= 2u;
const uint NODE_FLAG_NEAR_SURF   = 4u;
const uint NODE_FLAG_MIRROR_SKIP = 8u;
const uint NODE_FLAG_MIRRORED    = 16u;
const uint NODE_FLAG_LOCKED      = 32u;

const uint FOLD_MIRROR_X = 1u;
const uint FOLD_MIRROR_Y = 2u;
const uint FOLD_MIRROR_Z = 4u;
const uint FOLD_REPEAT_X = 8u;
const uint FOLD_REPEAT_Y = 16u;
const uint FOLD_REPEAT_Z = 32u;
const uint FOLD_RADIAL   = 64u;

const uint OP_PRIM            = 0u;
const uint OP_UNION           = 1u;
const uint OP_INTERSECT       = 2u;
const uint OP_SUBTRACT        = 3u;
const uint OP_SMOOTH_UNION    = 4u;
const uint OP_SMOOTH_SUBTRACT = 5u;
const uint OP_SMOOTH_INTERSECT= 6u;

const uint FOLD_WORLD_MIRROR_X = 1u << 0;
const uint FOLD_WORLD_MIRROR_Y = 1u << 1;
const uint FOLD_WORLD_MIRROR_Z = 1u << 2;
const uint FOLD_WORLD_ROT_2    = 1u << 3;
const uint FOLD_WORLD_ROT_3    = 1u << 4;
const uint FOLD_WORLD_ROT_4    = 1u << 5;
const uint FOLD_WORLD_ROT_6    = 1u << 6;
const uint FOLD_WORLD_ROT_8    = 1u << 7;
const uint FOLD_WORLD_REPEAT   = 1u << 8;

const int MAX_OCTREE_DEPTH = 10;
const int MAX_EXPR_STACK = 32;

#endif
