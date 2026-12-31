#!/usr/bin/env bash
# Build the isolated matched-rendering benchmark (does not touch production sources/binaries).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="build/matched_rendering"
mkdir -p "$OUT/spv"
for sh in bg.vert bg.frag mesh.vert mesh.frag sdf_buffer.comp sdf_texture.comp sdf_analytic.comp; do
  glslc -O0 -I tools/report_prototypes/matched_rendering/shaders --target-env=vulkan1.2 \
    "tools/report_prototypes/matched_rendering/shaders/$sh" -o "$OUT/spv/$sh.spv"
done
glslc -O0 -I tools/report_prototypes/matched_rendering/shaders --target-env=vulkan1.2 -DANALYTIC_NORMAL \
  tools/report_prototypes/matched_rendering/shaders/sdf_analytic.comp -o "$OUT/spv/sdf_analytic_fast.comp.spv"
g++ -std=c++20 -O2 -Ithird_party/vk -Isrc -Ithird_party \
  tools/report_prototypes/matched_rendering/matched_bench.cpp \
  build/obj/src/core/Vulkan.o build/obj/src/core/Png.o build/obj/src/mesh/Mesh.o \
  -lvulkan -lglfw -lz -lm -lpthread -o "$OUT/matched_bench"
echo "built $OUT/matched_bench and $OUT/spv"
