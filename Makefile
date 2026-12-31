CXX ?= g++
CXXFLAGS ?= -std=c++20 -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -MMD -MP
INCLUDES := -Ithird_party/vk -Isrc -Ithird_party -Ithird_party/imgui -Ithird_party/imgui/backends
DEFINES := -DGLFW_INCLUDE_VULKAN -DNOMINMAX
LDFLAGS := -lvulkan -lglfw -lz -lm -lpthread
BUILD := build
OBJ := $(BUILD)/obj

SHADER_SRC := $(wildcard shaders/*.comp shaders/*.vert shaders/*.frag)
SHADER_SPV := $(patsubst shaders/%.comp,$(BUILD)/shaders/%.spv,$(filter %.comp,$(SHADER_SRC))) \
              $(patsubst shaders/%.vert,$(BUILD)/shaders/%.spv,$(filter %.vert,$(SHADER_SRC))) \
              $(patsubst shaders/%.frag,$(BUILD)/shaders/%.spv,$(filter %.frag,$(SHADER_SRC)))
SHADER_DEPS := $(wildcard shaders/common/*.glsl shaders/*.glsl)

IMGUI_SRC := third_party/imgui/imgui.cpp third_party/imgui/imgui_draw.cpp \
             third_party/imgui/imgui_tables.cpp third_party/imgui/imgui_widgets.cpp \
             third_party/imgui/backends/imgui_impl_glfw.cpp \
             third_party/imgui/backends/imgui_impl_vulkan.cpp
IMGUI_OBJ := $(patsubst %.cpp,$(OBJ)/%.o,$(IMGUI_SRC))

CORE_SRC := src/core/Vulkan.cpp src/core/Png.cpp src/core/GpuScan.cpp
MESH_SRC := src/mesh/Mesh.cpp src/mesh/GpuBvh.cpp
COMP_SRC := $(wildcard src/compression/*.cpp)
RT_SRC := $(wildcard src/runtime/*.cpp)
APP_SRC := $(wildcard src/app/*.cpp)
LIB_SRC := $(CORE_SRC) $(MESH_SRC) $(COMP_SRC) $(RT_SRC)
LIB_OBJ := $(patsubst %.cpp,$(OBJ)/%.o,$(LIB_SRC))
APP_OBJ := $(patsubst %.cpp,$(OBJ)/%.o,$(APP_SRC))

.PHONY: all app shaders clean test test-xdf test-adaptive2 test-certification test-structure test-multiresolution test-evolution test-universal test-runtime-scheduler test-autonomous-research test-universal-geometry test-universal-geometry-compiler test-information-theory test-procedural-discovery test-geometry-evolution test-matched-rendering test-trainer
all: app shaders

app: $(BUILD)/sdfc
shaders: $(SHADER_SPV)

$(BUILD)/sdfc: $(LIB_OBJ) $(APP_OBJ) $(IMGUI_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(OBJ)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(DEFINES) -c $< -o $@

$(BUILD)/shaders/%.spv: shaders/%.comp $(SHADER_DEPS)
	@mkdir -p $(dir $@)
	glslc -Ishaders -O0 --target-env=vulkan1.2 $< -o $@

$(BUILD)/shaders/%.spv: shaders/%.vert $(SHADER_DEPS)
	@mkdir -p $(dir $@)
	glslc -Ishaders -O0 --target-env=vulkan1.2 $< -o $@

$(BUILD)/shaders/%.spv: shaders/%.frag $(SHADER_DEPS)
	@mkdir -p $(dir $@)
	glslc -Ishaders -O0 --target-env=vulkan1.2 $< -o $@


$(OBJ)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(DEFINES) -c $< -o $@

test: app shaders
	python3 tests/run_tests.py
	python3 tests/test_xdf.py
	python3 tests/test_adaptive2.py
	python3 tests/test_certification.py
	python3 tests/test_structure.py
	python3 tests/test_multiresolution.py
	python3 tests/test_evolution.py
	python3 tests/test_universal_compiler.py
	python3 tests/test_runtime_scheduler.py
	python3 tests/test_autonomous_research.py
	python3 tests/test_universal_geometry.py
	python3 tests/test_universal_geometry_compiler.py
	python3 tests/test_information_theory.py
	python3 tests/test_procedural_discovery.py
	python3 tests/test_geometry_evolution.py
	python3 tests/test_matched_rendering.py

test-xdf: app shaders
	python3 tests/test_xdf.py

test-adaptive2: app shaders
	python3 tests/test_adaptive2.py

test-certification: app shaders
	python3 tests/test_certification.py

test-structure: app shaders
	python3 tests/test_structure.py

test-multiresolution: app shaders
	python3 tests/test_multiresolution.py

test-evolution: app shaders
	python3 tests/test_evolution.py
	python3 tests/test_evolution.py

test-universal: app shaders
	python3 tests/test_universal_compiler.py

test-runtime-scheduler: app shaders
	python3 tests/test_runtime_scheduler.py

test-autonomous-research: app shaders
	python3 tests/test_autonomous_research.py

test-universal-geometry: app shaders
	python3 tests/test_universal_geometry.py

test-universal-geometry-compiler:
	python3 tests/test_universal_geometry_compiler.py

test-information-theory:
	python3 tests/test_information_theory.py
	python3 tests/test_universal_geometry_compiler.py
	python3 tests/test_information_theory.py

test-procedural-discovery:
	python3 tests/test_procedural_discovery.py

test-geometry-evolution:
	python3 tests/test_geometry_evolution.py

test-matched-rendering:
	python3 tests/test_matched_rendering.py

test-trainer:
	PYTHONPATH=tools python3 -m unittest discover -s tools/neural_sdf_trainer/tests -v

clean:
	rm -rf $(BUILD)

ifeq ($(filter clean,$(MAKECMDGOALS)),)
-include $(shell find $(OBJ) -name '*.d' 2>/dev/null)
endif



