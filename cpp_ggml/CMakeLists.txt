cmake_minimum_required(VERSION 3.14)
project(loopmap_ggml LANGUAGES C CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(LOOPMAP_GGML_BUILD_CLI   "Build the loopmap-cli binary"             ON)
option(LOOPMAP_GGML_SHARED      "Build libloopmap_ggml as a shared library" OFF)
option(LOOPMAP_GGML_BUILD_TESTS "Build the regression tests (need a GGUF to run)" ON)

# Backend forwarding to ggml. At most one GPU backend per build directory;
# CPU is always included (GPU builds fall back to CPU for unsupported ops).
option(LOOPMAP_GGML_CUDA    "Enable CUDA backend in ggml"    OFF)
option(LOOPMAP_W8A16_CUBLAS "Compile-time: always route Q8_0 W8A16 weights through cuBLAS dequantization (the runtime default does this via LOOPMAP_CUDA_FORCE_CUBLAS; enable only for a fixed exact-only binary)" OFF)
option(LOOPMAP_GGML_METAL   "Enable Metal backend in ggml"   OFF)
option(LOOPMAP_GGML_VULKAN  "Enable Vulkan backend in ggml"  OFF)
option(LOOPMAP_GGML_HIPBLAS "Enable HIPBLAS backend in ggml" OFF)

# Compile the parity stage-dump hooks (LOOPMAP_DUMP_DIR via RuntimeOptions).
# Production builds keep this OFF to save binary size and compile time.
option(LOOPMAP_ENABLE_DUMP "Compile parity stage-dump hooks" OFF)

set(_loopmap_gpu_backends 0)
foreach(_backend LOOPMAP_GGML_CUDA LOOPMAP_GGML_METAL LOOPMAP_GGML_VULKAN LOOPMAP_GGML_HIPBLAS)
    if(${_backend})
        math(EXPR _loopmap_gpu_backends "${_loopmap_gpu_backends} + 1")
    endif()
endforeach()
if(_loopmap_gpu_backends GREATER 1)
    message(FATAL_ERROR "Select at most one GPU backend per build directory")
endif()

# ggml uses CMake's `native` CUDA architecture only with CMake >=3.24. On
# older CMake, select the attached GPU instead of compiling a broad list that
# can include device intrinsics unavailable in the installed CUDA toolkit.
if(LOOPMAP_GGML_CUDA AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_VERSION VERSION_LESS 3.24)
    find_program(NVIDIA_SMI nvidia-smi)
    if(NVIDIA_SMI)
        execute_process(
            COMMAND ${NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE _loopmap_cuda_compute_cap
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        string(REGEX MATCH "^[0-9]+\\.[0-9]+" _loopmap_cuda_compute_cap "${_loopmap_cuda_compute_cap}")
        if(_loopmap_cuda_compute_cap)
            string(REPLACE "." "" CMAKE_CUDA_ARCHITECTURES "${_loopmap_cuda_compute_cap}")
            message(STATUS "CUDA architecture auto-detected: ${CMAKE_CUDA_ARCHITECTURES}")
        endif()
    endif()
endif()

if(LOOPMAP_GGML_CUDA)
    set(GGML_CUDA        ON CACHE BOOL "" FORCE)
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "Replay CUDA graphs" FORCE)
    # W8A16 resident Q8_0 weights: ggml-cuda's MMQ kernels quantize the
    # ACTIVATION to q8_1, which is a second rounding upstream W8A16 does not
    # take. The runtime sets LOOPMAP_CUDA_FORCE_CUBLAS by default (see
    # configure_backend_env) so Q8_0 W8A16 goes through cuBLAS dequantization
    # (dequant weight -> F16/F32 GEMM, no activation quantization). Set
    # LOOPMAP_W8A16_MMQ=1 for the native MMQ speed arm. The compile option
    # below pins the exact path for an A/B binary; it is off by default so the
    # runtime choice stays available.
    set(GGML_CUDA_FORCE_CUBLAS ${LOOPMAP_W8A16_CUBLAS} CACHE BOOL "" FORCE)
endif()
if(LOOPMAP_GGML_METAL)
    set(GGML_METAL   ON CACHE BOOL "" FORCE)
endif()
if(LOOPMAP_GGML_VULKAN)
    set(GGML_VULKAN  ON CACHE BOOL "" FORCE)
endif()
if(LOOPMAP_GGML_HIPBLAS)
    set(GGML_HIP     ON CACHE BOOL "" FORCE)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# ggml.
#
# GGML_LLAMAFILE=ON enables ggml's tinyBLAS path (an AVX-512 / AVX2 tiled
# SGEMM for F32 x F32 mul_mat) — the CPU GEMM path the conv im2col pipeline
# and every linear run through, with graceful fallback on older hosts.
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
option(GGML_LLAMAFILE "Enable tinyBLAS SGEMM kernels in ggml" ON)

# Apply the local ggml integration patches before we descend into the
# submodule. They live in third_party/ggml-patches/ and are applied
# idempotently; zero patches is a valid configuration. See
# scripts/apply_ggml_patches.sh; it can also be invoked standalone.
execute_process(
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/apply_ggml_patches.sh
    RESULT_VARIABLE _ggml_patch_result
    OUTPUT_VARIABLE _ggml_patch_output
    ERROR_VARIABLE  _ggml_patch_error
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_STRIP_TRAILING_WHITESPACE
)
if(NOT _ggml_patch_result EQUAL 0)
    message(FATAL_ERROR
        "Failed to apply the ggml integration patches (exit ${_ggml_patch_result}):\n"
        "stdout:\n${_ggml_patch_output}\n"
        "stderr:\n${_ggml_patch_error}")
endif()
message(STATUS "${_ggml_patch_output}")

add_subdirectory(third_party/ggml EXCLUDE_FROM_ALL)

# stb (header-only interface target)
add_library(loopmap_stb INTERFACE)
target_include_directories(loopmap_stb INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb)

set(LOOPMAP_GGML_SOURCES
    src/common.cpp
    src/image_io.cpp
    src/gguf_loader.cpp
    src/backend.cpp
    src/camera.cpp
    src/loopmap_graph.cpp
    src/schedule.cpp
    src/sp_comm.cpp
    src/sparse_attn.cpp
)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/capi.cpp)
    list(APPEND LOOPMAP_GGML_SOURCES src/capi.cpp)
endif()

if(LOOPMAP_GGML_SHARED)
    add_library(loopmap_ggml SHARED ${LOOPMAP_GGML_SOURCES})
else()
    add_library(loopmap_ggml STATIC ${LOOPMAP_GGML_SOURCES})
endif()

# Propagate the active GPU backend to src/backend.cpp so it knows which
# ggml_backend_*_init() to call. ggml itself is configured above via the
# GGML_* cache vars; these definitions just gate our wiring code.
if(LOOPMAP_GGML_CUDA)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_CUDA_HOSTPIN)
    target_link_libraries(loopmap_ggml PRIVATE CUDA::cudart)
endif()
if(LOOPMAP_GGML_METAL)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_USE_METAL)
endif()
if(LOOPMAP_GGML_VULKAN)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_USE_VULKAN)
endif()
if(LOOPMAP_GGML_HIPBLAS)
    # HIP uses the CUDA backend code path in ggml.
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_USE_CUDA)
endif()
if(LOOPMAP_ENABLE_DUMP)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_ENABLE_DUMP)
endif()

target_include_directories(loopmap_ggml
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(loopmap_ggml
    PUBLIC  ggml
    PRIVATE loopmap_stb)

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(loopmap_ggml PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(loopmap_ggml PRIVATE LOOPMAP_USE_OPENMP)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(loopmap_ggml PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(LOOPMAP_GGML_BUILD_CLI)
    add_executable(loopmap-cli src/cli.cpp)
    target_link_libraries(loopmap-cli PRIVATE loopmap_ggml)
endif()

if(LOOPMAP_GGML_BUILD_TESTS)
    foreach(_t test_capi test_fa_f32acc test_loop_parity test_s2_independence test_schedule_equivalence test_schedule_options test_sp_dist)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/${_t}.cpp)
            add_executable(${_t} tests/${_t}.cpp)
            target_link_libraries(${_t} PRIVATE loopmap_ggml)
        endif()
    endforeach()
endif()
