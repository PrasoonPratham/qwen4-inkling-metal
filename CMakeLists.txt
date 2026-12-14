cmake_minimum_required(VERSION 3.25)

project(qwen4_m4max VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# Export compile commands for tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler flags: Apple M4 Max target, strict IEEE 754 NaN/Inf safety (never -ffast-math)
set(QWEN4_COMMON_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wno-unused-parameter
    -fno-fast-math
)

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    list(APPEND QWEN4_COMMON_FLAGS -O3 -mcpu=apple-m4)
endif()

set(QWEN4_OBJCXX_FLAGS
    ${QWEN4_COMMON_FLAGS}
    -fobjc-arc
)

# Frameworks on macOS
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)

set(QWEN4_FRAMEWORKS
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    ${ACCELERATE_FRAMEWORK}
)

# Core C++20 runtime (safetensors mmap, BPE tokenizer, Layer-2 Engram CPU lookup, optional DSparkScheduler)
set(QWEN4_RUNTIME_SOURCES
    src/safetensors.cpp
    src/tokenizer.cpp
    src/engram.cpp
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/dspark_scheduler.cpp")
    list(APPEND QWEN4_RUNTIME_SOURCES src/dspark_scheduler.cpp)
endif()

add_library(qwen4_runtime STATIC ${QWEN4_RUNTIME_SOURCES})

target_include_directories(qwen4_runtime
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(qwen4_runtime
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${QWEN4_COMMON_FLAGS}>
)

target_compile_definitions(qwen4_runtime
    PUBLIC
        QWEN4_DEFAULT_SHADERS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

target_link_libraries(qwen4_runtime
    PUBLIC
        ${ACCELERATE_FRAMEWORK}
)

# Metal + Engine Graph + DFlash2 library (owned by @engine-graph and @qwen4-specdec)
set(QWEN4_ENGINE_SOURCES "")
foreach(_src IN ITEMS src/metal_ctx.mm src/kv_cache.mm src/engine.mm src/dflash2.mm)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        list(APPEND QWEN4_ENGINE_SOURCES "${_src}")
    endif()
endforeach()

if(QWEN4_ENGINE_SOURCES)
    add_library(qwen4_engine STATIC ${QWEN4_ENGINE_SOURCES})
    target_include_directories(qwen4_engine
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_options(qwen4_engine
        PRIVATE
            $<$<COMPILE_LANGUAGE:OBJCXX>:${QWEN4_OBJCXX_FLAGS}>
            $<$<COMPILE_LANGUAGE:CXX>:${QWEN4_COMMON_FLAGS}>
    )
    target_link_libraries(qwen4_engine
        PUBLIC
            qwen4_runtime
            ${QWEN4_FRAMEWORKS}
    )
endif()

# Main CLI / Benchmark executable (built once engine.mm exists)
if(TARGET qwen4_engine AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine.mm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(qwen4 src/main.cpp)
    target_include_directories(qwen4
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_options(qwen4
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${QWEN4_COMMON_FLAGS}>
    )
    target_link_libraries(qwen4 PRIVATE qwen4_engine qwen4_runtime ${QWEN4_FRAMEWORKS})
endif()

# Tests (owned by @verifier)
option(QWEN4_BUILD_TESTS "Build kernel and runtime verification tests" ON)
if(QWEN4_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernels.mm")
    add_executable(test_kernels tests/test_kernels.mm)
    target_include_directories(test_kernels
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_compile_options(test_kernels
        PRIVATE
            $<$<COMPILE_LANGUAGE:OBJCXX>:${QWEN4_OBJCXX_FLAGS}>
            $<$<COMPILE_LANGUAGE:CXX>:${QWEN4_COMMON_FLAGS}>
    )
    if(TARGET qwen4_engine)
        target_link_libraries(test_kernels PRIVATE qwen4_engine qwen4_runtime ${QWEN4_FRAMEWORKS})
    else()
        target_link_libraries(test_kernels PRIVATE qwen4_runtime ${QWEN4_FRAMEWORKS})
    endif()
endif()
