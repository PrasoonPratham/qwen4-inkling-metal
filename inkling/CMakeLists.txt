cmake_minimum_required(VERSION 3.25)

project(inkling_m4max VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Apple M4 Max target, strict IEEE 754 NaN/Inf safety (never -ffast-math)
set(INKLING_COMMON_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wno-unused-parameter
    -fno-fast-math
)

if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    list(APPEND INKLING_COMMON_FLAGS -O3 -mcpu=apple-m4)
endif()

set(INKLING_OBJCXX_FLAGS
    ${INKLING_COMMON_FLAGS}
    -fobjc-arc
)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)

set(INKLING_FRAMEWORKS
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    ${ACCELERATE_FRAMEWORK}
)

# Core C++20 runtime (config, zero-copy mmap safetensors+GGUF loader, BPE tokenizer)
add_library(inkling_runtime STATIC
    src/loader.cpp
    src/tokenizer.cpp
)

target_include_directories(inkling_runtime
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(inkling_runtime
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${INKLING_COMMON_FLAGS}>
)

target_compile_definitions(inkling_runtime
    PUBLIC
        INKLING_DEFAULT_SHADERS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders"
)

target_link_libraries(inkling_runtime
    PUBLIC
        ${ACCELERATE_FRAMEWORK}
)

# Metal backend library (incrementally picks up Metal sources as they land)
set(INKLING_METAL_SOURCES "")
foreach(_src
    src/metal_ctx.mm
    src/kv_cache.mm
    src/dspark.mm
    src/engine.mm
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        list(APPEND INKLING_METAL_SOURCES "${_src}")
    endif()
endforeach()

if(INKLING_METAL_SOURCES)
    add_library(inkling_metal STATIC ${INKLING_METAL_SOURCES})

    target_include_directories(inkling_metal
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    target_compile_options(inkling_metal
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${INKLING_COMMON_FLAGS}>
            $<$<COMPILE_LANGUAGE:OBJCXX>:${INKLING_OBJCXX_FLAGS}>
    )

    target_link_libraries(inkling_metal
        PUBLIC
            inkling_runtime
            ${INKLING_FRAMEWORKS}
    )
endif()

# Main CLI binary (built once engine.mm + main.cpp exist)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine.mm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(inkling
        src/main.cpp
    )

    target_compile_options(inkling
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:${INKLING_COMMON_FLAGS}>
    )

    target_link_libraries(inkling
        PRIVATE
            inkling_metal
            inkling_runtime
            ${INKLING_FRAMEWORKS}
    )
endif()

# Unit / numerical / benchmark tests owned by inkling-verifier
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
endif()
