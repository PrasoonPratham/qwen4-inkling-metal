add_executable(test_kernels
    test_kernels.mm
)

target_compile_options(test_kernels
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${INKLING_COMMON_FLAGS}>
        $<$<COMPILE_LANGUAGE:OBJCXX>:${INKLING_OBJCXX_FLAGS}>
)

target_link_libraries(test_kernels
    PRIVATE
        inkling_metal
        inkling_runtime
        ${INKLING_FRAMEWORKS}
)

add_executable(test_runtime
    test_runtime.cpp
)

target_compile_options(test_runtime
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${INKLING_COMMON_FLAGS}>
)

target_link_libraries(test_runtime
    PRIVATE
        inkling_runtime
)
