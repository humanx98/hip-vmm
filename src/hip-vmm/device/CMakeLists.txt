# find_file(HIP_LINKER_EXECUTABLE amdclang++ clang++.exe HINTS ${ROCM_PATH} PATH_SUFFIXES bin REQUIRED)
if(NOT HIP_HIPCC_EXECUTABLE)
    message(FATAL_ERROR "HIP_HIPCC_EXECUTABLE is not defined")
endif()
set(HIP_LINKER_EXECUTABLE ${HIP_HIPCC_EXECUTABLE})

# set(hip_arch
#     gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151  # Navi3
#     gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036  # Navi2
#     gfx1010 gfx1011 gfx1012 gfx1013  # Navi1
#     gfx900 gfx902 gfx904 gfx906 gfx908 gfx909 gfx90a gfx90c gfx940 gfx941 gfx942
#     CACHE STRING "AMD HIP architectures to build binaries for")
set(HIP_ARCH gfx1031 CACHE STRING "AMD HIP architectures to build binaries for")

set(hip_target_gpus)
foreach(arch ${HIP_ARCH})
    list(APPEND hip_target_gpus "--offload-arch=${arch}")
endforeach()
set(hip_device_compile_options
    -O3
    -std=c++17
    ${hip_target_gpus}
    -fgpu-rdc
    -ffast-math
    -parallel-jobs=15
    --genco
    -I ${CMAKE_CURRENT_SOURCE_DIR}
)

function(compile_hip_module output_list_var input_file)
    if(NOT input_file)
        message(FATAL_ERROR "compile_hip_module requires INPUT_FILE")
    endif()

    get_filename_component(hip_module_name "${input_file}" NAME_WE)
    set(output_file ${CMAKE_CURRENT_BINARY_DIR}/${hip_module_name}.hipfb)

    add_custom_command(
        OUTPUT  ${output_file}
        DEPENDS ${input_file}
        COMMAND ${HIP_HIPCC_EXECUTABLE} ${hip_device_compile_options} ${CMAKE_CURRENT_SOURCE_DIR}/${input_file} -o ${output_file}
        COMMENT "Compiling ${hip_module_name} for ${HIP_ARCH}"
    )

    set(output_files "${${output_list_var}}")
    list(APPEND output_files ${output_file})
    set(${output_list_var} "${output_files}" PARENT_SCOPE)
endfunction()

set(hip_compiled_modules)
compile_hip_module(hip_compiled_modules main.hip.cpp)

add_custom_target(hip-device DEPENDS ${hip_compiled_modules})
set_target_properties(hip-device PROPERTIES MODULES "${hip_compiled_modules}")
