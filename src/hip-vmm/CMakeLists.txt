if(NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "$ENV{HIP_PATH}" CACHE STRING "Default ROCM installation directory.")
    list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
else()
    list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
endif()

find_package(hip REQUIRED)
message(STATUS "Found HIP in ${HIP_HIPCC_EXECUTABLE}")
if (NOT HIP_HIPCC_EXECUTABLE)
    message(FATAL_ERROR "Couldn't find hipcc. HIP is disabled")
endif()

add_subdirectory(device)
get_target_property(hip_device_modules hip-device MODULES)

set(copied_files)
foreach(file IN LISTS hip_device_modules)
    get_filename_component(file_name ${file} NAME)
    set(output_file ${CMAKE_CURRENT_BINARY_DIR}/${file_name})
    add_custom_command(
        OUTPUT ${output_file}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${file} ${output_file}
        DEPENDS ${file}
    )

    list(APPEND copied_files ${output_file})
endforeach()

add_custom_target(hip-vmm-copy DEPENDS ${copied_files})
add_dependencies(hip-vmm-copy hip-device)


FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_SHALLOW TRUE
    GIT_PROGRESS TRUE
)
FetchContent_MakeAvailable(stb)

set(HEADERS
)
set(SOURCES
    main.cpp
)

add_executable(hip-vmm ${HEADERS} ${SOURCES})
target_include_directories(hip-vmm PRIVATE ${stb_SOURCE_DIR})
target_compile_definitions(hip-vmm PRIVATE HIP_VMM_REPOSITORY_ROOT="${PROJECT_SOURCE_DIR}")
target_link_libraries(hip-vmm hip::host)
add_dependencies(hip-vmm hip-device hip-vmm-copy)
