cmake_minimum_required(VERSION 3.22.1)
project(hip-vmm LANGUAGES C CXX VERSION 0.0.1)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 23)

include(FetchContent)

add_subdirectory(src/hip-vmm)
