cmake_minimum_required(VERSION 3.22)
project(pacman_rl LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

enable_testing()

# Repository root, used by tests and apps to find maps/ and data files.
set(PM_SOURCE_DIR "${PROJECT_SOURCE_DIR}")

# Warnings for project targets: target_link_libraries(<t> PRIVATE pm_warnings).
add_library(pm_warnings INTERFACE)
target_compile_options(pm_warnings INTERFACE -Wall -Wextra)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  set(PM_HAVE_OPENMP ON)
else()
  set(PM_HAVE_OPENMP OFF)
  message(STATUS "pacman_rl: OpenMP not found")
endif()

# LibTorch via CMAKE_PREFIX_PATH (/opt/libtorch in the cloud environment). Targets that need it are
# skipped when it is missing.
find_package(Torch QUIET)
if(Torch_FOUND)
  set(PM_HAVE_TORCH ON)
  message(STATUS "pacman_rl: LibTorch found (${TORCH_INSTALL_PREFIX})")
else()
  set(PM_HAVE_TORCH OFF)
  message(STATUS "pacman_rl: LibTorch not found; LibTorch targets are skipped")
endif()

add_subdirectory(src/sim)
foreach(dir src/exact src/rl src/app tests)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt")
    add_subdirectory(${dir})
  endif()
endforeach()
