# pm_rl: observation encoder, network, replay, the three learners (and, when present, trainer,
# evaluator and imitation). Requires LibTorch.
if(NOT PM_HAVE_TORCH)
  message(STATUS "pacman_rl: LibTorch not found; skipping pm_rl")
  return()
endif()

set(PM_RL_SOURCES obs.cpp net.cpp replay.cpp shaping.cpp learner.cpp provenance.cpp)
# Modules written separately; compiled in when their sources exist.
foreach(f trainer.cpp evaluate.cpp imitate.cpp oracle_imit.cpp imit_diag.cpp calibrate.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
    list(APPEND PM_RL_SOURCES ${f})
  endif()
endforeach()

# Build-time provenance (provenance.hpp): regenerated on every build; the file is rewritten only
# when the git state or the source digest changed (restat), so an unchanged tree rebuilds nothing.
set(PM_BUILD_INFO_CPP "${CMAKE_CURRENT_BINARY_DIR}/pm_build_info.cpp")
add_custom_target(pm_build_info_gen ALL
  COMMAND "${CMAKE_COMMAND}" "-DPM_ROOT=${PM_SOURCE_DIR}" "-DPM_OUT=${PM_BUILD_INFO_CPP}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/build_info.cmake"
  BYPRODUCTS "${PM_BUILD_INFO_CPP}"
  COMMENT "pm_rl: recording git state and source digest"
  VERBATIM)

add_library(pm_rl STATIC ${PM_RL_SOURCES} "${PM_BUILD_INFO_CPP}")
add_dependencies(pm_rl pm_build_info_gen)
target_include_directories(pm_rl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(pm_rl PUBLIC cxx_std_20)
target_compile_definitions(pm_rl PUBLIC PM_HAVE_TORCH=1)
separate_arguments(PM_TORCH_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(pm_rl PUBLIC ${PM_TORCH_CXX_FLAGS})
target_link_libraries(pm_rl PUBLIC pm_sim ${TORCH_LIBRARIES} PRIVATE pm_warnings)
if(TARGET pm_exact)
  target_link_libraries(pm_rl PUBLIC pm_exact)
endif()
set_target_properties(pm_rl PROPERTIES POSITION_INDEPENDENT_CODE ON)
