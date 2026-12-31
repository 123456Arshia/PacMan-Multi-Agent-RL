# One test executable per module, built from the globbed test_<module>_*.cpp files.
# Tests find data through PM_SOURCE_DIR (the repository root).

set(PM_TEST_MAIN "${CMAKE_CURRENT_BINARY_DIR}/pm_test_main.cpp")
file(CONFIGURE OUTPUT "${PM_TEST_MAIN}"
     CONTENT "#define PM_TEST_MAIN\n#include \"harness.hpp\"\n")

function(pm_add_test_module module lib)
  file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_${module}_*.cpp")
  if(NOT sources)
    return()
  endif()
  if(NOT TARGET ${lib})
    message(STATUS "pacman_rl: ${lib} not built; skipping pm_test_${module}")
    return()
  endif()
  set(exe pm_test_${module})
  add_executable(${exe} ${sources} "${PM_TEST_MAIN}")
  target_include_directories(${exe} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_definitions(${exe} PRIVATE PM_SOURCE_DIR="${PM_SOURCE_DIR}")
  target_link_libraries(${exe} PRIVATE ${lib} pm_warnings)
  add_test(NAME ${exe} COMMAND ${exe})
  set_tests_properties(${exe} PROPERTIES TIMEOUT 1800)
endfunction()

pm_add_test_module(sim pm_sim)
pm_add_test_module(exact pm_exact)
pm_add_test_module(rl pm_rl)

# The provenance test runs src/rl/build_info.cmake on a scratch tree and compares its digest with
# pm::source_digest().
if(TARGET pm_test_rl)
  target_compile_definitions(pm_test_rl PRIVATE
    PM_CMAKE_COMMAND="${CMAKE_COMMAND}"
    PM_BUILD_INFO_SCRIPT="${PROJECT_SOURCE_DIR}/src/rl/build_info.cmake")
endif()
