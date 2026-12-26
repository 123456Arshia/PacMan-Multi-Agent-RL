# pm_exact: order-(b) forced-time table and P5, exact policy evaluation, R-opt, discounted
# optimum (k = 2). OpenMP, no LibTorch.
add_library(pm_exact STATIC
  forced_table.cpp
  p5.cpp
  opponents.cpp
  exact.cpp
  sim_table.cpp
  oracle_data.cpp
)
target_include_directories(pm_exact PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(pm_exact PUBLIC cxx_std_20)
target_link_libraries(pm_exact PUBLIC pm_sim PRIVATE pm_warnings)
if(PM_HAVE_OPENMP)
  target_link_libraries(pm_exact PUBLIC OpenMP::OpenMP_CXX)
endif()
set_target_properties(pm_exact PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The vendored-size reproductions (test_exact_slow.cpp) run in the same test executable but only
# when PM_RUN_SLOW=1; this CTest entry sets it and carries the label 'slow'
# (ctest -L slow / ctest -LE slow).
add_test(NAME pm_test_exact_slow COMMAND pm_test_exact slow_)
set_tests_properties(pm_test_exact_slow PROPERTIES
  LABELS slow ENVIRONMENT PM_RUN_SLOW=1 TIMEOUT 3600)
