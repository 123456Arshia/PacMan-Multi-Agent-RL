# Executables. Each target is added only when the libraries it needs exist; other modules append
# their own executables here.

# pm_starts: generate and verify the frozen start-set files in maps/starts/.
# export_stage0_starts.cpp is the only source under src/ allowed to use std::mt19937_64 and
# std::uniform_int_distribution (it reproduces the research starts verbatim).
add_executable(pm_starts pm_starts.cpp export_stage0_starts.cpp)
target_link_libraries(pm_starts PRIVATE pm_sim pm_warnings)
target_compile_definitions(pm_starts PRIVATE PM_SOURCE_DIR="${PM_SOURCE_DIR}")
add_test(NAME pm_starts_verify COMMAND pm_starts --verify)

# pm_ptable, pm_exact, pm_baselines: the exact module's executables (need pm_exact). The library
# is also called pm_exact, so that executable's target is pm_exact_app (OUTPUT_NAME pm_exact).
if(TARGET pm_exact)
  add_executable(pm_ptable pm_ptable.cpp)
  add_executable(pm_exact_app pm_exact.cpp)
  set_target_properties(pm_exact_app PROPERTIES OUTPUT_NAME pm_exact)
  add_executable(pm_baselines pm_baselines.cpp)
  # pm_mapcheck: graph statistics and the k = 2 feasibility filter of generated maps (maps/e3).
  add_executable(pm_mapcheck pm_mapcheck.cpp)
  # pm_oracle: simultaneous-game tables, oracle statistics, labelled state sets (results/imit).
  add_executable(pm_oracle pm_oracle.cpp)
  foreach(exe pm_ptable pm_exact_app pm_baselines pm_mapcheck pm_oracle)
    target_link_libraries(${exe} PRIVATE pm_exact pm_sim pm_warnings)
    target_compile_definitions(${exe} PRIVATE PM_SOURCE_DIR="${PM_SOURCE_DIR}")
  endforeach()
  if(PM_HAVE_OPENMP)
    target_link_libraries(pm_baselines PRIVATE OpenMP::OpenMP_CXX)
  endif()
  add_test(NAME pm_ptable_verify_loops_a COMMAND pm_ptable --map loops_a --verify)
  add_test(NAME pm_mapcheck_loops_a COMMAND pm_mapcheck --map loops_a)
  # loops_a: every protocol-R start forced, max forced time 55 (configs/p5_loops_a.txt).
  set_tests_properties(pm_mapcheck_loops_a PROPERTIES PASS_REGULAR_EXPRESSION
    "loops_a\t[^\t]*\t144\t[^\n]*\t2282148\t2282148\t1\\.000000\t[^\n]*\t55\t55\t[^\n]*\t1\t-")
endif()

# pm_train, pm_eval, pm_imitate: training, evaluation and gate G2 (need pm_rl, i.e. LibTorch).
if(TARGET pm_rl)
  # pm_imit: oracle imitation on many maps (results/imit; additive, see rl/oracle_imit.hpp).
  foreach(exe pm_train pm_eval pm_imitate pm_imit)
    add_executable(${exe} ${exe}.cpp)
    target_link_libraries(${exe} PRIVATE pm_rl pm_warnings)
    target_compile_definitions(${exe} PRIVATE PM_SOURCE_DIR="${PM_SOURCE_DIR}")
  endforeach()
endif()
