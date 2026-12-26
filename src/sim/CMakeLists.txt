# pm_sim: maze, rules, RNG streams, start sets, scripted Pac-Man, ghost heuristics, traces.
# No LibTorch.
add_library(pm_sim STATIC
  rng.cpp
  sha256.cpp
  maze.cpp
  game.cpp
  startset.cpp
  pacman.cpp
  heuristics.cpp
  trace.cpp
)
target_include_directories(pm_sim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(pm_sim PUBLIC cxx_std_20)
target_link_libraries(pm_sim PRIVATE pm_warnings)
set_target_properties(pm_sim PROPERTIES POSITION_INDEPENDENT_CODE ON)
