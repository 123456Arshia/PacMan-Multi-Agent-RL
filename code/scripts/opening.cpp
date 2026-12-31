// Run from the code/ directory on the case-study map.
#include "exact/sim_table.hpp"
#include "exact/p5.hpp"
#include <iostream>
int main() {
    const auto m = pm::Maze::load("maps/controls/test/controls_maze_b_s8201.txt");
    auto w = pm::ForcedTable::build(m);
    auto options = pm::p5_support_table(m, w);
    auto table = pm::SimTable::build(m, pm::EvaderSet::P5, &options);
    pm::State s{};
    s.k = 2;
    s.pac = m.cell_of(17, 16);
    s.ghost[0] = m.cell_of(7, 26);
    s.ghost[1] = m.cell_of(13, 27);
    auto mask = pm::p5_support(m, w, s);
    auto result = pm::sim_joint_eval(m, table, s, mask);
    std::cout << "P5 mask " << int(mask) << ", T " << result.T << "\n";
    for (int j = 0; j < 16; ++j)
        if (result.legal & (1 << j))
            std::cout << "slot " << j << " cost " << result.worst[j] + 1
                      << " regret " << result.regret(j) << "\n";
}
