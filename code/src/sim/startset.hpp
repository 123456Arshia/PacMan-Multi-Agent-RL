// Start-set files (ARCHITECTURE.md "Start sets").
//
//   # map <name> sha256 <hex>
//   # k <k>
//   # purpose <free text>
//   <id> <pr> <pc> <g0r> <g0c> [<g1r> <g1c> ...]
//
// Further '#' lines are allowed and ignored on load. Coordinates are (row, col).
#pragma once

#include "game.hpp"
#include "maze.hpp"

#include <string>
#include <vector>

namespace pm {

struct StartSet {
    std::string map_name;
    std::string map_sha256;
    int k = 0;
    std::string purpose;
    std::vector<int> ids;      // ids[i] is the id written for starts[i]
    std::vector<State> starts; // t = 0
    std::string file_sha256;   // filled by load(); empty for an unsaved set

    // Parses the file and converts to cell ids of `m`. Throws std::runtime_error if the map hash
    // or name differs from `m`, if k is inconsistent, or if a cell is not in the component.
    static StartSet load(const std::string& path, const Maze& m);
    // Canonical text of the set (exactly what save() writes).
    std::string to_text(const Maze& m) const;
    // Writes to_text() to path; returns its sha256.
    std::string save(const std::string& path, const Maze& m) const;
};

} // namespace pm
