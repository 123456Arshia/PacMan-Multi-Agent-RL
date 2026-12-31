#include "opponents.hpp"

#include "p5.hpp"

#include <stdexcept>

namespace pm {

PacmanSpec parse_pacman_spec(const std::string& spec) {
    PacmanSpec ps;
    if (spec == "P1" || spec == "P2" || spec == "P3" || spec == "P5") {
        ps.base = spec;
        return ps;
    }
    const std::string prefix = "P5eta:";
    if (spec.rfind(prefix, 0) == 0) {
        const std::string text = spec.substr(prefix.size());
        size_t used = 0;
        double eta = -1;
        try {
            eta = std::stod(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != text.size() || !(eta >= 0.0 && eta <= 1.0))
            throw std::invalid_argument("bad eta in Pac-Man spec: " + spec);
        ps.base = "P5";
        ps.eta = eta;
        return ps;
    }
    throw std::invalid_argument("unknown Pac-Man spec: " + spec + " (P1|P2|P3|P5|P5eta:<eta>)");
}

std::unique_ptr<PacmanPolicy> make_pacman(const std::string& spec, const Maze& m,
                                          const std::string& golden_dir) {
    const PacmanSpec ps = parse_pacman_spec(spec);
    std::shared_ptr<const ForcedTable> table;
    if (ps.needs_table())
        table = load_or_build_forced_table(m, forced_table_golden_path(golden_dir, m), false);
    return make_pacman(spec, m, std::move(table));
}

std::unique_ptr<PacmanPolicy> make_pacman(const std::string& spec, const Maze& m,
                                          std::shared_ptr<const ForcedTable> table) {
    const PacmanSpec ps = parse_pacman_spec(spec);
    if (!ps.needs_table()) return make_scripted_pacman(ps.base);
    if (!table) throw std::invalid_argument("make_pacman: " + spec + " needs the P5 table");
    if (table->n() != m.n() || table->map_sha256() != m.file_sha256())
        throw std::invalid_argument("make_pacman: P5 table built for another map");
    return std::make_unique<P5Policy>(std::move(table), ps.eta);
}

PacmanModel make_pacman_model(const std::string& spec, const Maze& m,
                              std::shared_ptr<const ForcedTable> table) {
    const PacmanSpec ps = parse_pacman_spec(spec);
    PacmanModel pm_model;
    pm_model.name = spec;
    if (ps.base == "P1") {
        pm_model.support = [&m](const State& s) { return pac_legal(m, s.pac); };
    } else if (ps.base == "P2" || ps.base == "P3") {
        const PacRule rule = ps.base == "P2" ? PacRule::P2 : PacRule::P3;
        pm_model.support = [&m, rule](const State& s) { return pacman_support(rule, m, s); };
    } else {
        if (!table) throw std::invalid_argument("make_pacman_model: " + spec + " needs the table");
        if (table->n() != m.n() || table->map_sha256() != m.file_sha256())
            throw std::invalid_argument("make_pacman_model: P5 table built for another map");
        pm_model.eta = ps.eta;
        pm_model.support = [&m, table](const State& s) { return p5_support(m, *table, s); };
    }
    return pm_model;
}

} // namespace pm
