#include "startset.hpp"

#include "sha256.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pm {

StartSet StartSet::load(const std::string& path, const Maze& m) {
    const std::string text = read_file(path);
    StartSet s;
    s.file_sha256 = sha256_hex(text);
    std::istringstream in(text);
    std::string line;
    bool have_map = false, have_k = false;
    int lineno = 0;
    auto fail = [&](const std::string& what) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": " + what);
    };
    while (std::getline(in, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '#') {
            std::istringstream ls(line.substr(1));
            std::string key;
            ls >> key;
            if (key == "map") {
                std::string word;
                ls >> s.map_name >> word >> s.map_sha256;
                if (word != "sha256" || s.map_sha256.size() != 64) fail("bad map line");
                have_map = true;
            } else if (key == "k") {
                if (have_k) fail("duplicate '# k' header");
                std::string extra;
                if (!(ls >> s.k) || (ls >> extra)) fail("bad k line");
                if (s.k < 1 || s.k > kMaxGhosts) fail("k out of range");
                have_k = true;
            } else if (key == "purpose") {
                std::string rest;
                std::getline(ls, rest);
                const size_t b = rest.find_first_not_of(' ');
                s.purpose = b == std::string::npos ? "" : rest.substr(b);
            }
            continue;
        }
        if (!have_map || !have_k) fail("start line before '# map' and '# k' headers");
        std::istringstream ls(line);
        int id = 0;
        if (!(ls >> id)) fail("bad id");
        State st;
        st.k = s.k;
        st.t = 0;
        int r = 0, c = 0;
        if (!(ls >> r >> c)) fail("bad Pac-Man cell");
        st.pac = m.cell_of(r, c);
        if (st.pac < 0) fail("Pac-Man cell not in the maze component");
        for (int j = 0; j < s.k; j++) {
            if (!(ls >> r >> c)) fail("bad ghost cell");
            st.ghost[j] = m.cell_of(r, c);
            if (st.ghost[j] < 0) fail("ghost cell not in the maze component");
        }
        std::string extra;
        if (ls >> extra) fail("trailing tokens");
        s.ids.push_back(id);
        s.starts.push_back(st);
    }
    if (!have_map || !have_k) throw std::runtime_error(path + ": missing '# map' or '# k' header");
    if (s.map_name != m.name())
        throw std::runtime_error(path + ": map name " + s.map_name + " != " + m.name());
    if (s.map_sha256 != m.file_sha256())
        throw std::runtime_error(path + ": map sha256 differs from " + m.name());
    return s;
}

std::string StartSet::to_text(const Maze& m) const {
    if (k < 1 || k > kMaxGhosts) throw std::logic_error("StartSet: k out of range");
    if (ids.size() != starts.size()) throw std::logic_error("StartSet: ids/starts size mismatch");
    std::ostringstream o;
    o << "# map " << map_name << " sha256 " << map_sha256 << "\n";
    o << "# k " << k << "\n";
    o << "# purpose " << purpose << "\n";
    for (size_t i = 0; i < starts.size(); i++) {
        const State& st = starts[i];
        if (st.k != k) throw std::logic_error("StartSet: state k differs from set k");
        o << ids[i] << ' ' << m.row(st.pac) << ' ' << m.col(st.pac);
        for (int j = 0; j < k; j++)
            o << ' ' << m.row(st.ghost[j]) << ' ' << m.col(st.ghost[j]);
        o << '\n';
    }
    return o.str();
}

std::string StartSet::save(const std::string& path, const Maze& m) const {
    const std::string text = to_text(m);
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << text;
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
    return sha256_hex(text);
}

} // namespace pm
