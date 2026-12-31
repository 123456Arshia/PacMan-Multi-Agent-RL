// pm_starts: generate and verify the frozen start-set files in maps/starts/ (ARCHITECTURE.md
// "Start sets", plan section 6.4).
//
//   pm_starts [--maps DIR] [--force]   generate the files (refuses to change an existing file
//                                       unless --force) and write maps/starts/SHA256SUMS
//   pm_starts [--maps DIR] --verify    check every file: map hash, k, 500 starts with ids 0..499,
//                                       protocol-R validity, byte-identical regeneration, the
//                                       research fingerprints of the validation sets, disjointness
//                                       of test and validation sets (slot-swapped twins included),
//                                       and SHA256SUMS
//   pm_starts --map FILE --stream NAME --out FILE [--k 2] [--count 500] [--purpose TEXT]
//             [--force | --verify]
//                                       one protocol-R start set for any map (used for maps/e3):
//                                       start i is the first accepted draw of
//                                       Stream(stream_key(NAME, 0, draw)), draw = 0, 1, ...;
//                                       refuses to change an existing file unless --force;
//                                       --verify checks the file is byte-identical to the
//                                       regenerated set and every start is protocol-R valid
#include "export_stage0_starts.hpp"

#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

using pm::Maze;
using pm::StartSet;
using pm::State;

constexpr int kCount = 500;

// sha256 of the start lines ("id pr pc g0r g0c ...\n", ids 0..499) computed by compiling the
// research code (heuristics/sim.cpp, sample_start with mt19937_64 seeded 0..499) on loops_a.
const char* kResearchLoopsAK2 = "35689eab7031ae715148fbfb51299a92cfd1be39e891b7bc8b19fba1e17b48b3";
const char* kResearchLoopsAK1 = "dc1245632a581ffb28555e9f47895688dfa271f1874e3ceda6898d83253c69fe";

struct Spec {
    std::string file;        // under maps/starts/
    std::string map;         // map name
    int k;                   // ghosts
    bool stage0;             // research exporter (else protocol R from a pm::Stream)
    std::string stream;      // pm::Stream purpose for protocol-R sets
    std::string exclude;     // file whose tuples (and slot-swapped twins) are rejected
    std::string fingerprint; // research fingerprint of the start lines (stage0 sets)
    std::string purpose;
};

std::vector<Spec> specs() {
    std::vector<Spec> s;
    s.push_back({"loops_a_val.txt", "loops_a", 2, true, "", "", kResearchLoopsAK2,
                 "validation: the stage0 starts (research heuristics/sim.cpp sample_start, "
                 "std::mt19937_64 seeded 0..499, k=2), exported by pm_starts"});
    s.push_back({"loops_a_k1_val.txt", "loops_a", 1, true, "", "", kResearchLoopsAK1,
                 "validation k=1 (sanity gate): research heuristics/sim.cpp sample_start, "
                 "std::mt19937_64 seeded 0..499, k=1, exported by pm_starts"});
    for (const char* m : {"loops_a", "loops_b", "vendored", "branch_a"}) {
        const std::string name = m;
        const bool excl = name == "loops_a";
        s.push_back(
            {name + "_test.txt", name, 2, false, "startset-" + name + "-test",
             excl ? "loops_a_val.txt" : "", "",
             "test: protocol R, stream startset-" + name + "-test seed 0 index draw, k=2" +
                 (excl ? ", tuples and slot-swapped twins of loops_a_val.txt rejected" : "")});
    }
    s.push_back({"loops_a_k1_test.txt", "loops_a", 1, false, "startset-loops_a-k1-test",
                 "loops_a_k1_val.txt", "",
                 "test k=1 (sanity gate): protocol R, stream startset-loops_a-k1-test seed 0 "
                 "index draw, tuples of loops_a_k1_val.txt rejected"});
    return s;
}

std::vector<int> key_of(const State& s) {
    std::vector<int> v{s.pac};
    for (int j = 0; j < s.k; j++)
        v.push_back(s.ghost[j]);
    return v;
}

std::vector<int> swapped_key(const State& s) {
    std::vector<int> v = key_of(s);
    if (s.k == 2) std::swap(v[1], v[2]);
    return v;
}

std::string start_lines(const std::string& text) {
    std::istringstream in(text);
    std::string line, out;
    while (std::getline(in, line))
        if (!line.empty() && line[0] != '#') out += line + "\n";
    return out;
}

struct Generator {
    std::string maps_dir;
    std::map<std::string, Maze> mazes;
    std::map<std::string, StartSet> built;

    const Maze& maze(const std::string& name) {
        auto it = mazes.find(name);
        if (it == mazes.end())
            it = mazes.emplace(name, Maze::load(maps_dir + "/" + name + ".txt")).first;
        return it->second;
    }

    const StartSet& build(const Spec& sp) {
        auto it = built.find(sp.file);
        if (it != built.end()) return it->second;
        const Maze& m = maze(sp.map);
        StartSet s;
        s.map_name = m.name();
        s.map_sha256 = m.file_sha256();
        s.k = sp.k;
        s.purpose = sp.purpose;
        if (sp.stage0) {
            const auto tuples = pm::stage0::export_stage0_starts(maps_dir, sp.map, sp.k, kCount);
            for (int i = 0; i < kCount; i++) {
                State st;
                st.k = sp.k;
                st.t = 0;
                st.pac = m.cell_of(tuples[i][0], tuples[i][1]);
                for (int j = 0; j < sp.k; j++)
                    st.ghost[j] = m.cell_of(tuples[i][2 + 2 * j], tuples[i][3 + 2 * j]);
                s.ids.push_back(i);
                s.starts.push_back(st);
            }
        } else {
            std::set<std::vector<int>> excluded;
            if (!sp.exclude.empty()) {
                for (const Spec& e : specs())
                    if (e.file == sp.exclude)
                        for (const State& st : build(e).starts) {
                            excluded.insert(key_of(st));
                            excluded.insert(swapped_key(st));
                        }
            }
            uint64_t draw = 0;
            while (static_cast<int>(s.starts.size()) < kCount) {
                pm::Stream rng(pm::stream_key(sp.stream, 0, draw++));
                const State st = pm::sample_start(m, sp.k, rng);
                if (excluded.count(key_of(st))) continue;
                s.ids.push_back(static_cast<int>(s.starts.size()));
                s.starts.push_back(st);
            }
        }
        return built.emplace(sp.file, s).first->second;
    }
};

int generate(const std::string& maps_dir, bool force) {
    Generator g{maps_dir, {}, {}};
    const std::string dir = maps_dir + "/starts";
    std::filesystem::create_directories(dir);
    std::string sums;
    int errors = 0;
    for (const Spec& sp : specs()) {
        const std::string path = dir + "/" + sp.file;
        const StartSet& s = g.build(sp);
        const std::string text = s.to_text(g.maze(sp.map));
        const std::string hash = pm::sha256_hex(text);
        std::string status = "written";
        if (std::filesystem::exists(path)) {
            const std::string old = pm::read_file(path);
            if (old == text) {
                status = "unchanged";
            } else if (!force) {
                std::fprintf(stderr,
                             "ERROR %s exists with different content (frozen); use --force\n",
                             path.c_str());
                errors++;
                continue;
            } else {
                status = "overwritten";
            }
        }
        if (status != "unchanged") s.save(path, g.maze(sp.map));
        sums += hash + "  " + sp.file + "\n";
        std::printf("%-22s %s %s\n", sp.file.c_str(), hash.c_str(), status.c_str());
    }
    if (errors) return 1;
    std::ofstream f(dir + "/SHA256SUMS", std::ios::binary);
    f << sums;
    f.close();
    if (!f) {
        std::fprintf(stderr, "ERROR cannot write SHA256SUMS\n");
        return 1;
    }
    return 0;
}

int verify(const std::string& maps_dir) {
    Generator g{maps_dir, {}, {}};
    const std::string dir = maps_dir + "/starts";
    int errors = 0;
    auto fail = [&](const std::string& file, const std::string& what) {
        std::fprintf(stderr, "FAIL %s: %s\n", file.c_str(), what.c_str());
        errors++;
    };
    std::map<std::string, StartSet> loaded;
    std::string sums;
    for (const Spec& sp : specs()) {
        const std::string path = dir + "/" + sp.file;
        const Maze& m = g.maze(sp.map);
        StartSet s;
        try {
            s = StartSet::load(path, m);
        } catch (const std::exception& e) {
            fail(sp.file, e.what());
            continue;
        }
        if (s.k != sp.k) fail(sp.file, "k differs");
        if (static_cast<int>(s.starts.size()) != kCount) fail(sp.file, "not 500 starts");
        for (size_t i = 0; i < s.ids.size(); i++)
            if (s.ids[i] != static_cast<int>(i)) {
                fail(sp.file, "ids are not 0..499 in order");
                break;
            }
        int invalid = 0;
        for (const State& st : s.starts)
            invalid += !pm::valid_start(m, st);
        if (invalid) fail(sp.file, std::to_string(invalid) + " starts violate dist >= 8");
        const std::string text = pm::read_file(path);
        if (text != g.build(sp).to_text(m)) fail(sp.file, "regenerated content differs");
        if (!sp.fingerprint.empty() && pm::sha256_hex(start_lines(text)) != sp.fingerprint)
            fail(sp.file, "research fingerprint differs");
        sums += s.file_sha256 + "  " + sp.file + "\n";
        loaded.emplace(sp.file, s);
        std::printf("%-22s map %-9s k=%d n=%zu sha256 %s%s\n", sp.file.c_str(), sp.map.c_str(), s.k,
                    s.starts.size(), s.file_sha256.c_str(),
                    sp.fingerprint.empty() ? "" : "  [research fingerprint ok]");
    }
    for (const Spec& sp : specs()) {
        if (sp.exclude.empty() || !loaded.count(sp.file) || !loaded.count(sp.exclude)) continue;
        std::set<std::vector<int>> ex;
        for (const State& st : loaded.at(sp.exclude).starts) {
            ex.insert(key_of(st));
            ex.insert(swapped_key(st));
        }
        int overlap = 0;
        for (const State& st : loaded.at(sp.file).starts)
            overlap += ex.count(key_of(st)) > 0;
        if (overlap)
            fail(sp.file, std::to_string(overlap) + " starts overlap " + sp.exclude);
        else
            std::printf("%-22s disjoint from %s (slot-swapped twins included)\n", sp.file.c_str(),
                        sp.exclude.c_str());
    }
    try {
        if (pm::read_file(dir + "/SHA256SUMS") != sums) fail("SHA256SUMS", "differs from files");
    } catch (const std::exception& e) {
        fail("SHA256SUMS", e.what());
    }
    if (errors) {
        std::fprintf(stderr, "pm_starts --verify: %d failure(s)\n", errors);
        return 1;
    }
    std::printf("pm_starts --verify: all %zu start-set files OK\n", specs().size());
    return 0;
}

struct CustomSpec {
    std::string map, stream, out, purpose;
    int k = 2;
    int count = kCount;
};

// One protocol-R start set for an arbitrary map file (no exclusion list).
int custom(const CustomSpec& c, bool force, bool do_verify) {
    const Maze m = Maze::load(c.map);
    if (c.k < 1 || c.k > pm::kMaxGhosts) throw std::runtime_error("k outside 1..4");
    if (c.count < 1) throw std::runtime_error("count must be >= 1");
    StartSet s;
    s.map_name = m.name();
    s.map_sha256 = m.file_sha256();
    s.k = c.k;
    s.purpose = c.purpose.empty() ? "protocol R, stream " + c.stream +
                                        " seed 0 index draw, k=" + std::to_string(c.k) + ", " +
                                        std::to_string(c.count) + " starts, pm_starts --map"
                                  : c.purpose;
    uint64_t draw = 0;
    while (static_cast<int>(s.starts.size()) < c.count) {
        pm::Stream rng(pm::stream_key(c.stream, 0, draw++));
        s.ids.push_back(static_cast<int>(s.starts.size()));
        s.starts.push_back(pm::sample_start(m, c.k, rng));
    }
    const std::string text = s.to_text(m);
    if (do_verify) {
        const StartSet l = StartSet::load(c.out, m);
        int invalid = 0;
        for (const State& st : l.starts)
            invalid += !pm::valid_start(m, st);
        if (pm::read_file(c.out) != text || invalid) {
            std::fprintf(stderr, "FAIL %s: %s\n", c.out.c_str(),
                         invalid ? "invalid starts" : "regenerated content differs");
            return 1;
        }
        std::printf("%s map %s k=%d n=%zu sha256 %s OK\n", c.out.c_str(), m.name().c_str(), l.k,
                    l.starts.size(), l.file_sha256.c_str());
        return 0;
    }
    std::string status = "written";
    if (std::filesystem::exists(c.out)) {
        if (pm::read_file(c.out) == text) {
            status = "unchanged";
        } else if (!force) {
            std::fprintf(stderr, "ERROR %s exists with different content; use --force\n",
                         c.out.c_str());
            return 1;
        } else {
            status = "overwritten";
        }
    }
    const std::string hash = status == "unchanged" ? pm::sha256_hex(text) : s.save(c.out, m);
    std::printf("%s %s %s\n", c.out.c_str(), hash.c_str(), status.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string maps_dir = std::string(PM_SOURCE_DIR) + "/maps";
    bool do_verify = false, force = false;
    CustomSpec cs;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has_value = i + 1 < argc;
        if (a == "--verify")
            do_verify = true;
        else if (a == "--force")
            force = true;
        else if (a == "--maps" && has_value)
            maps_dir = argv[++i];
        else if (a == "--map" && has_value)
            cs.map = argv[++i];
        else if (a == "--stream" && has_value)
            cs.stream = argv[++i];
        else if (a == "--out" && has_value)
            cs.out = argv[++i];
        else if (a == "--purpose" && has_value)
            cs.purpose = argv[++i];
        else if (a == "--k" && has_value)
            cs.k = std::atoi(argv[++i]);
        else if (a == "--count" && has_value)
            cs.count = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: pm_starts [--maps DIR] [--force | --verify]\n"
                                 "       pm_starts --map FILE --stream NAME --out FILE [--k 2] "
                                 "[--count 500] [--purpose TEXT] [--force | --verify]\n");
            return 2;
        }
    }
    try {
        if (!cs.map.empty() || !cs.stream.empty() || !cs.out.empty()) {
            if (cs.map.empty() || cs.stream.empty() || cs.out.empty()) {
                std::fprintf(stderr, "pm_starts: --map, --stream and --out go together\n");
                return 2;
            }
            return custom(cs, force, do_verify);
        }
        return do_verify ? verify(maps_dir) : generate(maps_dir, force);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pm_starts: %s\n", e.what());
        return 1;
    }
}
