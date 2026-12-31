// Run provenance (src/rl/provenance.hpp): the run-time source digest equals the build-time one
// computed by src/rl/build_info.cmake; git_commit() counts untracked sources as dirty; a stale
// build is flagged.
#include "rl/provenance.hpp"

#include "harness.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

using namespace pm;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
    const fs::path d =
        fs::temp_directory_path() / ("pm_test_rl_provenance_" + std::to_string(::getpid())) / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

void write(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

std::string slurp(const fs::path& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int sh(const std::string& cmd) {
    return std::system((cmd + " >/dev/null 2>&1").c_str());
}

// The source digest the build script writes for root (the last quoted string of its output).
std::string script_digest(const fs::path& root) {
    const fs::path out = root.parent_path() / (root.filename().string() + "_build_info.cpp");
    const std::string cmd = std::string("'") + PM_CMAKE_COMMAND + "' -DPM_ROOT='" + root.string() +
                            "' -DPM_OUT='" + out.string() + "' -P '" + PM_BUILD_INFO_SCRIPT + "'";
    if (sh(cmd) != 0) return "script failed";
    const std::string text = slurp(out);
    const size_t e = text.rfind('"');
    const size_t b = e == std::string::npos ? e : text.rfind('"', e - 1);
    if (b == std::string::npos) return "no digest";
    return text.substr(b + 1, e - b - 1);
}

} // namespace

PM_TEST(rl_provenance_digest_matches_build_script) {
    const fs::path root = scratch("tree");
    write(root / "CMakeLists.txt", "project(x)\n");
    write(root / "src/a.cpp", "int a;\n");
    write(root / "src/sub/b.hpp", "#pragma once\n");
    write(root / "src/sub/z_last.txt", "z\n");
    write(root / "src/.hidden", "h\n");
    write(root / "configs/c.cfg", "k=2\n");
    write(root / "tests/t.cpp", "t\n");
    const std::string d0 = source_digest(root.string());
    CHECK_EQ(d0.size(), size_t{64});
    CHECK_EQ(script_digest(root), d0);
    // Editing a source changes the digest (in both implementations).
    write(root / "src/a.cpp", "int a = 1;\n");
    const std::string d1 = source_digest(root.string());
    CHECK(d1 != d0);
    CHECK_EQ(script_digest(root), d1);
    // tests/ is not part of the digest.
    write(root / "tests/t.cpp", "changed\n");
    CHECK_EQ(source_digest(root.string()), d1);
    // A tree without src/ has no digest.
    CHECK_EQ(source_digest(scratch("empty").string()), std::string("unknown"));
    // This binary carries a build-time record.
    CHECK_EQ(build_info().source_digest.size(), size_t{64});
    CHECK(!build_info().git_head.empty());
}

PM_TEST(rl_provenance_git_commit_counts_untracked_sources) {
    if (sh("git --version") != 0) {
        std::fprintf(stderr, "  skipped: git not available\n");
        return;
    }
    const fs::path repo = scratch("repo");
    const std::string git = "git -C '" + repo.string() + "' ";
    write(repo / "README", "r\n");
    write(repo / "src/a.cpp", "int a;\n");
    REQUIRE(sh(git + "init -q") == 0);
    REQUIRE(sh(git + "add README src/a.cpp") == 0);
    REQUIRE(sh(git + "-c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -qm init") ==
            0);
    const std::string head = git_commit(repo.string());
    CHECK_EQ(head.size(), size_t{40});
    // An untracked file under src/ makes the tree dirty: the commit does not contain it.
    write(repo / "src/new.cpp", "int b;\n");
    CHECK_EQ(git_commit(repo.string()), head + " (dirty)");
    fs::remove(repo / "src/new.cpp");
    for (const char* p : {"configs/x.cfg", "maps/m.txt", "tests/t.cpp", "CMakeLists.txt"}) {
        write(repo / p, "x\n");
        CHECK_EQ(git_commit(repo.string()), head + " (dirty)");
        fs::remove(repo / p);
    }
    // Untracked run outputs elsewhere do not.
    write(repo / "runs/r1/run.txt", "x\n");
    CHECK_EQ(git_commit(repo.string()), head);
    // A modified tracked file anywhere does.
    write(repo / "README", "changed\n");
    CHECK_EQ(git_commit(repo.string()), head + " (dirty)");
    // Not a repository.
    CHECK_EQ(git_commit(scratch("norepo").string()), std::string("unknown"));
}

PM_TEST(rl_provenance_flags_stale_build) {
    Provenance p;
    p.git_commit = "abc (dirty)";
    p.source_digest = std::string(64, '1');
    p.build_git_commit = "abc (dirty)";
    p.build_source_digest = std::string(64, '1');
    CHECK(p.build_matches_source());
    CHECK_EQ(p.summary(), std::string("abc (dirty) src=1111111111111111"));
    p.build_source_digest = std::string(64, '2');
    CHECK(!p.build_matches_source());
    CHECK(p.summary().find("STALE_BUILD(build src=2222222222222222)") != std::string::npos);
    std::ostringstream os;
    p.write(os);
    CHECK(os.str().find("build_matches_source=no\n") != std::string::npos);
    CHECK(os.str().find("source_digest=" + std::string(64, '1') + "\n") != std::string::npos);
}
