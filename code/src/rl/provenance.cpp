#include "provenance.hpp"

#include "sim/sha256.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <system_error>
#include <vector>

namespace pm {

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool run(const std::string& cmd, std::string& out) {
    out.clear();
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return false;
    char buf[256];
    while (std::fgets(buf, sizeof buf, p))
        out += buf;
    return pclose(p) == 0;
}

} // namespace

std::string git_commit(const std::string& root) {
    const std::string dir = root.empty() ? "." : root;
    const std::string git = "git -C '" + dir + "' ";
    std::string head, tracked, untracked;
    if (!run(git + "rev-parse HEAD 2>/dev/null", head)) return "unknown";
    head = trim(head);
    if (head.empty()) return "unknown";
    // Tracked changes anywhere, and untracked files in the code and data directories (build and
    // run output directories elsewhere do not count).
    const bool ok1 = run(git + "status --porcelain --untracked-files=no 2>/dev/null", tracked);
    const bool ok2 = run(git + "status --porcelain --untracked-files=all -- src tests configs maps "
                               "CMakeLists.txt 2>/dev/null",
                         untracked);
    if (!ok1 || !ok2 || !trim(tracked).empty() || !trim(untracked).empty()) head += " (dirty)";
    return head;
}

std::string source_digest(const std::string& root) {
    const fs::path r = root.empty() ? fs::path(".") : fs::path(root);
    std::error_code ec;
    if (!fs::is_directory(r / "src", ec)) return "unknown";
    std::vector<std::string> files;
    for (const char* sub : {"src", "configs"}) {
        if (!fs::is_directory(r / sub, ec)) continue;
        for (auto it = fs::recursive_directory_iterator(r / sub, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (it->is_regular_file(ec)) files.push_back(it->path().lexically_relative(r).string());
        }
    }
    if (fs::is_regular_file(r / "CMakeLists.txt", ec)) files.push_back("CMakeLists.txt");
    std::sort(files.begin(), files.end());
    std::string acc;
    for (const std::string& f : files)
        acc += f + " " + sha256_file((r / f).string()) + "\n";
    return sha256_hex(acc);
}

std::string Provenance::summary() const {
    std::string s = git_commit + " src=" + source_digest.substr(0, 16);
    if (!build_matches_source())
        s += " STALE_BUILD(build src=" + build_source_digest.substr(0, 16) + ")";
    return s;
}

void Provenance::write(std::ostream& os) const {
    os << "git_commit=" << git_commit << "\n";
    os << "source_digest=" << source_digest << "\n";
    os << "build_git_commit=" << build_git_commit << "\n";
    os << "build_source_digest=" << build_source_digest << "\n";
    os << "build_matches_source=" << (build_matches_source() ? "yes" : "no") << "\n";
}

Provenance provenance(const std::string& root) {
    Provenance p;
    p.git_commit = git_commit(root);
    p.source_digest = source_digest(root);
    const BuildInfo& b = build_info();
    p.build_git_commit = b.git_head + (b.dirty ? " (dirty)" : "");
    p.build_source_digest = b.source_digest;
    return p;
}

} // namespace pm
