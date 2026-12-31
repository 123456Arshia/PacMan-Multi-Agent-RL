#include "trace.hpp"

#include "sha256.hpp"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace pm {

namespace {

template <class T> std::string num(T v) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    if (r.ec != std::errc()) throw std::runtime_error("trace: number formatting failed");
    return std::string(buf, r.ptr);
}

template <class T> T parse_num(const std::string& s, const char* what) {
    T v{};
    auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size())
        throw std::runtime_error(std::string("trace: bad ") + what + ": '" + s + "'");
    return v;
}

std::string value_or_dash(const std::string& s) {
    return s.empty() ? "-" : s;
}

std::string rc(const Maze& m, int cell) {
    return std::to_string(m.row(cell)) + "," + std::to_string(m.col(cell));
}

int parse_rc(const Maze& m, const std::string& tok) {
    const size_t comma = tok.find(',');
    if (comma == std::string::npos) throw std::runtime_error("trace: bad cell '" + tok + "'");
    const int r = parse_num<int>(tok.substr(0, comma), "row");
    const int c = parse_num<int>(tok.substr(comma + 1), "col");
    const int cell = m.cell_of(r, c);
    if (cell < 0) throw std::runtime_error("trace: cell not in the maze: " + tok);
    return cell;
}

std::vector<std::string> tokens(const std::string& s) {
    std::istringstream in(s);
    std::vector<std::string> out;
    std::string t;
    while (in >> t)
        out.push_back(t);
    return out;
}

const char* type_name(CaptureType t) {
    switch (t) {
    case CaptureType::SameCell:
        return "same";
    case CaptureType::Swap:
        return "swap";
    default:
        return "none";
    }
}

} // namespace

std::string trace_to_text(const Maze& m, const Trace& tr) {
    std::ostringstream o;
    o << "# format " << tr.format << "\n";
    o << "# run_id " << value_or_dash(tr.run_id) << "\n";
    o << "# policy " << value_or_dash(tr.policy) << "\n";
    o << "# checkpoint " << value_or_dash(tr.checkpoint) << "\n";
    o << "# map " << value_or_dash(tr.map) << "\n";
    o << "# map_sha256 " << value_or_dash(tr.map_sha256) << "\n";
    o << "# p5_hash " << value_or_dash(tr.p5_hash) << "\n";
    o << "# k " << tr.k << "\n";
    o << "# H " << tr.H << "\n";
    o << "# start_id " << tr.start_id << "\n";
    o << "# start " << m.row(tr.start.pac) << ' ' << m.col(tr.start.pac);
    for (int j = 0; j < tr.k; j++)
        o << ' ' << m.row(tr.start.ghost[j]) << ' ' << m.col(tr.start.ghost[j]);
    o << "\n";
    o << "# eval_eps " << num(tr.eval_eps) << "\n";
    char key[32];
    std::snprintf(key, sizeof key, "%016llx", static_cast<unsigned long long>(tr.rng_key));
    o << "# rng_key " << key << "\n";
    for (const TraceStep& st : tr.steps) {
        o << st.s.t << ' ' << rc(m, st.s.pac);
        for (int j = 0; j < tr.k; j++)
            o << ' ' << rc(m, st.s.ghost[j]);
        o << " | " << st.a_pac;
        for (int j = 0; j < tr.k; j++)
            o << ' ' << st.a_ghost[j];
        o << " |";
        for (int j = 0; j < tr.k; j++)
            o << ' ' << int(st.mask_ghost[j]);
        o << " |";
        for (float q : st.q)
            o << ' ' << num(q);
        o << " | " << num(st.reward) << ' ' << num(st.shaping) << "\n";
    }
    o << "# end reason " << (tr.end == EndReason::Captured ? "captured" : "timeout") << " step "
      << tr.end_step << " type " << type_name(tr.end_type) << "\n";
    return o.str();
}

void write_trace(const std::string& path, const Maze& m, const Trace& tr) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << trace_to_text(m, tr);
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

Trace trace_from_text(const std::string& text, const Maze& m) {
    Trace tr;
    std::istringstream in(text);
    std::string line;
    bool have_end = false, have_k = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (have_end) throw std::runtime_error("trace: content after the end line");
        if (line[0] == '#') {
            std::string rest = line.substr(1);
            if (!rest.empty() && rest[0] == ' ') rest.erase(0, 1);
            const size_t sp = rest.find(' ');
            const std::string key = rest.substr(0, sp);
            const std::string val = sp == std::string::npos ? "" : rest.substr(sp + 1);
            if (key == "format")
                tr.format = parse_num<int>(val, "format");
            else if (key == "run_id")
                tr.run_id = val;
            else if (key == "policy")
                tr.policy = val;
            else if (key == "checkpoint")
                tr.checkpoint = val;
            else if (key == "map")
                tr.map = val;
            else if (key == "map_sha256")
                tr.map_sha256 = val;
            else if (key == "p5_hash")
                tr.p5_hash = val;
            else if (key == "k") {
                tr.k = parse_num<int>(val, "k");
                if (tr.k < 1 || tr.k > kMaxGhosts) throw std::runtime_error("trace: bad k");
                have_k = true;
            } else if (key == "H")
                tr.H = parse_num<int>(val, "H");
            else if (key == "start_id")
                tr.start_id = parse_num<int>(val, "start_id");
            else if (key == "start") {
                if (!have_k) throw std::runtime_error("trace: start before k");
                const auto t = tokens(val);
                if (static_cast<int>(t.size()) != 2 + 2 * tr.k)
                    throw std::runtime_error("trace: bad start tuple");
                auto cell = [&](int i) {
                    const int c = m.cell_of(parse_num<int>(t[2 * i], "row"),
                                            parse_num<int>(t[2 * i + 1], "col"));
                    if (c < 0) throw std::runtime_error("trace: start cell not in the maze");
                    return c;
                };
                tr.start.k = tr.k;
                tr.start.t = 0;
                tr.start.pac = cell(0);
                for (int j = 0; j < tr.k; j++)
                    tr.start.ghost[j] = cell(1 + j);
            } else if (key == "eval_eps")
                tr.eval_eps = parse_num<double>(val, "eval_eps");
            else if (key == "rng_key") {
                uint64_t v = 0;
                auto r = std::from_chars(val.data(), val.data() + val.size(), v, 16);
                if (r.ec != std::errc() || r.ptr != val.data() + val.size())
                    throw std::runtime_error("trace: bad rng_key");
                tr.rng_key = v;
            } else if (key == "end") {
                const auto t = tokens(val);
                if (t.size() != 6 || t[0] != "reason" || t[2] != "step" || t[4] != "type")
                    throw std::runtime_error("trace: bad end line");
                if (t[1] == "captured")
                    tr.end = EndReason::Captured;
                else if (t[1] == "timeout")
                    tr.end = EndReason::Timeout;
                else
                    throw std::runtime_error("trace: bad end reason");
                tr.end_step = parse_num<int>(t[3], "end step");
                if (t[5] == "same")
                    tr.end_type = CaptureType::SameCell;
                else if (t[5] == "swap")
                    tr.end_type = CaptureType::Swap;
                else if (t[5] == "none")
                    tr.end_type = CaptureType::None;
                else
                    throw std::runtime_error("trace: bad capture type");
                have_end = true;
            }
            continue;
        }
        if (!have_k) throw std::runtime_error("trace: step before header");
        std::vector<std::string> parts;
        size_t pos = 0;
        while (true) {
            const size_t bar = line.find('|', pos);
            parts.push_back(
                line.substr(pos, bar == std::string::npos ? std::string::npos : bar - pos));
            if (bar == std::string::npos) break;
            pos = bar + 1;
        }
        if (parts.size() != 5) throw std::runtime_error("trace: step line needs 5 fields");
        TraceStep st;
        const auto pos_t = tokens(parts[0]);
        const auto act_t = tokens(parts[1]);
        const auto mask_t = tokens(parts[2]);
        const auto q_t = tokens(parts[3]);
        const auto r_t = tokens(parts[4]);
        if (static_cast<int>(pos_t.size()) != 2 + tr.k ||
            static_cast<int>(act_t.size()) != 1 + tr.k || static_cast<int>(mask_t.size()) != tr.k ||
            r_t.size() != 2)
            throw std::runtime_error("trace: bad step line: " + line);
        st.s.k = tr.k;
        st.s.t = parse_num<int>(pos_t[0], "t");
        st.s.pac = parse_rc(m, pos_t[1]);
        for (int j = 0; j < tr.k; j++)
            st.s.ghost[j] = parse_rc(m, pos_t[2 + j]);
        st.a_pac = parse_num<int>(act_t[0], "action");
        for (int j = 0; j < tr.k && j < kMaxGhosts; j++) {
            st.a_ghost[j] = parse_num<int>(act_t[1 + j], "action");
            st.mask_ghost[j] = static_cast<uint8_t>(parse_num<int>(mask_t[j], "mask"));
        }
        for (const auto& q : q_t)
            st.q.push_back(parse_num<float>(q, "q"));
        st.reward = parse_num<double>(r_t[0], "reward");
        st.shaping = parse_num<double>(r_t[1], "shaping");
        tr.steps.push_back(std::move(st));
    }
    if (!have_end) throw std::runtime_error("trace: missing end line");
    return tr;
}

Trace read_trace(const std::string& path, const Maze& m) {
    return trace_from_text(read_file(path), m);
}

ReplayResult replay_trace(const Maze& m, const Trace& tr) {
    ReplayResult res;
    auto fail = [&](const std::string& e) {
        res.ok = false;
        res.error = e;
        return res;
    };
    if (tr.map_sha256 != m.file_sha256()) return fail("map sha256 differs");
    if (tr.steps.empty()) return fail("no steps");
    if (!(tr.steps[0].s == tr.start)) return fail("first step state differs from the start tuple");
    State s = tr.start;
    for (size_t i = 0; i < tr.steps.size(); i++) {
        const TraceStep& st = tr.steps[i];
        const std::string at = "step " + std::to_string(i) + ": ";
        if (!(st.s == s)) return fail(at + "state differs from the simulated state");
        for (int j = 0; j < tr.k; j++)
            if (st.mask_ghost[j] != ghost_legal(m, s.ghost[j]))
                return fail(at + "legal mask differs for ghost " + std::to_string(j));
        StepResult r;
        try {
            r = step(m, s, st.a_pac, st.a_ghost.data(), tr.H);
        } catch (const std::exception& e) {
            return fail(at + e.what());
        }
        if (r.reward != st.reward) return fail(at + "reward differs");
        const bool last = i + 1 == tr.steps.size();
        if (r.done != last)
            return fail(at + (r.done ? "episode ended early" : "episode did not end"));
        s = r.next;
        if (last) {
            const EndReason reason = r.captured ? EndReason::Captured : EndReason::Timeout;
            if (reason != tr.end) return fail("end reason differs");
            if (r.next.t != tr.end_step) return fail("end step differs");
            if (r.type != tr.end_type) return fail("capture type differs");
        }
    }
    res.ok = true;
    return res;
}

} // namespace pm
