// Episode traces (plan section 6.6, ARCHITECTURE.md "Traces").
//
//   # format 1
//   # run_id <text>            (free text values; "-" when empty)
//   # policy <text>
//   # checkpoint <text>
//   # map <name>
//   # map_sha256 <hex>
//   # p5_hash <hex or ->
//   # k <k>
//   # H <H>
//   # start_id <id>
//   # start <pr> <pc> <g0r> <g0c> ...
//   # eval_eps <eps>
//   # rng_key <hex>
//   <t> <pr>,<pc> <g0r>,<g0c> ... | <a_pac> <a_g0> ... | <mask_g0> ... | <q...> | <r> <shaping>
//   ...
//   # end reason captured|timeout step <T> type same|swap|none
//
// Line t holds the state s_t, the actions taken in it, the ghosts' legal masks in s_t, the
// network's values in s_t (per-ghost Q, then Q_tot for VDN; any count, may be empty), and the
// base reward and shaping term received after the joint step.
#pragma once

#include "game.hpp"
#include "maze.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pm {

struct TraceStep {
    State s;
    int a_pac = STAY;
    std::array<int, kMaxGhosts> a_ghost{0, 0, 0, 0};
    std::array<uint8_t, kMaxGhosts> mask_ghost{0, 0, 0, 0};
    std::vector<float> q;
    double reward = 0.0;
    double shaping = 0.0;
};

enum class EndReason : int { Captured = 0, Timeout = 1 };

struct Trace {
    int format = 1;
    std::string run_id = "-", policy = "-", checkpoint = "-";
    std::string map, map_sha256, p5_hash = "-";
    int k = 0;
    int H = 0;
    int start_id = -1;
    State start;
    double eval_eps = 0.0;
    uint64_t rng_key = 0;
    std::vector<TraceStep> steps;
    EndReason end = EndReason::Timeout;
    int end_step = 0; // t after the last step
    CaptureType end_type = CaptureType::None;
};

std::string trace_to_text(const Maze& m, const Trace& tr);
void write_trace(const std::string& path, const Maze& m, const Trace& tr);
Trace trace_from_text(const std::string& text, const Maze& m);
Trace read_trace(const std::string& path, const Maze& m);

struct ReplayResult {
    bool ok = false;
    std::string error; // first mismatch, empty if ok
};

// Feeds the stored actions into step() from the start tuple and checks every position, legal
// mask, reward, the end reason, the end step and the capture type, and the map hash.
ReplayResult replay_trace(const Maze& m, const Trace& tr);

} // namespace pm
