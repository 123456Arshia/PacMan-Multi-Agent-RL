// Deterministic random streams (plan section 6.6). Never use std::rand, std::random_device or the
// std::*_distribution classes in src/: their output differs between standard libraries.
#pragma once

#include <cstdint>
#include <string_view>

namespace pm {

// The standard SplitMix64 step: advances x by the golden gamma and returns the mixed value.
uint64_t splitmix64(uint64_t& x);

// 64-bit FNV-1a of the bytes of s.
uint64_t fnv1a64(std::string_view s);

// Key of the stream for (purpose, seed, index):
//   x = fnv1a64(purpose); a = splitmix64(x);
//   x = a ^ seed;          b = splitmix64(x);
//   x = b ^ index;         return splitmix64(x);
uint64_t stream_key(std::string_view purpose, uint64_t seed, uint64_t index);

class Stream {
public:
    explicit Stream(uint64_t key) : state_(key) {}

    // SplitMix64 on the internal state.
    uint64_t next_u64() { return splitmix64(state_); }

    // Uniform integer in [0, n), n >= 1. Lemire's multiply-shift with rejection (64-bit).
    // Consumes at least one draw, also for n == 1.
    uint64_t uniform(uint64_t n);

    // Uniform double in [0, 1) from the top 53 bits of one draw.
    double uniform01() { return static_cast<double>(next_u64() >> 11) * 0x1.0p-53; }

    uint64_t state() const { return state_; }

private:
    uint64_t state_;
};

} // namespace pm
