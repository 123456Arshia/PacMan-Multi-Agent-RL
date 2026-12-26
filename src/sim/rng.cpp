#include "rng.hpp"

#include <stdexcept>

namespace pm {

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t fnv1a64(std::string_view s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t stream_key(std::string_view purpose, uint64_t seed, uint64_t index) {
    uint64_t x = fnv1a64(purpose);
    const uint64_t a = splitmix64(x);
    x = a ^ seed;
    const uint64_t b = splitmix64(x);
    x = b ^ index;
    return splitmix64(x);
}

uint64_t Stream::uniform(uint64_t n) {
    if (n == 0) throw std::invalid_argument("Stream::uniform(0)");
    uint64_t x = next_u64();
    unsigned __int128 m = static_cast<unsigned __int128>(x) * n;
    uint64_t low = static_cast<uint64_t>(m);
    if (low < n) {
        const uint64_t threshold = (0 - n) % n;
        while (low < threshold) {
            x = next_u64();
            m = static_cast<unsigned __int128>(x) * n;
            low = static_cast<uint64_t>(m);
        }
    }
    return static_cast<uint64_t>(m >> 64);
}

} // namespace pm
