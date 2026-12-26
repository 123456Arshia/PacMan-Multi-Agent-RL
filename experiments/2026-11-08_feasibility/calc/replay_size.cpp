// Bytes per compact joint replay entry (k ghosts), measured with sizeof on this compiler/ABI.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

// Plain struct: cells as uint16 index into the 20x29 grid (or 286-cell graph), byte fields.
template <int K>
struct EntryPlain {
  uint16_t pac[2];       // Pac-Man cell at s_t, s_{t+1}
  uint16_t ghost[2][K];  // ghost cells at s_t, s_{t+1}
  uint16_t t;            // step index of s_t (0..499)
  float reward;          // team reward r_t
  uint8_t pac_last[2];   // Pac-Man last move at s_t, s_{t+1} (0..4)
  uint8_t act[K];        // ghost actions a_t
  uint8_t active[2];     // active-slot bitmask at s_t, s_{t+1}
  uint8_t end_reason;    // NONE / CAPTURE / TIMEOUT
  uint8_t obs_version;   // observation-spec version
};

// Same, reward not stored (derived from end_reason and the configured step cost), version stored once per buffer.
template <int K>
struct EntryLean {
  uint16_t pac[2];
  uint16_t ghost[2][K];
  uint16_t t;
  uint8_t pac_last[2];
  uint8_t act[K];
  uint8_t active[2];
  uint8_t end_reason;
};

static int packed_bits(int k) {
  // 286 cells -> 9 bits; t in 0..499 -> 9 bits; last move 5 values -> 3 bits; action 4 -> 2 bits;
  // end reason 3 values -> 2 bits; active masks k bits each for s_t and s_{t+1}.
  return (1 + k) * 2 * 9 + 2 * 3 + 2 * k + 9 + 2 + 2 * k;
}

int main() {
  std::printf("k | plain struct | lean struct | bit-packed bits -> bytes | float32 obs (s_t+s_t+1, all ghosts) | uint8 obs\n");
  for (int k : {2, 4}) {
    size_t p = k == 2 ? sizeof(EntryPlain<2>) : sizeof(EntryPlain<4>);
    size_t l = k == 2 ? sizeof(EntryLean<2>) : sizeof(EntryLean<4>);
    int bits = packed_bits(k);
    int pb = (bits + 7) / 8;
    long long fobs = 2LL * k * (5 * 20 * 29 + 11) * 4;
    long long bobs = 2LL * k * (5 * 20 * 29 + 11) * 1;
    std::printf("%d | %zu | %zu | %d -> %d | %lld | %lld\n", k, p, l, bits, pb, fobs, bobs);
    std::printf("  per 100k entries: plain %.2f MB, lean %.2f MB, packed %.2f MB, float obs %.2f GB (%.2f GiB), uint8 obs %.2f GB\n",
                p * 1e5 / 1e6, l * 1e5 / 1e6, pb * 1e5 / 1e6, fobs * 1e5 / 1e9, fobs * 1e5 / (1024.0 * 1024 * 1024),
                bobs * 1e5 / 1e9);
  }
  return 0;
}
