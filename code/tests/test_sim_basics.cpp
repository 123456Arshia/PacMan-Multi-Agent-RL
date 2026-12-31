// RNG golden values and SHA-256 known-answer vectors.
#include "harness.hpp"

#include "sim/rng.hpp"
#include "sim/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace pm;

PM_TEST(splitmix64_reference_vector) {
    // Reference output of Vigna's splitmix64.c seeded with 1234567.
    uint64_t x = 1234567;
    const uint64_t expect[5] = {6457827717110365317ULL, 3203168211198807973ULL,
                                9817491932198370423ULL, 4593380528125082431ULL,
                                16408922859458223821ULL};
    for (uint64_t e : expect)
        CHECK_EQ(splitmix64(x), e);
}

PM_TEST(fnv1a64_reference_vector) {
    CHECK_EQ(fnv1a64(""), 0xcbf29ce484222325ULL);
    CHECK_EQ(fnv1a64("a"), 0xaf63dc4c8601ec8cULL);
    CHECK_EQ(fnv1a64("foobar"), 0x85944171f73967e8ULL);
}

PM_TEST(stream_golden_values) {
    // Golden values fixing stream_key, next_u64, uniform and uniform01 (plan section 6.6). If
    // these change, every start set, trace and run is invalidated.
    CHECK_EQ(stream_key("train-starts", 0, 0), 0x950734efdfa8548fULL);
    CHECK_EQ(stream_key("eval-ties", 7, 123), 0x7f35d2f4537c14ecULL);
    CHECK_EQ(stream_key("startset-loops_a-test", 0, 0), 0xaa42289a05bd1325ULL);
    Stream s(stream_key("explore", 42, 3));
    CHECK_EQ(s.next_u64(), 0xd4c9642cee82d0c9ULL);
    CHECK_EQ(s.next_u64(), 0xf95c4e90291ca570ULL);
    std::vector<uint64_t> u;
    for (int i = 0; i < 8; i++)
        u.push_back(s.uniform(144));
    const std::vector<uint64_t> expect_u = {68, 17, 45, 52, 24, 140, 95, 38};
    CHECK_EQ(u == expect_u, true);
    CHECK_EQ(s.uniform01(), 0.2085918762484068); // values from an independent Python implementation
}

PM_TEST(stream_uniform_range_and_balance) {
    Stream s(stream_key("test", 1, 2));
    for (uint64_t n : {1ULL, 2ULL, 3ULL, 5ULL, 144ULL, 462ULL, (1ULL << 63) + 5}) {
        for (int i = 0; i < 2000; i++)
            CHECK(s.uniform(n) < n);
    }
    std::vector<int> cnt(7, 0);
    const int N = 700000;
    for (int i = 0; i < N; i++)
        cnt[s.uniform(7)]++;
    for (int c : cnt)
        CHECK_NEAR(c, N / 7.0, 5 * std::sqrt(N / 7.0));
    double sum = 0;
    for (int i = 0; i < N; i++) {
        const double x = s.uniform01();
        CHECK(x >= 0.0 && x < 1.0);
        sum += x;
    }
    CHECK_NEAR(sum / N, 0.5, 0.002);
    // uniform(1) consumes exactly one draw.
    Stream a(9), b(9);
    CHECK_EQ(a.uniform(1), 0ULL);
    b.next_u64();
    CHECK_EQ(a.state(), b.state());
}

PM_TEST(sha256_known_vectors) {
    CHECK_EQ(sha256_hex(""),
             std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK_EQ(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
             std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    CHECK_EQ(sha256_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjk"
                        "lmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
             std::string("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));
    const std::string million(1000000, 'a');
    CHECK_EQ(sha256_hex(million),
             std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    // Incremental updates in odd chunk sizes give the same digest.
    Sha256 h;
    size_t pos = 0, step = 1;
    while (pos < million.size()) {
        const size_t take = std::min(step, million.size() - pos);
        h.update(million.data() + pos, take);
        pos += take;
        step = step * 3 % 211 + 1;
    }
    CHECK_EQ(h.hex_digest(),
             std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    // Lengths around the padding boundary.
    CHECK_EQ(sha256_hex(std::string(55, 'a')),
             std::string("9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"));
    CHECK_EQ(sha256_hex(std::string(56, 'a')),
             std::string("b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"));
    CHECK_EQ(sha256_hex(std::string(64, 'a')),
             std::string("ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"));
}
