// Small self-contained SHA-256 (FIPS 180-4) for file and table identifiers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace pm {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    void update(std::string_view s) { update(s.data(), s.size()); }
    // Finishes the hash. The object must not be updated afterwards.
    std::array<uint8_t, 32> digest();
    std::string hex_digest();

private:
    void block(const uint8_t* p);
    std::array<uint32_t, 8> h_;
    std::array<uint8_t, 64> buf_;
    size_t buf_len_ = 0;
    uint64_t total_len_ = 0;
    bool finished_ = false;
};

std::string to_hex(const uint8_t* data, size_t len);
std::string sha256_hex(std::string_view data);
// SHA-256 of the whole file's bytes; throws std::runtime_error if the file cannot be read.
std::string sha256_file(const std::string& path);
// Reads the whole file; throws std::runtime_error if it cannot be read.
std::string read_file(const std::string& path);

} // namespace pm
