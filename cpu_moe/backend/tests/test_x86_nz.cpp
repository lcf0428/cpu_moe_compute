// Standalone x86 test. Include the implementation to exercise internal helpers
// without exporting any new symbols from the Python extension.
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "../csrc/compute/x86.cpp"

using namespace kt_nz;

static bool check_decode() {
    alignas(64) uint16_t expected[32], actual[32];
    uint8_t bytes[16];
    for (int exp = 0; exp < 256; ++exp) {
        for (int code = 0; code < 256; ++code) {
            // Exercise every packed byte at every position, including lane boundaries.
            for (int i = 0; i < 16; ++i) bytes[i] = uint8_t(code + 31 * i);
            _mm512_store_si512(expected, (__m512i)simd::decode_reference(bytes, exp));
            _mm512_store_si512(actual, (__m512i)simd::decode(bytes, exp));
            if (std::memcmp(expected, actual, sizeof(actual))) {
                std::fprintf(stderr, "decode mismatch: exponent=%d code=%d\n", exp, code);
                return false;
            }
        }
    }
    return true;
}

int main() {
    if (!check_decode()) return 1;
    std::mt19937 rng(9575);
    constexpr int n = 192, first = 12;
    size_t checked = 0;
    for (int groups : {1, 3, 4, 7, 72, 160}) {
        std::vector<uint8_t> weights(n * groups * 16), scales(n * groups);
        for (auto& w : weights) w = rng();
        for (auto& s : scales) s = 114 + rng() % 12;
        uint16_t input[kTokenTile][5120];
        float expected[kTokenTile][kRowsPerJob], actual[kTokenTile][kRowsPerJob];
        InputTile x{};
        OutputTile y{};
        for (int t = 0; t < kTokenTile; ++t) {
            for (auto& value : input[t]) value = (rng() & 0x8000) | (0x3c00 + rng() % 1024);
            x[t] = input[t];
            y[t] = actual[t];
        }
        for (int tokens = 1; tokens <= kTokenTile; ++tokens) {
            for (int rows : {1, 3, 4, 7, 8, 12, 15, 16, 20, 28, 32, 36, 64, 148, 152, 156, 160}) {
                // Check untouched rows and inactive tokens as well as the projected values.
                std::memset(expected, 0xa5, sizeof(expected));
                std::memset(actual, 0xa5, sizeof(actual));
                for (int t = 0; t < tokens; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        simd::Partial sum{};
                        for (int g = 0; g < groups; ++g) {
                            const auto* block = weights.data() + (g * n + first + r) * 16;
                            const auto scale = scales[(first + r) * groups + g];
                            simd::mac(sum, simd::decode_reference(block, scale),
                                      simd::load_activation(x[t] + g * 32));
                        }
                        expected[t][r] = simd::reduce(sum);
                    }
                }
                simd::project(weights.data(), scales.data(), n, groups, first, rows, x, y, tokens);
                if (std::memcmp(expected, actual, sizeof(actual))) {
                    std::fprintf(stderr, "projection mismatch: groups=%d tokens=%d rows=%d\n",
                                 groups, tokens, rows);
                    return 1;
                }
                checked += rows * tokens;
            }
        }
    }
    std::printf("Bitwise match for all scale/byte pairs and %zu FP32 outputs\n", checked);
}
