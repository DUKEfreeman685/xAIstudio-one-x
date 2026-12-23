// FFN experiment. Keep the original GGUF tensor and pack a separate,
// read-only copy for the One X shader. Each row starts with half scales.
// Payload: one 32-bit word per 8 values (Q4) or three bytes (Q3).
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
namespace onex_pack {
inline std::vector<std::uint8_t> pack(const std::uint8_t* src, size_t rows, size_t width, int bits) {
    const size_t blocks = width / 32, stride = blocks * (2 + 4 * bits);
    std::vector<std::uint8_t> out(rows * stride + 16, 0);
    for (size_t row = 0; row < rows; ++row) {
        auto* scales = out.data() + row * stride;
        auto* payload = scales + blocks * 2;
        for (size_t b = 0; b < blocks; ++b, src += 18) {
            std::uint16_t d;
            std::memcpy(&d,src,2);
            if (bits == 4) {
                std::memcpy(scales+2*b,&d,2);
                std::memcpy(payload+16*b,src+2,16);
                continue;
            }
            // Preserve small weights: use the nearest signed code with a
            // per-block least-squares rescale, retaining the original sign.
            int q[32];
            int sum = 0, sq = 0;
            for (int i=0; i<32; ++i) {
                int x = ((src[2+i%16] >> (i>=16 ? 4 : 0)) & 15) - 8;
                int y = x < 0 ? (x-1)/2 : x/2;
                sum += x*y; sq += y*y;
                q[i] = y + 4;
            }
            const auto h = ggml_fp32_to_fp16(ggml_fp16_to_fp32(d) * (sq ? float(sum)/float(sq) : 0.0f));
            std::memcpy(scales+2*b,&h,2);
            for (int j=0;j<4;++j) {
                unsigned v=0;
                for (int k=0;k<4;++k)
                    v |= (unsigned(q[4*j+k]) | (unsigned(q[16+4*j+k])<<12)) << (3*k);
                std::memcpy(payload+12*b+3*j,&v,3);
            }
        }
    }
    return out;
}
}
