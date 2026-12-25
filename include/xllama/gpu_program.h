// SPDX-License-Identifier: MIT
// Runs small GPU programs (speech models) from LocalState\gpu. A program is a
// text file: one line per step, HLSL compiled on the console, so a kernel can
// be tuned without a new package.
//
//   weights FILE              raw little-endian data, t0 (shared by name)
//   scratch KEY BYTES         working memory, u0 (shared by key)
//   input OFFSET BYTES        where the request's bytes go in the scratch
//   output OFFSET BYTES       what is sent back
//   op FILE:ENTRY:DEFS X Y Z C0 C1 ...   one Dispatch with root constants;
//                             $0..$7 = request numbers, @ = loop counter
//   loop N ... end            repeats the steps between
#pragma once
#include <string>
#include <vector>
namespace xllama::gpuprog {
struct Result {
    std::string output;
    std::string info; // JSON: milliseconds, and per step when profiling
    std::string error;
};
// profile: 0 off, 1 per step, 100 + N times N passes handed over singly and all at once.
Result run(const std::string& name, const std::string& input, const std::vector<int>& params,
           int profile);
void reset(); // forget programs, weights and compiled kernels
// Piper's text half on the CPU: symbol ids to the decoder's input (floats).
Result encode_voice(const std::string& file, const std::vector<long long>& ids, float noise,
                    float length, float noise_w, int threads);
} // namespace xllama::gpuprog
