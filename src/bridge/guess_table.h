// SPDX-License-Identifier: MIT
// Next-token guesses from a fixed n-gram table, for text with nothing to look
// up in the conversation itself. A guess never decides a token: the model
// checks it in the pass that computes the token before it.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace xllama {

// File (little endian): "XGT1", u32 n_vocab, u32 slots (a power of two), then
// slots of {u32 check, u32 value}; value = token | confidence percent << 24, 0 = empty.
class GuessTable {
  public:
    struct Slot {
        std::uint32_t check, value;
    };

    bool load(const std::string& path, std::uint32_t n_vocab) {
        m_slots.clear();
        std::FILE* f = nullptr;
#ifdef _MSC_VER
        if (fopen_s(&f, path.c_str(), "rb") != 0)
            f = nullptr;
#else
        f = std::fopen(path.c_str(), "rb");
#endif
        if (!f)
            return false;
        char magic[4] = {};
        std::uint32_t head[2] = {};
        bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "XGT1", 4) == 0 &&
                  std::fread(head, 4, 2, f) == 2 && head[0] == n_vocab && head[1] != 0 &&
                  (head[1] & (head[1] - 1)) == 0 && head[1] <= (1u << 24);
        if (ok) {
            m_slots.resize(head[1]);
            ok = std::fread(m_slots.data(), sizeof(Slot), m_slots.size(), f) == m_slots.size();
        }
        std::fclose(f);
        if (!ok)
            m_slots.clear();
        m_n_vocab = n_vocab;
        return ok;
    }

    bool empty() const {
        return m_slots.empty();
    }

    static std::uint64_t key(const std::int32_t* t, int n) {
        std::uint64_t h = 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            h ^= static_cast<std::uint32_t>(t[i]);
            h *= 0xFF51AFD7ED558CCDull;
            h ^= h >> 32;
        }
        return h;
    }

    // The guess after the `len` tokens ending at `end`, longest context first.
    // -1 = none at or above `min_percent`.
    std::int32_t next(const std::int32_t* end, int len, int min_percent) const {
        if (m_slots.empty())
            return -1;
        const std::size_t mask = m_slots.size() - 1;
        for (int n = len < 3 ? len : 3; n >= 1; --n) {
            const std::uint64_t h = key(end - n, n);
            const auto check = static_cast<std::uint32_t>(h >> 32);
            for (std::size_t i = static_cast<std::size_t>(h) & mask, tries = 0; tries < 32;
                 i = (i + 1) & mask, ++tries) {
                const Slot& s = m_slots[i];
                if (s.value == 0)
                    break;
                if (s.check != check)
                    continue;
                const std::uint32_t token = s.value & 0xFFFFFFu;
                if (token >= m_n_vocab || static_cast<int>(s.value >> 24) < min_percent)
                    return -1; // a longer context is the better judge
                return static_cast<std::int32_t>(token);
            }
        }
        return -1;
    }

  private:
    std::vector<Slot> m_slots;
    std::uint32_t m_n_vocab = 0;
};

} // namespace xllama
