#include "RelocByteSwap.h"

#include <cstring>

namespace SSB64 {

// F3DEX2 GBI opcodes (mirrors port/bridge/lbreloc_byteswap.cpp:642-647)
namespace {
constexpr uint8_t GBI_VTX        = 0x01;
constexpr uint8_t GBI_SETTIMG    = 0xFD;
constexpr uint8_t GBI_LOADBLOCK  = 0xF3;
constexpr uint8_t GBI_LOADTLUT   = 0xF0;

constexpr uint8_t G_IM_SIZ_4b    = 0;
constexpr uint8_t G_IM_SIZ_8b    = 1;
constexpr uint8_t G_IM_SIZ_16b   = 2;
constexpr uint8_t G_IM_SIZ_32b   = 3;

constexpr uint8_t FILE_SEGMENT_ID = 0x0E;

inline uint32_t bswap32(uint32_t w) {
    return ((w & 0x000000FFu) << 24) |
           ((w & 0x0000FF00u) << 8)  |
           ((w & 0x00FF0000u) >> 8)  |
           ((w & 0xFF000000u) >> 24);
}

inline uint32_t rotate16(uint32_t w) {
    return (w << 16) | (w >> 16);
}

void Pass1SwapU32(uint8_t* data, size_t size) {
    uint32_t* words = reinterpret_cast<uint32_t*>(data);
    size_t count = size / 4;
    for (size_t i = 0; i < count; i++) {
        words[i] = bswap32(words[i]);
    }
}

void ScanDisplayLists(const uint32_t* words, size_t numWords, size_t fileSize,
                      std::vector<CanonicalExtent>& regions) {
    bool hasPendingTex = false;
    uint32_t pendingTexOffset = 0;
    uint32_t pendingTexSiz = 0;

    for (size_t i = 0; i + 1 < numWords; i += 2) {
        uint32_t w0 = words[i];
        uint32_t w1 = words[i + 1];
        uint8_t opcode = (w0 >> 24) & 0xFF;

        switch (opcode) {
        case GBI_VTX: {
            uint32_t numVtx = (w0 >> 12) & 0xFF;
            uint8_t  seg    = (w1 >> 24) & 0xFF;
            uint32_t offset = w1 & 0x00FFFFFF;
            size_t   offsetSz = static_cast<size_t>(offset);
            size_t   vtxBytes = static_cast<size_t>(numVtx) * 16;

            if (seg == FILE_SEGMENT_ID && numVtx > 0 &&
                offsetSz <= fileSize && vtxBytes <= (fileSize - offsetSz)) {
                regions.push_back({offset, numVtx * 16, CanonicalExtentType::Vertex});
            }
            break;
        }

        case GBI_SETTIMG: {
            uint8_t  seg = (w1 >> 24) & 0xFF;
            uint32_t siz = (w0 >> 19) & 0x03;
            if (seg == FILE_SEGMENT_ID) {
                pendingTexOffset = w1 & 0x00FFFFFF;
                pendingTexSiz    = siz;
                hasPendingTex    = true;
            } else {
                hasPendingTex = false;
            }
            break;
        }

        case GBI_LOADBLOCK: {
            if (!hasPendingTex) break;

            uint32_t lrs       = (w1 >> 12) & 0xFFF;
            uint32_t numTexels = lrs + 1;
            uint32_t bpp       = 0;
            switch (pendingTexSiz) {
            case G_IM_SIZ_4b:  bpp = 4;  break;
            case G_IM_SIZ_8b:  bpp = 8;  break;
            case G_IM_SIZ_16b: bpp = 16; break;
            case G_IM_SIZ_32b: bpp = 32; break;
            }
            if (bpp == 0) break;

            uint32_t texBytes = (numTexels * bpp + 7) / 8;
            texBytes = (texBytes + 3) & ~3u;

            size_t pendingOffsetSz = static_cast<size_t>(pendingTexOffset);
            if (pendingOffsetSz > fileSize) {
                hasPendingTex = false;
                break;
            }
            if (static_cast<size_t>(texBytes) > (fileSize - pendingOffsetSz)) {
                texBytes = static_cast<uint32_t>(fileSize - pendingOffsetSz);
            }

            CanonicalExtentType ty;
            switch (pendingTexSiz) {
            case G_IM_SIZ_4b:
            case G_IM_SIZ_8b:
                ty = CanonicalExtentType::TextureBytes;
                break;
            case G_IM_SIZ_16b:
                ty = CanonicalExtentType::TextureU16;
                break;
            default:
                // 32bpp: u32 swap was already correct, no targeted fixup needed.
                hasPendingTex = false;
                continue;
            }
            regions.push_back({pendingTexOffset, texBytes, ty});
            hasPendingTex = false;
            break;
        }

        case GBI_LOADTLUT: {
            if (!hasPendingTex) break;
            uint32_t count        = ((w1 >> 14) & 0x3FF) + 1;
            uint32_t paletteBytes = count * 2;
            paletteBytes = (paletteBytes + 3) & ~3u;

            size_t pendingOffsetSz = static_cast<size_t>(pendingTexOffset);
            if (pendingOffsetSz > fileSize) {
                hasPendingTex = false;
                break;
            }
            if (static_cast<size_t>(paletteBytes) > (fileSize - pendingOffsetSz)) {
                paletteBytes = static_cast<uint32_t>(fileSize - pendingOffsetSz);
            }
            regions.push_back({pendingTexOffset, paletteBytes, CanonicalExtentType::TextureU16});
            hasPendingTex = false;
            break;
        }

        default:
            break;
        }
    }
}

void ApplyFixupVertex(uint32_t* words, size_t numWords) {
    // Vtx is 4 u32 words (16 bytes):
    //   word 0: s16 ob[0] | s16 ob[1]   -> rotate16
    //   word 1: s16 ob[2] | u16 flag    -> rotate16
    //   word 2: s16 tc[0] | s16 tc[1]   -> rotate16
    //   word 3: u8  cn[0..3]            -> bswap32
    for (size_t i = 0; i + 3 < numWords; i += 4) {
        words[i + 0] = rotate16(words[i + 0]);
        words[i + 1] = rotate16(words[i + 1]);
        words[i + 2] = rotate16(words[i + 2]);
        words[i + 3] = bswap32(words[i + 3]);
    }
}

void ApplyFixupTexBytes(uint32_t* words, size_t numWords) {
    for (size_t i = 0; i < numWords; i++) {
        words[i] = bswap32(words[i]);
    }
}

void ApplyFixupTexU16(uint32_t* words, size_t numWords) {
    for (size_t i = 0; i < numWords; i++) {
        words[i] = bswap32(words[i]);
    }
}

void ApplyFixups(uint8_t* data, size_t fileSize,
                 const std::vector<CanonicalExtent>& regions) {
    for (const auto& region : regions) {
        size_t start = static_cast<size_t>(region.offset);
        size_t len   = static_cast<size_t>(region.size);

        if (start > fileSize || len > (fileSize - start)) continue;
        if ((start & 3) != 0) continue;
        len &= ~static_cast<size_t>(3);
        if (len == 0) continue;

        uint32_t* regionWords = reinterpret_cast<uint32_t*>(data + start);
        size_t numWords = len / 4;

        switch (region.type) {
        case CanonicalExtentType::Vertex:
            ApplyFixupVertex(regionWords, numWords);
            break;
        case CanonicalExtentType::TextureBytes:
            ApplyFixupTexBytes(regionWords, numWords);
            break;
        case CanonicalExtentType::TextureU16:
            ApplyFixupTexU16(regionWords, numWords);
            break;
        case CanonicalExtentType::Figatree:
            // Not produced by Pass-2; figatree is its own pass.
            break;
        }
    }
}

} // anonymous namespace

std::vector<CanonicalExtent> RelocByteSwapBlob(uint8_t* data, size_t size) {
    std::vector<CanonicalExtent> regions;
    if (data == nullptr || size < 4) return regions;

    Pass1SwapU32(data, size);

    size_t numWords = size / 4;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(data);
    ScanDisplayLists(words, numWords, size, regions);

    if (!regions.empty()) {
        ApplyFixups(data, size, regions);
    }
    return regions;
}

// Walk a single relocation chain non-destructively, marking each chain-slot
// word index in `chainWords`. Stops on 0xFFFF terminator or when the next
// offset would land outside the buffer (defensive — matches port behavior).
namespace {
void MarkChainSlots(const uint32_t* words, size_t numWords,
                    uint16_t startOffset, std::vector<uint8_t>& chainWords) {
    uint16_t cur = startOffset;
    while (cur != 0xFFFF) {
        size_t idx = static_cast<size_t>(cur);
        if (idx >= numWords) break;
        if (idx < chainWords.size()) {
            chainWords[idx] = 1;
        }
        uint16_t next = static_cast<uint16_t>(words[idx] >> 16);
        cur = next;
    }
}
} // anonymous namespace

std::vector<CanonicalExtent> RelocFigatreeHalfswap(
    uint8_t* data, size_t size,
    uint16_t relocInternOffset,
    uint16_t relocExternOffset) {

    std::vector<CanonicalExtent> extents;
    if (data == nullptr || size < 4) return extents;

    uint32_t* words = reinterpret_cast<uint32_t*>(data);
    size_t numWords = size / 4;

    // Walk both chains non-destructively to identify slot offsets that the
    // port's load-time chain walker will overwrite with tokens.
    std::vector<uint8_t> chainWords(numWords, 0);
    if (relocInternOffset != 0xFFFF) {
        MarkChainSlots(words, numWords, relocInternOffset, chainWords);
    }
    if (relocExternOffset != 0xFFFF) {
        MarkChainSlots(words, numWords, relocExternOffset, chainWords);
    }

    // Halfswap every word that is NOT a chain slot.
    for (size_t i = 0; i < numWords; i++) {
        if (chainWords[i] == 0) {
            words[i] = rotate16(words[i]);
        }
    }

    extents.push_back({0u, static_cast<uint32_t>(numWords * 4), CanonicalExtentType::Figatree});
    return extents;
}

bool RelocIsFigatreeBundle(const std::string& path) {
    // Mirrors port/bridge/lbreloc_bridge.cpp:portRelocIsFighterFigatreeFile.
    // - reloc_animations/FT*       (fighter animation streams)
    // - reloc_submotions/FT*       (fighter submotion streams)
    // - reloc_scene/SCExplainMain  (tutorial: FTKeyEvent u16 / SCExplainPhase
    //                               u16/u8 fields packed into u32 words)
    static constexpr const char kAnimPrefix[]    = "reloc_animations/FT";
    static constexpr const char kSubmotionPref[] = "reloc_submotions/FT";
    static constexpr const char kExplainMain[]   = "reloc_scene/SCExplainMain";

    auto startsWith = [](const std::string& s, const char* p) {
        size_t n = std::strlen(p);
        return s.size() >= n && std::memcmp(s.data(), p, n) == 0;
    };
    return startsWith(path, kAnimPrefix) ||
           startsWith(path, kSubmotionPref) ||
           path == kExplainMain;
}

} // namespace SSB64
