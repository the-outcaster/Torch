#include "RelocByteSwap.h"

#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace SSB64 {

// F3DEX2 GBI opcodes (mirrors port/bridge/lbreloc_byteswap.cpp:642-647)
namespace {
constexpr uint8_t GBI_VTX        = 0x01;
constexpr uint8_t GBI_MTX        = 0xDA;
constexpr uint8_t GBI_DL         = 0xDE;
constexpr uint8_t GBI_ENDDL      = 0xDF;
constexpr uint8_t GBI_SETTIMG    = 0xFD;
constexpr uint8_t GBI_LOADBLOCK  = 0xF3;
constexpr uint8_t GBI_LOADTLUT   = 0xF0;

constexpr uint32_t kMtxBytes = 64;  // F3DEX2 Mtx is fixed-size 4x4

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

// Walk a display-list byte stream starting at `startOffset` until G_ENDDL.
// Returns 0 if no terminator was found within the file or within a sane cap;
// otherwise the byte length of the DL including the G_ENDDL command. Used
// both by Pass-2 and the chain walker (anon-namespace callers below) and
// re-exposed as `SSB64::WalkDLLength` at the bottom of the file for
// RelocFactory's Phase 1c-4 sub-DL discovery.
size_t WalkDLLength(const uint8_t* data, size_t fileSize, uint32_t startOffset) {
    constexpr size_t kMaxScan = 64 * 1024;  // upper bound to avoid runaway
    size_t offset = startOffset;
    size_t scanned = 0;
    while (offset + 8 <= fileSize && scanned < kMaxScan) {
        uint32_t w0 = *reinterpret_cast<const uint32_t*>(data + offset);
        uint8_t opcode = (w0 >> 24) & 0xFF;
        offset += 8;
        scanned += 8;
        if (opcode == GBI_ENDDL) {
            return offset - startOffset;
        }
    }
    return 0;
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

        // G_DL pass-2 detection is intentionally absent: scan_display_lists
        // iterates the entire file as if every 8-byte-aligned u32-pair were
        // a cmd, with no notion of "currently inside a real DL". Random
        // struct data with 0xDE in the opcode byte and 0x0E in the seg byte
        // produces a false positive that walks until any later byte happens
        // to land 0xDF in the high position — easily 8 KB+ of bogus DL,
        // overlapping vertex arrays. The chain walker's G_DL handling is
        // strict enough to catch real DL roots; sub-DLs reached via in-DL
        // segment-0x0E G_DL cmds get sub-resources via Phase 1c-2/-3+
        // command rewriting that already has the parent DL's context.

        case GBI_MTX: {
            // F3DEX2 G_MTX has param flags in w0 low byte; bytes 16-23 of
            // w0 must be zero. Validate strictly to avoid false positives
            // from random structure words.
            if ((w0 & 0x00FFFF00u) != 0) break;
            uint8_t  seg    = (w1 >> 24) & 0xFF;
            uint32_t offset = w1 & 0x00FFFFFF;
            if (seg == FILE_SEGMENT_ID &&
                static_cast<size_t>(offset) + kMtxBytes <= fileSize) {
                regions.push_back({offset, kMtxBytes,
                                   CanonicalExtentType::Matrix});
            }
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

// Chain-driven fixup helpers — port of
// port/bridge/lbreloc_byteswap.cpp:chain_fixup_settimg / chain_fixup_vertex.
// The post-Pass-1+Pass-2 data is read in canonical native byte order; the
// chain entry tells us where the target lives. We classify by the cmd word
// preceding the slot (slotByteOff - 4) and apply the matching per-region
// fixup, mirroring the runtime behavior bit-for-bit (modulo idempotency
// tracking, which we replace with a per-extraction visited set).

namespace {

struct ChainFixupCtx {
    std::vector<CanonicalExtent>& extents;
    std::unordered_set<uint64_t> visited;  // dedupes pass-2 ↔ chain overlap
};

// Insert a 64-bit key that combines the type tag and the byte offset so a
// vertex-fixup mark and a texture-fixup mark on the same address don't
// alias. `tag` is one of CanonicalExtentType.
bool MarkVisited(ChainFixupCtx& ctx, CanonicalExtentType tag, uint32_t off) {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint8_t>(tag)) << 32) | off;
    return ctx.visited.insert(key).second;
}

bool ChainFixupSettimg(uint8_t* fileBase, size_t fileSize,
                       uint32_t slotByteOff, uint32_t targetByteOff,
                       uint32_t w0, ChainFixupCtx& ctx) {
    uint32_t siz = (w0 >> 19) & 0x03;

    // Walk forward up to 8 cmds (64 bytes) for G_LOADBLOCK / G_LOADTLUT.
    uint32_t loadblockW1 = 0;
    uint32_t loadtlutW1  = 0;
    int      foundLoad   = 0;
    for (int step = 1; step <= 8; step++) {
        size_t walkOff = static_cast<size_t>(slotByteOff) - 4
                       + static_cast<size_t>(step * 8);
        if (walkOff + 8 > fileSize) break;
        uint32_t walkW0 = *reinterpret_cast<const uint32_t*>(fileBase + walkOff);
        uint32_t walkW1 = *reinterpret_cast<const uint32_t*>(fileBase + walkOff + 4);
        uint8_t  walkOp = static_cast<uint8_t>(walkW0 >> 24);
        if (walkOp == GBI_LOADBLOCK)  { loadblockW1 = walkW1; foundLoad = 1; break; }
        if (walkOp == GBI_LOADTLUT)   { loadtlutW1  = walkW1; foundLoad = 2; break; }
        if (walkOp == GBI_SETTIMG)    return false;
    }
    if (!foundLoad) return false;

    uint32_t texBytes = 0;
    if (foundLoad == 1) {
        uint32_t lrs       = (loadblockW1 >> 12) & 0xFFF;
        uint32_t numTexels = lrs + 1;
        uint32_t bpp = (siz == G_IM_SIZ_4b)  ? 4
                     : (siz == G_IM_SIZ_8b)  ? 8
                     : (siz == G_IM_SIZ_16b) ? 16
                     : (siz == G_IM_SIZ_32b) ? 32
                     : 0;
        if (bpp == 0) return false;
        texBytes = (numTexels * bpp + 7) / 8;
    } else {
        uint32_t count = ((loadtlutW1 >> 14) & 0x3FF) + 1;
        texBytes = count * 2;
    }
    texBytes = (texBytes + 3) & ~3u;
    if (texBytes == 0) return false;
    if (static_cast<size_t>(targetByteOff) + texBytes > fileSize) {
        texBytes = static_cast<uint32_t>(fileSize - targetByteOff);
        texBytes &= ~3u;
        if (texBytes == 0) return false;
    }

    // Texture-style "BSWAP32 each word" matches port behavior for all of
    // 4b/8b/16b/32b — pass-1 reversed each word; this restores N64 BE order.
    if (!MarkVisited(ctx, CanonicalExtentType::TextureBytes, targetByteOff)) {
        return true; // already fixed by pass-2 or earlier chain entry
    }
    uint32_t* region = reinterpret_cast<uint32_t*>(fileBase + targetByteOff);
    size_t numWords = texBytes / 4;
    for (size_t i = 0; i < numWords; i++) {
        region[i] = bswap32(region[i]);
    }
    // Use TextureBytes for 4b/8b/32b and TextureU16 for 16b/palette so the
    // port's seeder picks the right runtime tracking buckets. (Both paths
    // BSWAP32 in this implementation; the type tag only steers per-word
    // marker insertion in portRelocSeedCanonicalExtent.)
    CanonicalExtentType ty = (siz == G_IM_SIZ_16b || foundLoad == 2)
        ? CanonicalExtentType::TextureU16
        : CanonicalExtentType::TextureBytes;
    ctx.extents.push_back({targetByteOff, texBytes, ty});
    return true;
}

bool ChainFixupVertex(uint8_t* fileBase, size_t fileSize,
                      uint32_t slotByteOff, uint32_t targetByteOff,
                      uint32_t w0, ChainFixupCtx& ctx) {
    // Strict validation — opcode 0x01 collides with many random struct words.
    if ((w0 & 0x00F00000) != 0) return false;  // reserved bits must be zero
    if ((w0 & 0x1) != 0)        return false;  // count<<1 must be even

    uint32_t numVtx = (w0 >> 12) & 0xFF;
    uint32_t endIdx = (w0 & 0xFFE) >> 1;
    if (numVtx == 0 || numVtx > 32) return false;
    if (endIdx > 32 || endIdx < numVtx) return false;

    size_t totalBytes = static_cast<size_t>(numVtx) * 16;
    if (static_cast<size_t>(targetByteOff) + totalBytes > fileSize) return false;

    uint32_t* region = reinterpret_cast<uint32_t*>(fileBase + targetByteOff);

    // Content-based sanity check on the FIRST vertex (same heuristic as port:
    // ob coords < ±16384, flag must be zero).
    {
        int16_t  ob0  = static_cast<int16_t>((region[0] >> 16) & 0xFFFF);
        int16_t  ob1  = static_cast<int16_t>(region[0] & 0xFFFF);
        int16_t  ob2  = static_cast<int16_t>((region[1] >> 16) & 0xFFFF);
        uint16_t flag = static_cast<uint16_t>(region[1] & 0xFFFF);
        constexpr int kMaxCoord = 16384;
        if (ob0 < -kMaxCoord || ob0 > kMaxCoord) return false;
        if (ob1 < -kMaxCoord || ob1 > kMaxCoord) return false;
        if (ob2 < -kMaxCoord || ob2 > kMaxCoord) return false;
        if (flag != 0) return false;
    }

    // Per-Vtx idempotency match — pass2 caches per-Vtx, so do the same here.
    bool anyApplied = false;
    for (uint32_t i = 0; i < numVtx; i++) {
        uint32_t vtxOff = targetByteOff + i * 16;
        if (!MarkVisited(ctx, CanonicalExtentType::Vertex, vtxOff)) continue;
        anyApplied = true;
        region[i * 4 + 0] = rotate16(region[i * 4 + 0]);
        region[i * 4 + 1] = rotate16(region[i * 4 + 1]);
        region[i * 4 + 2] = rotate16(region[i * 4 + 2]);
        region[i * 4 + 3] = bswap32(region[i * 4 + 3]);
    }
    if (anyApplied) {
        ctx.extents.push_back({targetByteOff,
                                static_cast<uint32_t>(totalBytes),
                                CanonicalExtentType::Vertex});
    }
    return true;
}

// Top-level DL roots get reached via chain entries whose preceding cmd is
// G_DL — record the target byte range so RelocFactory can emit a Fast::
// DisplayList sub-resource. No per-byte fixup is applied (DL cmds are
// u32-correct after pass-1); the extent is purely a marker.
//
// Strict validation: G_DL F3DEX2 is `0xDE 0xPP 0x00 0x00 <w1>` where PP is
// 0 (call) or G_DL_NO_PUSH=0x01 (branch). Reject anything with reserved-bit
// noise so random struct words don't synthesize fake DL roots that
// WalkDLLength then walks into other arrays.
bool ChainRecordDL(uint8_t* fileBase, size_t fileSize,
                   uint32_t targetByteOff, uint32_t w0,
                   ChainFixupCtx& ctx) {
    if (static_cast<size_t>(targetByteOff) >= fileSize) return false;
    // w0 must be exactly G_DL with optional push-flag bit; all other bits
    // zero. Anything else is a false positive — bytes that happen to start
    // with 0xDE.
    if ((w0 & 0x00FEFFFFu) != 0) return false;

    // The target offset itself should hold a plausible DL cmd: high byte of
    // its w0 must be a known F3DEX2 opcode. Cheap content sanity check that
    // catches false positives where the chain target lands in vertex / pad
    // bytes whose first u32 doesn't look like a cmd.
    uint32_t firstWord = *reinterpret_cast<const uint32_t*>(fileBase + targetByteOff);
    uint8_t  firstOp   = static_cast<uint8_t>(firstWord >> 24);
    static constexpr uint8_t kKnownOpcodes[] = {
        0x00,        // G_NOOP
        GBI_VTX,     // 0x01 G_VTX (F3DEX2)
        0x03,        // G_MOVEMEM
        0x05, 0x06,  // G_TRI1, G_QUAD
        0xD7, 0xD8, 0xD9, 0xDA, 0xDB, 0xDC, 0xDD,
        GBI_DL,      // 0xDE
        GBI_ENDDL,   // 0xDF
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
        0xEB, 0xEC, 0xED, 0xEE, 0xEF, GBI_LOADTLUT, 0xF1,
        0xF2, GBI_LOADBLOCK, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA, 0xFB, 0xFC, GBI_SETTIMG, 0xFE, 0xFF,
    };
    bool opcodeOk = false;
    for (uint8_t k : kKnownOpcodes) {
        if (firstOp == k) { opcodeOk = true; break; }
    }
    if (!opcodeOk) return false;

    size_t dlSize = WalkDLLength(fileBase, fileSize, targetByteOff);
    if (dlSize == 0) return false;
    ctx.extents.push_back({targetByteOff,
                            static_cast<uint32_t>(dlSize),
                            CanonicalExtentType::DisplayList});
    return true;
}

void TryChainFixup(uint8_t* fileBase, size_t fileSize,
                   uint32_t slotByteOff, uint32_t targetByteOff,
                   ChainFixupCtx& ctx) {
    if (slotByteOff < 4 ||
        static_cast<size_t>(slotByteOff) + 4 > fileSize ||
        static_cast<size_t>(targetByteOff) >= fileSize) {
        return;
    }
    uint32_t w0 = *reinterpret_cast<const uint32_t*>(fileBase + slotByteOff - 4);
    uint8_t  opcode = static_cast<uint8_t>(w0 >> 24);
    if (opcode == GBI_SETTIMG) {
        ChainFixupSettimg(fileBase, fileSize, slotByteOff, targetByteOff, w0, ctx);
    } else if (opcode == GBI_VTX) {
        if ((slotByteOff & 0x7) != 4) return;  // packed-cmd alignment guard
        ChainFixupVertex(fileBase, fileSize, slotByteOff, targetByteOff, w0, ctx);
    } else if (opcode == GBI_DL) {
        if ((slotByteOff & 0x7) != 4) return;  // packed-cmd alignment guard
        ChainRecordDL(fileBase, fileSize, targetByteOff, w0, ctx);
    } else if (opcode == GBI_MTX) {
        if ((slotByteOff & 0x7) != 4) return;  // packed-cmd alignment guard
        // Strict G_MTX: w0[16:23] must be zero (only param flags in low byte).
        if ((w0 & 0x00FFFF00u) != 0) return;
        if (static_cast<size_t>(targetByteOff) + kMtxBytes > fileSize) return;
        ctx.extents.push_back({targetByteOff, kMtxBytes,
                               CanonicalExtentType::Matrix});
    }
}

void SeedVisitedFromExtents(ChainFixupCtx& ctx,
                            const std::vector<CanonicalExtent>& pass2) {
    for (const auto& e : pass2) {
        if (e.type == CanonicalExtentType::Vertex) {
            uint32_t numVtx = e.size / 16;
            for (uint32_t i = 0; i < numVtx; i++) {
                MarkVisited(ctx, CanonicalExtentType::Vertex, e.offset + i * 16);
            }
        } else if (e.type == CanonicalExtentType::TextureBytes ||
                   e.type == CanonicalExtentType::TextureU16) {
            MarkVisited(ctx, CanonicalExtentType::TextureBytes, e.offset);
            MarkVisited(ctx, CanonicalExtentType::TextureU16,   e.offset);
        }
    }
}

} // anonymous namespace

void RelocWalkAndFixupChains(uint8_t* data, size_t size,
                              uint16_t internStart, uint16_t externStart,
                              const std::vector<uint16_t>& externFileIds,
                              std::vector<RelocInternSlot>& outInternSlots,
                              std::vector<RelocExternSlot>& outExternSlots,
                              std::vector<CanonicalExtent>& outFixupExtents) {
    if (data == nullptr || size < 4) return;

    uint32_t* words = reinterpret_cast<uint32_t*>(data);
    size_t numWords = size / 4;

    ChainFixupCtx ctx{outFixupExtents, {}};
    SeedVisitedFromExtents(ctx, outFixupExtents);

    // --- Internal chain ---
    {
        uint16_t cur = internStart;
        while (cur != 0xFFFF) {
            size_t idx = static_cast<size_t>(cur);
            if (idx >= numWords) break;
            uint32_t slot = words[idx];
            uint16_t next     = static_cast<uint16_t>(slot >> 16);
            uint16_t wordsNum = static_cast<uint16_t>(slot & 0xFFFF);

            uint32_t slotOff   = static_cast<uint32_t>(idx * 4);
            uint32_t targetOff = static_cast<uint32_t>(wordsNum) * 4;

            outInternSlots.push_back({slotOff, targetOff});
            TryChainFixup(data, size, slotOff, targetOff, ctx);

            cur = next;
        }
    }

    // --- External chain ---
    // Each iteration consumes one slot from externFileIds (in order), matching
    // the port's load-time logic.
    {
        uint16_t cur = externStart;
        size_t externIdx = 0;
        while (cur != 0xFFFF) {
            size_t idx = static_cast<size_t>(cur);
            if (idx >= numWords) break;
            uint32_t slot = words[idx];
            uint16_t next     = static_cast<uint16_t>(slot >> 16);
            uint16_t wordsNum = static_cast<uint16_t>(slot & 0xFFFF);

            uint16_t depFileId = 0;
            if (externIdx < externFileIds.size()) {
                depFileId = externFileIds[externIdx];
            }
            externIdx++;

            uint32_t slotOff   = static_cast<uint32_t>(idx * 4);
            uint32_t targetOff = static_cast<uint32_t>(wordsNum) * 4;

            outExternSlots.push_back({slotOff, targetOff, depFileId});
            // Extern targets live in a different file; the chain-driven
            // texture/vertex fixup applies to in-file targets only.

            cur = next;
        }
    }
}

// ---------------------------------------------------------------------------
// AObj EVENT32 stream detection (Phase 2a)
//
// Mirrors port/port_aobj_fixup.cpp's two-phase walker but operates on the
// post-BSWAP32 file blob at extraction time using byte offsets instead of
// runtime pointers.
//
// AObj joints come in two flavours that share the same chain-relocated
// pointer slot in the joint header:
//   - AObjEvent32: command words read as native u32. After Pass-1 BSWAP32
//                  the bytes are already in the layout the parser wants.
//   - AObjEvent16: command words plus event payload read as u16 pairs. To
//                  serve correct u16 access on a LE host the per-word
//                  rotate16 ("figatree halfswap") is required.
//
// The figatree halfswap pass blindly rotate16's every non-chain word. That
// corrupts EVENT32 streams. The port has lived with this by lazily
// un-halfswapping each EVENT32 stream at first parser touch — heuristic
// detection at runtime. This routine does the same heuristic at extraction:
// for every chain-resolved candidate stream head, walk it as EVENT32 and,
// if it validates AND a rotate16-applied alternate walk doesn't validate as
// well (≥2 cmds), record every word index the EVENT32 walk traversed. The
// halfswap pass then leaves those words alone, so the runtime parser finds
// the data already in EVENT32 native form and the lazy un-halfswap helper
// is a no-op.
namespace {

inline uint32_t e32_opcode(uint32_t cmd) { return (cmd >> 25) & 0x7Fu; }
inline uint32_t e32_flags(uint32_t cmd)  { return (cmd >> 15) & 0x3FFu; }

inline int popcount_low(uint32_t v, int firstBit, int count) {
    int c = 0;
    for (int i = 0; i < count; i++) {
        if (v & (1u << (firstBit + i))) c++;
    }
    return c;
}

// Long-form figatree animations rarely exceed a few hundred events; 65536
// u32s = 256 KB of stream data, far beyond any realistic authored
// animation and well short of "walk forever". Mirrors the runtime cap.
constexpr int kE32StreamStepLimit = 65536;

struct E32ScanCtx {
    const uint32_t* words;
    size_t          numWords;
    const std::unordered_map<uint32_t, uint32_t>* slotToTarget;
    uint32_t (*xform)(uint32_t);  // identity for EVENT32-native, rotate16 for swapped probe

    std::vector<uint32_t>        pending;  // word indices visited (only filled if collect=true)
    std::unordered_set<uint32_t> visited;  // head byte offsets in-progress (recursion guard)
    int  total_steps    = 0;
    bool collect        = false;
    bool follow_recurse = false;
};

inline uint32_t xform_identity(uint32_t v) { return v; }

bool ScanEvent32(uint32_t headByteOff, E32ScanCtx& ctx);

bool ScanEvent32Recurse(uint32_t slotByteOff, E32ScanCtx& ctx) {
    if (!ctx.follow_recurse) return true;
    auto it = ctx.slotToTarget->find(slotByteOff);
    if (it == ctx.slotToTarget->end()) return true;  // unresolved/extern token, skip
    return ScanEvent32(it->second, ctx);
}

bool ScanEvent32(uint32_t headByteOff, E32ScanCtx& ctx) {
    if ((headByteOff & 3u) != 0) return false;
    if (headByteOff / 4u >= ctx.numWords) return false;
    if (!ctx.visited.insert(headByteOff).second) return true;  // already scanning this head

    size_t pos = headByteOff / 4u;

    while (true) {
        if (++ctx.total_steps > kE32StreamStepLimit) return false;
        if (pos >= ctx.numWords) return false;

        uint32_t cmd = ctx.xform(ctx.words[pos]);
        if (ctx.collect) ctx.pending.push_back(static_cast<uint32_t>(pos));
        pos++;

        uint32_t opcode = e32_opcode(cmd);
        uint32_t flags  = e32_flags(cmd);

        switch (opcode) {
        case 0:  /* End */
            return true;

        case 1:  /* Jump  [token] */
        case 14: /* SetAnim [token] */
        {
            // The slot following the cmd is a chain-resolved pointer. The
            // chain slot is already protected from halfswap (covered by the
            // chainMask in RelocFigatreeHalfswap), so don't add to pending.
            uint32_t slotByteOff = static_cast<uint32_t>(pos * 4u);
            if (pos >= ctx.numWords) return false;
            pos++;
            if (!ScanEvent32Recurse(slotByteOff, ctx)) return false;
            return true;
        }

        case 2:  /* Wait */
        case 12: /* ANIM_CMD_12 */
        case 15: /* SetFlags */
        case 16: /* ANIM_CMD_16 */
            break;

        case 13: /* SetInterp [token] (no recurse) */
            // Token slot is also a chain slot — chainMask already protects.
            if (pos >= ctx.numWords) return false;
            pos++;
            break;

        case 3: case 4:                      /* SetValBlock, SetVal */
        case 7:                              /* SetTargetRate */
        case 8: case 9:                      /* SetVal0RateBlock, SetVal0Rate */
        case 10: case 11:                    /* SetValAfterBlock, SetValAfter */
        case 17:                             /* ANIM_CMD_17 */
        case 18: case 19: case 20: case 21:  /* SetExtVal* (MObj) */
        {
            int n = popcount_low(flags, 0, 10);
            if (n > 10) return false;
            for (int k = 0; k < n; k++) {
                if (pos >= ctx.numWords) return false;
                if (ctx.collect) ctx.pending.push_back(static_cast<uint32_t>(pos));
                pos++;
            }
            break;
        }

        case 5: case 6:                      /* SetValRate(Block) — value+rate pairs */
        {
            int n = popcount_low(flags, 0, 10);
            if (n > 10) return false;
            for (int k = 0; k < 2 * n; k++) {
                if (pos >= ctx.numWords) return false;
                if (ctx.collect) ctx.pending.push_back(static_cast<uint32_t>(pos));
                pos++;
            }
            break;
        }

        case 22:  /* ANIM_CMD_22 (MObj) — N u32 from flag bits [0..4] */
        {
            int n = popcount_low(flags, 0, 5);
            if (n > 5) return false;
            for (int k = 0; k < n; k++) {
                if (pos >= ctx.numWords) return false;
                if (ctx.collect) ctx.pending.push_back(static_cast<uint32_t>(pos));
                pos++;
            }
            break;
        }

        default:
            return false;  /* invalid opcode — reject the whole stream */
        }
    }
}

bool IsInsideMeshExtent(uint32_t off, const std::vector<CanonicalExtent>& meshExtents) {
    for (const auto& e : meshExtents) {
        switch (e.type) {
        case CanonicalExtentType::Vertex:
        case CanonicalExtentType::TextureBytes:
        case CanonicalExtentType::TextureU16:
        case CanonicalExtentType::DisplayList:
        case CanonicalExtentType::Matrix:
            if (off >= e.offset && off < e.offset + e.size) return true;
            break;
        case CanonicalExtentType::Figatree:
            // The whole-file figatree marker — informational, not a
            // disqualifying region.
            break;
        }
    }
    return false;
}

} // anonymous namespace

std::vector<uint32_t> RelocCollectEvent32WordIndices(
    const uint8_t* data, size_t size,
    const std::vector<RelocInternSlot>& internSlots,
    const std::vector<CanonicalExtent>& meshExtents) {

    std::vector<uint32_t> out;
    if (data == nullptr || size < 8) return out;

    const uint32_t* words = reinterpret_cast<const uint32_t*>(data);
    size_t numWords = size / 4;

    // Slot byte-offset → target byte-offset map for Jump/SetAnim recursion.
    // Token slots in EVENT32 streams ARE chain slots, so the target offset
    // for the recurse comes from the same flat slot list the caller already
    // built during chain decode.
    std::unordered_map<uint32_t, uint32_t> slotToTarget;
    slotToTarget.reserve(internSlots.size());
    for (const auto& s : internSlots) slotToTarget[s.slotOffset] = s.targetOffset;

    // Build the candidate head set. Every intern slot's target is a
    // potential stream head, modulo:
    //   - targets that fall inside an already-classified mesh extent (Vtx,
    //     Tex, DL, Mtx) — those are not EVENT32 streams.
    //   - targets outside the file (defensive, shouldn't happen post-chain-walk).
    std::vector<uint32_t> candidates;
    candidates.reserve(internSlots.size());
    {
        std::unordered_set<uint32_t> seen;
        for (const auto& s : internSlots) {
            if (s.targetOffset / 4u >= numWords) continue;
            if (IsInsideMeshExtent(s.targetOffset, meshExtents)) continue;
            if (seen.insert(s.targetOffset).second) {
                candidates.push_back(s.targetOffset);
            }
        }
    }

    std::unordered_set<uint32_t> protectedWords;

    for (uint32_t headOff : candidates) {
        // Phase 1: walk as native EVENT32 (no recursion — measure validity).
        E32ScanCtx unswap{};
        unswap.words          = words;
        unswap.numWords       = numWords;
        unswap.slotToTarget   = &slotToTarget;
        unswap.xform          = xform_identity;
        unswap.collect        = false;
        unswap.follow_recurse = false;
        if (!ScanEvent32(headOff, unswap)) continue;

        // Phase 2: walk same bytes with rotate16 applied (the EVENT16-as-
        // viewed-by-EVENT32-parser interpretation). If it ALSO validates
        // and reaches >= 2 commands, the stream is genuinely ambiguous —
        // leave it to the halfswap pass. Mirrors the runtime walker's
        // "raw_main.total_steps >= 2 ⇒ reject" heuristic, c6cc310.
        E32ScanCtx swapped{};
        swapped.words          = words;
        swapped.numWords       = numWords;
        swapped.slotToTarget   = &slotToTarget;
        swapped.xform          = rotate16;
        swapped.collect        = false;
        swapped.follow_recurse = false;
        bool swapped_valid = ScanEvent32(headOff, swapped);
        if (swapped_valid && swapped.total_steps >= 2) continue;

        // EVENT32 wins. Re-walk with recursion enabled and pending-collection
        // on so we capture every word covered by the stream and its
        // Jump/SetAnim sub-streams.
        E32ScanCtx full{};
        full.words          = words;
        full.numWords       = numWords;
        full.slotToTarget   = &slotToTarget;
        full.xform          = xform_identity;
        full.collect        = true;
        full.follow_recurse = true;
        if (!ScanEvent32(headOff, full)) {
            // Main stream validated but a sub-stream failed — don't
            // partially protect; reject the whole tree.
            continue;
        }
        for (uint32_t idx : full.pending) protectedWords.insert(idx);
    }

    out.reserve(protectedWords.size());
    for (uint32_t idx : protectedWords) out.push_back(idx);
    return out;
}

std::vector<CanonicalExtent> RelocFigatreeHalfswap(
    uint8_t* data, size_t size,
    const std::vector<RelocInternSlot>& internSlots,
    const std::vector<RelocExternSlot>& externSlots,
    const std::vector<uint32_t>& event32WordIndices) {

    std::vector<CanonicalExtent> extents;
    if (data == nullptr || size < 4) return extents;

    uint32_t* words = reinterpret_cast<uint32_t*>(data);
    size_t numWords = size / 4;

    // Mark every chain slot's word index so we don't halfswap them — the
    // port writes tokens into those words at load time, and a halfswap of
    // a chain-encoded value would corrupt the chain decode (which is fine
    // here because Torch already decoded it, but matches the original
    // figatree behavior bit-for-bit).
    std::vector<uint8_t> skipMask(numWords, 0);
    for (const auto& s : internSlots) {
        size_t idx = s.slotOffset / 4;
        if (idx < numWords) skipMask[idx] = 1;
    }
    for (const auto& s : externSlots) {
        size_t idx = s.slotOffset / 4;
        if (idx < numWords) skipMask[idx] = 1;
    }
    // Phase 2a: EVENT32 stream words also skip halfswap so the runtime
    // parser reads them as native u32 commands without needing the lazy
    // un-halfswap helper.
    for (uint32_t idx : event32WordIndices) {
        if (idx < numWords) skipMask[idx] = 1;
    }

    for (size_t i = 0; i < numWords; i++) {
        if (skipMask[i] == 0) {
            words[i] = rotate16(words[i]);
        }
    }

    extents.push_back({0u, static_cast<uint32_t>(numWords * 4),
                       CanonicalExtentType::Figatree});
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

// Public WalkDLLength used by RelocFactory's Phase 1c-4 sub-DL discovery.
// Body duplicates the anonymous-namespace `WalkDLLength` above to avoid
// namespace-visibility gymnastics — the function is small and changes
// rarely. If you tweak the cap or terminator detection, mirror it above.
size_t WalkDLLength(const uint8_t* data, size_t fileSize, uint32_t startOffset) {
    constexpr size_t kMaxScan = 64 * 1024;
    constexpr uint8_t kEndDl   = 0xDF;  // F3DEX2 G_ENDDL
    size_t offset = startOffset;
    size_t scanned = 0;
    while (offset + 8 <= fileSize && scanned < kMaxScan) {
        uint32_t w0 = *reinterpret_cast<const uint32_t*>(data + offset);
        uint8_t opcode = (w0 >> 24) & 0xFF;
        offset += 8;
        scanned += 8;
        if (opcode == kEndDl) {
            return offset - startOffset;
        }
    }
    return 0;
}

} // namespace SSB64
