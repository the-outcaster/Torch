#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace SSB64 {

// Byte-extents that Torch already canonicalized at extraction time.
// The port's load-time bridge enumerates these and seeds its idempotency
// tracking sets so the runtime lazy fixup hooks (portRelocFixupVertexAtRuntime,
// portRelocFixupTextureAtRuntime) do not re-apply byte-swaps to bytes that
// already arrived in canonical host byte order.
//
// The encoding mirrors the per-region fixup types in the original
// port/bridge/lbreloc_byteswap.cpp Pass-2 walker.
enum class CanonicalExtentType : uint8_t {
    Vertex       = 0,  // per-Vtx (16 bytes) rotate16+BSWAP-byte4 already done
    TextureBytes = 1,  // 4bpp/8bpp texel BSWAP32 already done
    TextureU16   = 2,  // 16bpp / palette BSWAP32 already done
    Figatree     = 3,  // u16 halfswap already applied to non-chain words (range)
    DisplayList  = 4,  // marker for DL byte range — no per-byte fixup, just extent
    Matrix       = 5,  // marker for 64-byte Mtx range — pass-1 layout matches LUS
};

struct CanonicalExtent {
    uint32_t offset;
    uint32_t size;
    CanonicalExtentType type;
};

// Pass 1: blanket u32 BSWAP across the entire blob.
// Pass 2: walk the now-native-endian display-list commands and emit targeted
//         per-region fixups for vertex arrays, 4/8/16bpp texture data, and
//         palettes referenced via segment 0x0E inside the file.
//
// Mutates the blob in place. Returns the list of byte ranges that got Pass-2
// targeted fixups (Vertex / TextureBytes / TextureU16) so the runtime can
// register them as already-fixed.
//
// Mirrors port/bridge/lbreloc_byteswap.cpp:portRelocByteSwapBlob; preserves
// behavior bit-exactly modulo idempotency tracking (which is unnecessary at
// extraction time because the pass runs once per file).
std::vector<CanonicalExtent> RelocByteSwapBlob(uint8_t* data, size_t size);

// One flat reloc slot — a 4-byte position in the data where the port will
// write a u32 token whose resolved pointer is `data_base + targetOffset`.
struct RelocInternSlot {
    uint32_t slotOffset;     // bytes from data start
    uint32_t targetOffset;   // bytes from data start
};

// One extern reloc slot — same as intern but the target lives in a different
// reloc bundle. depFileId is the SSB64 file_id of that bundle (0..2131).
// The runtime maps depFileId → archive path via gRelocFileTable just like
// today; only the chain decoding moves to extraction time.
struct RelocExternSlot {
    uint32_t slotOffset;     // bytes from data start
    uint32_t targetOffset;   // bytes from data start of dep bundle
    uint16_t depFileId;
};

// Walk the internal and external relocation chains, decode them into flat
// slot lists, and apply the chain-driven texture / vertex fixup that mirrors
// port/bridge/lbreloc_byteswap.cpp:portRelocFixupTextureFromChain.
//
// On entry: data is post Pass-1 + Pass-2. The chain encoding is still in the
// data words (each chain slot stores `(next_offset << 16) | target_offset` in
// u32-word units), and this function reads them.
//
// On exit: outInternSlots and outExternSlots contain the decoded flat lists.
// The chain words themselves are LEFT UNCHANGED in the data — the port will
// overwrite them with tokens at load time. Per-region fixups for chain-
// resolved vertex/texture targets are applied to the data and appended to
// outFixupExtents.
//
// internStart / externStart are u32-word offsets (0xFFFF = empty chain),
// matching the on-ROM RelocFile header semantics.
void RelocWalkAndFixupChains(uint8_t* data, size_t size,
                              uint16_t internStart, uint16_t externStart,
                              const std::vector<uint16_t>& externFileIds,
                              std::vector<RelocInternSlot>& outInternSlots,
                              std::vector<RelocExternSlot>& outExternSlots,
                              std::vector<CanonicalExtent>& outFixupExtents);

// Phase 2a: detect AObj EVENT32 streams in a figatree-bundle blob.
//
// For each chain-resolved candidate target (intern slot target_offset that
// doesn't already classify as Vtx/Tex/DL/Mtx mesh data), attempt the same
// two-phase walker the runtime helper port_aobj_event32_unhalfswap_stream
// uses: validate as native EVENT32, reject if a rotate16-applied probe also
// validates with >= 2 commands.
//
// Returns the u32 word indices (file_byte_offset / 4) of every word that
// belongs to a validated EVENT32 stream — those words are in EVENT32 native
// layout already (post-Pass-1 BSWAP32), so they should be EXEMPT from the
// figatree u16 halfswap. The runtime parser then reads them as u32 commands
// directly without needing the lazy un-halfswap helper.
//
// The blob is read but NOT modified.
std::vector<uint32_t> RelocCollectEvent32WordIndices(
    const uint8_t* data, size_t size,
    const std::vector<RelocInternSlot>& internSlots,
    const std::vector<CanonicalExtent>& meshExtents);

// Fighter-figatree u16 halfswap.
// Applies rotate16 to every u32 word in the blob whose byte offset is NOT a
// chain slot AND not part of a validated EVENT32 stream (per the supplied
// word-index list — pass an empty vector to halfswap blindly as before).
//
// Mutates the blob in place. Returns a single Figatree extent spanning the
// whole file as an informational marker.
std::vector<CanonicalExtent> RelocFigatreeHalfswap(
    uint8_t* data, size_t size,
    const std::vector<RelocInternSlot>& internSlots,
    const std::vector<RelocExternSlot>& externSlots,
    const std::vector<uint32_t>& event32WordIndices);

// Predicate: does this archive path identify a file that needs the figatree
// halfswap? Mirrors port/bridge/lbreloc_bridge.cpp:portRelocIsFighterFigatreeFile.
//   path = e.g. "reloc_animations/FTMarioAnimWait", "reloc_scene/SCExplainMain".
bool RelocIsFigatreeBundle(const std::string& path);

// Walk an F3DEX2 display-list cmd stream from `startOffset` until G_ENDDL or
// out-of-bounds (capped at 64 KB). Returns 0 if no terminator is found within
// the cap; otherwise the byte length of the DL including the G_ENDDL command.
// Used by Phase 1c-4's sub-DL discovery to size carved-out DL sub-resources.
size_t WalkDLLength(const uint8_t* data, size_t fileSize, uint32_t startOffset);

} // namespace SSB64
