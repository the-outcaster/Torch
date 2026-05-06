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

// Fighter-figatree u16 halfswap.
// Applies rotate16 to every u32 word in the blob whose chain-entry status is
// 0 (i.e. NOT a slot in either the internal or external relocation chain).
// The chain encoding is decoded non-destructively — the chain words are
// preserved unchanged so the port's load-time chain walker still finds them.
//
// Mutates the blob in place. Returns a single CanonicalExtent of type
// Figatree spanning the file (port uses this purely as a load-time marker;
// see RelocFigatreeHalfswap rationale in the port comment).
std::vector<CanonicalExtent> RelocFigatreeHalfswap(
    uint8_t* data, size_t size,
    uint16_t relocInternOffset,
    uint16_t relocExternOffset);

// Predicate: does this archive path identify a file that needs the figatree
// halfswap? Mirrors port/bridge/lbreloc_bridge.cpp:portRelocIsFighterFigatreeFile.
//   path = e.g. "reloc_animations/FTMarioAnimWait", "reloc_scene/SCExplainMain".
bool RelocIsFigatreeBundle(const std::string& path);

} // namespace SSB64
