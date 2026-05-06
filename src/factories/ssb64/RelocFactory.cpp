#include "RelocFactory.h"
#include "RelocByteSwap.h"

#include "Companion.h"
#include "archive/BinaryWrapper.h"
#include "spdlog/spdlog.h"
#include "strhash64/StrHash64.h"

#include <algorithm>
#include <iomanip>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

extern "C" {
#include <libvpk0/vpk0.h>
}

// ============================================================================
//  Torch → .o2r binary export — RelocFile resource v3
// ============================================================================
//
//  Binary format written into the .o2r archive (after the 0x40-byte LUS header):
//
//    u32  file_id
//    u8   is_figatree
//    u32  num_intern_slots
//    repeat: u32 slot_offset, u32 target_offset
//    u32  num_extern_slots
//    repeat: u32 slot_offset, u32 target_offset, u16 dep_file_id
//    u32  num_sub_resources
//    repeat: u32 region_offset, u32 region_size, u8 kind, varstring path
//    u32  num_canonical_extents
//    repeat: u32 offset, u32 size, u8 type
//    u32  decompressed_data_size
//    u8[decompressed_data_size]  decompressed_data
//
//  In addition to the main RelocFile entry, the binary exporter writes one
//  extra archive entry per sub-resource (e.g. <bundle>/vtx_0). Those entries
//  are standalone LUS resources (Fast::Vertex etc.) loaded directly by the
//  port via Ship::ResourceManager.
//
//  Phase 1a: vertex arrays referenced through the chain or via segment 0x0E
//  in-blob DLs are emitted as Fast::Vertex sub-resources; the bridge
//  resolves intern slots whose target falls in a vertex region to the
//  sub-resource pointer instead of the main blob.
//
// ============================================================================

// ----------------------------------------------------------------------------
//  Header exporter (generates C header declarations / OTR path strings)
// ----------------------------------------------------------------------------

ExportResult SSB64::RelocHeaderExporter::Export(std::ostream& write,
                                                 std::shared_ptr<IParsedData> raw,
                                                 std::string& entryName,
                                                 YAML::Node& node,
                                                 std::string* replacement) {
    const auto symbol = GetSafeNode(node, "symbol", entryName);

    if (Companion::Instance->IsOTRMode()) {
        write << "static const ALIGN_ASSET(2) char " << symbol
              << "[] = \"__OTR__" << (*replacement) << "\";\n\n";
        return std::nullopt;
    }

    write << "extern u8 " << symbol << "[];\n";
    return std::nullopt;
}

// ----------------------------------------------------------------------------
//  Code exporter (generates C arrays — for decomp builds, not the port)
// ----------------------------------------------------------------------------

ExportResult SSB64::RelocCodeExporter::Export(std::ostream& write,
                                               std::shared_ptr<IParsedData> raw,
                                               std::string& entryName,
                                               YAML::Node& node,
                                               std::string* replacement) {
    auto symbol = GetSafeNode(node, "symbol", entryName);
    auto offset = GetSafeNode<uint32_t>(node, "offset");
    auto reloc = std::static_pointer_cast<SSB64::RelocData>(raw);

    if (Companion::Instance->IsOTRMode()) {
        write << "static const ALIGN_ASSET(2) char " << symbol
              << "[] = \"__OTR__" << (*replacement) << "\";\n\n";
        return std::nullopt;
    }

    // Emit as a raw u8 array of the decompressed data
    write << "u8 " << symbol << "[] = {\n" << tab_t;
    for (size_t i = 0; i < reloc->mDecompressedData.size(); i++) {
        if ((i % 15 == 0) && i != 0) {
            write << "\n" << tab_t;
        }
        write << "0x" << std::hex << std::setw(2) << std::setfill('0')
              << (int)reloc->mDecompressedData[i] << ", ";
    }
    write << "\n};\n";

    return offset + reloc->mDecompressedData.size();
}

// ----------------------------------------------------------------------------
//  Binary exporter (writes into .o2r archive)
// ----------------------------------------------------------------------------

// Emit one Fast::Matrix sub-resource directly into the current archive.
// LUS's MatrixFactory binary format is 16 little-endian int32 words
// (Mtx_t = int[4][4]). Pass-1 BSWAP32 of the file's 64-byte ROM matrix
// already produces this exact layout: each pair of adjacent N64 int16
// values (intPart[i][2k], intPart[i][2k+1]) ends up packed as one LE int32
// equal to `(intPart[i][2k] << 16) | intPart[i][2k+1]`, which is what
// Torch's standalone MtxBinaryExporter writes. So copying the 64 canonical
// bytes verbatim is byte-equivalent to a from-scratch encode.
static void WriteMatrixSubResource(const std::string& archivePath,
                                    const uint8_t* mtxBytes) {
    LUS::BinaryWriter w;
    BaseExporter::WriteHeader(w, Torch::ResourceType::Matrix, /*version=*/0);
    w.Write((char*)mtxBytes, 64);

    std::ostringstream stream;
    w.Finish(stream);
    auto str = stream.str();
    Companion::Instance->GetCurrentWrapper()->AddFile(
        archivePath,
        std::vector<char>(str.begin(), str.end()));
}

// Emit one Fast::DisplayList sub-resource directly into the current archive.
// The LUS DisplayListFactory binary format is:
//   <0x40-byte OTR header (DisplayList, version 0)>
//   u8   ucode  (UcodeHandlers — ssb64 uses 4 = ucode_f3dex2)
//   pad  to next 8-byte boundary
//   repeat: 8-byte cmds (w0,w1) until G_ENDDL, with OTR-expanded cmds
//          (G_VTX_OTR_HASH etc) followed by an 8-byte hash payload
//
// Phase 1c-2: G_VTX cmds whose target lands in a known Vtx sub-resource
// get rewritten to gsSPVertexOTR(offset_in_sub, n, dest) + 8-byte CRC64
// hash of the sub-resource path. The rest of the DL is copied verbatim;
// G_SETTIMG / G_DL / G_MTX rewriting comes in 1c-3/-4/-5.
static constexpr uint8_t  kUcodeF3DEX2     = 4;
static constexpr uint8_t  kGBI_VTX         = 0x01;
static constexpr uint8_t  kGBI_MTX         = 0xDA;
static constexpr uint8_t  kGBI_SETTIMG     = 0xFD;
static constexpr uint8_t  kGBI_DL          = 0xDE;
static constexpr uint8_t  kGBI_VTX_OTR     = 0x32;  // G_VTX_OTR_HASH
static constexpr uint8_t  kGBI_MTX_OTR     = 0x36;  // G_MTX_OTR
static constexpr uint8_t  kGBI_SETTIMG_OTR = 0x20;  // G_SETTIMG_OTR_HASH
static constexpr uint8_t  kGBI_DL_OTR      = 0x31;  // G_DL_OTR_HASH
static constexpr uint8_t  kFileSegmentId   = 0x0E;

static inline uint32_t LoadU32LE(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void AppendU32LE(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back((uint8_t)(v & 0xFF));
    buf.push_back((uint8_t)((v >> 8) & 0xFF));
    buf.push_back((uint8_t)((v >> 16) & 0xFF));
    buf.push_back((uint8_t)((v >> 24) & 0xFF));
}

// Walk the DL bytes [dlStart, dlStart+dlSize), build a new cmd stream that
// substitutes G_VTX_OTR_HASH for any G_VTX whose target maps to a Vtx
// sub-resource. Returns the rewritten bytes (>= dlSize).
static std::vector<uint8_t> RewriteDisplayListCmds(
    const uint8_t* fileData, uint32_t /*fileSize*/,
    uint32_t dlStart, uint32_t dlSize,
    const std::string& bundlePath,
    const std::unordered_map<uint32_t, uint32_t>& slotToTarget,
    const std::vector<SSB64::SubResourceRegion>& subResources) {

    // Build sub-region tables once. Linear scan per cmd is fine — the typical
    // bundle has well under 100 sub-resources of each kind.
    std::vector<const SSB64::SubResourceRegion*> vtxSubs;
    std::vector<const SSB64::SubResourceRegion*> texSubs;
    std::vector<const SSB64::SubResourceRegion*> dlSubs;
    std::vector<const SSB64::SubResourceRegion*> mtxSubs;
    for (const auto& sub : subResources) {
        if (sub.Kind == SSB64::SubResourceKind::Vertex) vtxSubs.push_back(&sub);
        else if (sub.Kind == SSB64::SubResourceKind::TextureBytes ||
                 sub.Kind == SSB64::SubResourceKind::TextureU16) {
            texSubs.push_back(&sub);
        } else if (sub.Kind == SSB64::SubResourceKind::DisplayList) {
            dlSubs.push_back(&sub);
        } else if (sub.Kind == SSB64::SubResourceKind::Matrix) {
            mtxSubs.push_back(&sub);
        }
    }
    auto findVtxSub = [&](uint32_t targetOff) -> const SSB64::SubResourceRegion* {
        for (const auto* sub : vtxSubs) {
            if (targetOff >= sub->Offset && targetOff < sub->Offset + sub->Size) {
                return sub;
            }
        }
        return nullptr;
    };
    auto findTexSub = [&](uint32_t targetOff) -> const SSB64::SubResourceRegion* {
        for (const auto* sub : texSubs) {
            if (targetOff >= sub->Offset && targetOff < sub->Offset + sub->Size) {
                return sub;
            }
        }
        return nullptr;
    };
    auto findDLSub = [&](uint32_t targetOff) -> const SSB64::SubResourceRegion* {
        // DL sub-resources start exactly at the DL root offset; only an
        // exact match resolves. Sub-DL targets that fall mid-existing-DL
        // don't get rewritten (rare and dangerous to retarget).
        for (const auto* sub : dlSubs) {
            if (targetOff == sub->Offset) return sub;
        }
        return nullptr;
    };
    auto findMtxSub = [&](uint32_t targetOff) -> const SSB64::SubResourceRegion* {
        for (const auto* sub : mtxSubs) {
            if (targetOff == sub->Offset) return sub;  // Mtx always 64-byte
        }
        return nullptr;
    };

    std::vector<uint8_t> rewritten;
    rewritten.reserve(dlSize + dlSize / 4); // upper bound

    uint32_t cmdOff = 0;
    while (cmdOff + 8 <= dlSize) {
        uint32_t w0 = LoadU32LE(fileData + dlStart + cmdOff);
        uint32_t w1 = LoadU32LE(fileData + dlStart + cmdOff + 4);
        uint8_t opcode = static_cast<uint8_t>(w0 >> 24);
        bool rewrote = false;

        // Resolve cmd's w1 target (segment-0x0E or chain slot) once for the
        // opcodes we rewrite — same logic for G_VTX and G_SETTIMG.
        auto resolveTarget = [&]() -> std::optional<uint32_t> {
            if (((w1 >> 24) & 0xFF) == kFileSegmentId) {
                return w1 & 0x00FFFFFFu;
            }
            uint32_t slotByteOff = dlStart + cmdOff + 4;
            auto it = slotToTarget.find(slotByteOff);
            if (it != slotToTarget.end()) return it->second;
            return std::nullopt;
        };

        if (opcode == kGBI_VTX) {
            if (auto target = resolveTarget()) {
                if (auto sub = findVtxSub(*target)) {
                    uint32_t offsetInSub = *target - sub->Offset;
                    // Validate that the cmd's full dispatch range fits
                    // inside the sub-resource. ASan caught this case at
                    // libultraship interpreter.cpp:2268: a chain-driven
                    // G_VTX whose extent was rejected by ChainFixupVertex's
                    // strict validation (e.g. content sanity check failed)
                    // leaves the sub-resource undersized, but Phase 1c-2's
                    // findVtxSub still returns it as a hit. Without this
                    // check the OTR-rewritten cmd dispatches more vertices
                    // than the buffer holds and reads past its end.
                    // Fall through to the seg-0x0E substitution path
                    // (handled in the !rewrote branch below) when the
                    // dispatch overruns; the runtime then resolves through
                    // the parent bundle's ram_dst where the chain walker's
                    // tokenization already covers the full dispatch range.
                    uint32_t numVtx = (w0 >> 12) & 0xFFu;
                    uint32_t dispatchBytes = numVtx * 16u;
                    if (offsetInSub + dispatchBytes <= sub->Size) {
                        // Replace opcode byte with G_VTX_OTR_HASH; preserve n
                        // (bits 12-19) and dest_end (bits 1-7) from the
                        // original w0. The LUS interpreter reads these the
                        // same way.
                        uint32_t newW0 = (static_cast<uint32_t>(kGBI_VTX_OTR) << 24)
                                       | (w0 & 0x00FFFFFFu);
                        uint32_t newW1 = offsetInSub;

                        std::string fullPath = bundlePath + "/" + sub->Path;
                        uint64_t hash = CRC64(fullPath.c_str());

                        AppendU32LE(rewritten, newW0);
                        AppendU32LE(rewritten, newW1);
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash >> 32));
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash & 0xFFFFFFFFu));
                        rewrote = true;
                    }
                }
            }
        } else if (opcode == kGBI_SETTIMG) {
            // PHASE 1c-3 DISABLED: G_SETTIMG OTR rewriting was producing
            // heap-buffer-overflows at GfxDpLoadTlut (ASan-found,
            // interpreter.cpp:3457). The bound texture sub-resource is
            // sized by the static cmd that sized it but a future LOADTLUT/
            // LOADBLOCK can request more bytes than the sub-resource holds
            // — the cross-cmd state means we can't reliably bounds-check
            // at extraction. For now fall through to the seg-0x0E
            // substitution which routes through ram_dst at runtime
            // (texture data is correctly byte-swapped there).
            //
            // Trade-off: textures still EMITTED as sub-resources for
            // modder access, but runtime cmds DON'T resolve through them
            // — modder texture overrides via the OTR-hash path are lost
            // until Phase 1c-3 is re-introduced with a safer sizing
            // strategy (e.g., LOAD-aware sub-resource emission that
            // covers all (offset, byteCount) pairs).
            if (false) {
                if (auto target = resolveTarget()) {
                if (auto sub = findTexSub(*target)) {
                    uint32_t offsetInSub = *target - sub->Offset;
                    // Bounds-check the upcoming LOADBLOCK/LOADTLUT load
                    // against the sub-resource size. ASan caught this case
                    // at GfxDpLoadTlut (interpreter.cpp:3457): a SETTIMG
                    // OTR-rewrite bound a sub-resource that's too small for
                    // a follow-on LOADTLUT's count, the runtime memcpy then
                    // reads past the buffer end. Walk forward up to 8 cmds
                    // looking for a LOAD; if found, compute byteCount and
                    // validate. If the load doesn't fit, fall through to
                    // the seg-0x0E substitution (handled in !rewrote
                    // branch) so the runtime resolves through the parent
                    // bundle's ram_dst.
                    uint32_t loadByteCount = 0;
                    bool foundLoad = false;
                    for (int step = 1; step <= 8; step++) {
                        uint32_t walkOff = cmdOff + step * 8u;
                        if (walkOff + 8u > dlSize) break;
                        uint32_t walkW0 = LoadU32LE(fileData + dlStart + walkOff);
                        uint32_t walkW1 = LoadU32LE(fileData + dlStart + walkOff + 4);
                        uint8_t walkOp = static_cast<uint8_t>(walkW0 >> 24);
                        if (walkOp == 0xF3u) {  // G_LOADBLOCK
                            uint32_t lrs = (walkW1 >> 12) & 0xFFFu;
                            uint32_t numTexels = lrs + 1u;
                            uint32_t siz = (w0 >> 19) & 0x3u;
                            uint32_t bpp = siz == 0 ? 4u : siz == 1 ? 8u : siz == 2 ? 16u : 32u;
                            loadByteCount = (numTexels * bpp + 7u) / 8u;
                            loadByteCount = (loadByteCount + 3u) & ~3u;
                            foundLoad = true; break;
                        }
                        if (walkOp == 0xF0u) {  // G_LOADTLUT
                            uint32_t count = ((walkW1 >> 14) & 0x3FFu) + 1u;
                            loadByteCount = count * 2u;
                            loadByteCount = (loadByteCount + 3u) & ~3u;
                            foundLoad = true; break;
                        }
                        if (walkOp == 0xFDu) break;  // next SETTIMG, abort scan
                    }
                    // If no load was found within the lookahead window, the
                    // upcoming load may be in another sub-DL or further down
                    // the cmd stream. Be conservative: only allow OTR rewrite
                    // when offsetInSub==0 (sub-resource starts EXACTLY at
                    // this target — sized to fit its own load by pass-2).
                    // Mid-buffer SETTIMG bindings without a known byteCount
                    // can read past the end if the upcoming load is larger
                    // than (sub.Size - offsetInSub).
                    bool fits = foundLoad
                        ? (offsetInSub + loadByteCount <= sub->Size)
                        : (offsetInSub == 0);
                    if (fits) {
                        // Replace opcode byte with G_SETTIMG_OTR_HASH; keep fmt
                        // (bits 21-23), siz (bits 19-20), and width-1 encoding
                        // (bits 0-11) from the original w0.
                        uint32_t newW0 = (static_cast<uint32_t>(kGBI_SETTIMG_OTR) << 24)
                                       | (w0 & 0x00FFFFFFu);
                        uint32_t newW1 = offsetInSub;

                        std::string fullPath = bundlePath + "/" + sub->Path;
                        uint64_t hash = CRC64(fullPath.c_str());

                        AppendU32LE(rewritten, newW0);
                        AppendU32LE(rewritten, newW1);
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash >> 32));
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash & 0xFFFFFFFFu));
                        rewrote = true;
                    }
                }
                }
            }
        } else if (opcode == kGBI_DL) {
            // Rewrite only the push variant (call). The branch variant
            // (G_BRANCH_LIST, no-push bit set) hits an assert(0) in the LUS
            // interpreter's G_DL_OTR_HASH handler — leave those verbatim.
            uint32_t pushFlag = (w0 >> 16) & 0x1u;
            if (pushFlag == 0) {
                if (auto target = resolveTarget()) {
                    if (auto sub = findDLSub(*target)) {
                        uint32_t newW0 = static_cast<uint32_t>(kGBI_DL_OTR) << 24;
                        uint32_t newW1 = 0;  // sub-DL starts at offset 0 of resource

                        std::string fullPath = bundlePath + "/" + sub->Path;
                        uint64_t hash = CRC64(fullPath.c_str());

                        AppendU32LE(rewritten, newW0);
                        AppendU32LE(rewritten, newW1);
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash >> 32));
                        AppendU32LE(rewritten, static_cast<uint32_t>(hash & 0xFFFFFFFFu));
                        rewrote = true;
                    }
                }
            }
        } else if (opcode == kGBI_MTX) {
            if (auto target = resolveTarget()) {
                if (auto sub = findMtxSub(*target)) {
                    // Replace opcode byte with G_MTX_OTR; preserve params
                    // (low 8 bits of w0) which the LUS handler reads via
                    // C0(0, 8) ^ G_MTX_PUSH.
                    uint32_t newW0 = (static_cast<uint32_t>(kGBI_MTX_OTR) << 24)
                                   | (w0 & 0x00FFFFFFu);
                    uint32_t newW1 = 0;  // unused for OTR matrix cmd

                    std::string fullPath = bundlePath + "/" + sub->Path;
                    uint64_t hash = CRC64(fullPath.c_str());

                    AppendU32LE(rewritten, newW0);
                    AppendU32LE(rewritten, newW1);
                    AppendU32LE(rewritten, static_cast<uint32_t>(hash >> 32));
                    AppendU32LE(rewritten, static_cast<uint32_t>(hash & 0xFFFFFFFFu));
                    rewrote = true;
                }
            }
        }

        if (!rewrote) {
            // If w1 is at a chain-slot byte offset (the chain walker recorded
            // it as an InternSlot pointing at TargetOffset), the value still
            // holds the on-disk chain encoding `(next<<16)|target_words`. For
            // the parent bundle's load this gets overwritten with a runtime
            // token by the bridge — but the bytes inside a DL sub-resource
            // buffer are a SEPARATE allocation the bridge never touches, so
            // leaving the chain encoding here leaks 0x70xxxxxx-shape values
            // into the interpreter as cmd args, eventually hitting
            // gfx_set_timg_handler_rdp / GfxSpVertex with a bogus pointer.
            //
            // Substitute segment-0x0E + target_byte_offset so the runtime's
            // SegAddr resolves through mSegmentPointers[0x0E] (the game's
            // scene-setup code binds segment 0x0E to the parent bundle's
            // load base before invoking the DL). Only applies when the cmd
            // wasn't OTR-rewritten above (e.g., G_SETTIMG whose target isn't
            // a classified texture sub-resource — palette data, 32bpp images,
            // etc.). Cmds whose w1 is already in segment form pass through
            // unchanged.
            uint32_t outW1 = w1;
            if (((w1 >> 24) & 0xFFu) != kFileSegmentId) {
                uint32_t slotByteOff = dlStart + cmdOff + 4;
                auto it = slotToTarget.find(slotByteOff);
                if (it != slotToTarget.end()) {
                    outW1 = (static_cast<uint32_t>(kFileSegmentId) << 24)
                          | (it->second & 0x00FFFFFFu);
                }
            }
            AppendU32LE(rewritten, w0);
            AppendU32LE(rewritten, outW1);
        }
        cmdOff += 8;
    }
    return rewritten;
}

static void WriteDisplayListSubResource(const std::string& archivePath,
                                         const uint8_t* dlBytes,
                                         uint32_t dlSize) {
    LUS::BinaryWriter w;
    BaseExporter::WriteHeader(w, Torch::ResourceType::DisplayList, /*version=*/0);

    w.Write((int8_t)kUcodeF3DEX2);
    while (w.GetBaseAddress() % 8 != 0) {
        w.Write((int8_t)0);
    }
    w.Write((char*)dlBytes, dlSize);

    std::ostringstream stream;
    w.Finish(stream);
    auto str = stream.str();
    Companion::Instance->GetCurrentWrapper()->AddFile(
        archivePath,
        std::vector<char>(str.begin(), str.end()));
}

// Emit one Fast::Texture sub-resource directly into the current archive.
// Mirrors the v0 binary format ResourceFactoryBinaryTextureV0::ReadResource
// expects:
//   <0x40-byte OTR header (Texture, version 0)>
//   u32  type             (Fast::TextureType — 2=RGBA16bpp, 6=Grayscale8bpp)
//   u32  width
//   u32  height
//   u32  image_data_size
//   u8[image_data_size]   image_bytes
//
// Phase 1b: width/height are placeholders. The actual G_SETTIMG / G_LOADBLOCK
// pair that draws the texture knows the real dimensions; until Phase 1c
// rewrites DL cmds with proper segment-0x06 references, the runtime doesn't
// load these resources, so the dimensions never get consulted.
static void WriteTextureSubResource(const std::string& archivePath,
                                     const uint8_t* texBytes,
                                     uint32_t sizeBytes,
                                     bool isU16) {
    LUS::BinaryWriter w;
    BaseExporter::WriteHeader(w, Torch::ResourceType::Texture, /*version=*/0);

    constexpr uint32_t kTypeRGBA16bpp    = 2;
    constexpr uint32_t kTypeGrayscale8bpp = 6;
    w.Write(isU16 ? kTypeRGBA16bpp : kTypeGrayscale8bpp);

    // Placeholder dims: laid out as a 1-row strip. Phase 1c will substitute
    // real width/height inferred from the originating G_SETTIMG cmd.
    uint32_t bpp = isU16 ? 16u : 8u;
    uint32_t pixels = (sizeBytes * 8u) / bpp;
    if (pixels == 0) pixels = 1;
    w.Write(pixels);
    w.Write((uint32_t)1);

    w.Write(sizeBytes);
    w.Write((char*)texBytes, sizeBytes);

    std::ostringstream stream;
    w.Finish(stream);
    auto str = stream.str();
    Companion::Instance->GetCurrentWrapper()->AddFile(
        archivePath,
        std::vector<char>(str.begin(), str.end()));
}

// Emit one Fast::Vertex sub-resource directly into the current archive.
// Mirrors the binary format ResourceFactoryBinaryVertexV0::ReadResource expects:
//   <0x40-byte OTR header (Vertex, version 0)>
//   u32  num_vtx
//   repeat num_vtx times:
//     int16 ob[3], uint16 flag, int16 tc[2], uint8 cn[4]
//
// The canonical-LE blob already has each vertex in this exact field layout,
// so we read fields straight out of it and the writer (default LE) emits
// them without conversion.
static void WriteVertexSubResource(const std::string& archivePath,
                                    const uint8_t* vtxBytes,
                                    uint32_t numVtx) {
    LUS::BinaryWriter w;
    BaseExporter::WriteHeader(w, Torch::ResourceType::Vertex, /*version=*/0);

    w.Write(numVtx);
    const uint8_t* p = vtxBytes;
    for (uint32_t i = 0; i < numVtx; i++) {
        int16_t  obx  = *reinterpret_cast<const int16_t*>(p + 0);
        int16_t  oby  = *reinterpret_cast<const int16_t*>(p + 2);
        int16_t  obz  = *reinterpret_cast<const int16_t*>(p + 4);
        uint16_t flag = *reinterpret_cast<const uint16_t*>(p + 6);
        int16_t  tc0  = *reinterpret_cast<const int16_t*>(p + 8);
        int16_t  tc1  = *reinterpret_cast<const int16_t*>(p + 10);
        uint8_t  cn0  = p[12], cn1 = p[13], cn2 = p[14], cn3 = p[15];
        w.Write(obx);
        w.Write(oby);
        w.Write(obz);
        w.Write(flag);
        w.Write(tc0);
        w.Write(tc1);
        w.Write(cn0);
        w.Write(cn1);
        w.Write(cn2);
        w.Write(cn3);
        p += 16;
    }

    std::ostringstream stream;
    w.Finish(stream);
    auto str = stream.str();
    Companion::Instance->GetCurrentWrapper()->AddFile(
        archivePath,
        std::vector<char>(str.begin(), str.end()));
}

ExportResult SSB64::RelocBinaryExporter::Export(std::ostream& write,
                                                 std::shared_ptr<IParsedData> raw,
                                                 std::string& entryName,
                                                 YAML::Node& node,
                                                 std::string* replacement) {
    auto reloc = std::static_pointer_cast<SSB64::RelocData>(raw);
    auto writer = LUS::BinaryWriter();

    WriteHeader(writer, Torch::ResourceType::SSB64Reloc, /*version=*/3);

    writer.Write(reloc->mFileId);
    writer.Write((uint8_t)(reloc->mIsFigatree ? 1 : 0));

    writer.Write((uint32_t)reloc->mInternSlots.size());
    for (const auto& s : reloc->mInternSlots) {
        writer.Write(s.slotOffset);
        writer.Write(s.targetOffset);
    }

    writer.Write((uint32_t)reloc->mExternSlots.size());
    for (const auto& s : reloc->mExternSlots) {
        writer.Write(s.slotOffset);
        writer.Write(s.targetOffset);
        writer.Write(s.depFileId);
    }

    writer.Write((uint32_t)reloc->mSubResources.size());
    for (const auto& sub : reloc->mSubResources) {
        writer.Write(sub.Offset);
        writer.Write(sub.Size);
        writer.Write((uint8_t)sub.Kind);
        writer.Write(sub.Path); // varstring (length-prefixed)
    }

    writer.Write((uint32_t)reloc->mCanonicalExtents.size());
    for (const auto& ext : reloc->mCanonicalExtents) {
        writer.Write(ext.offset);
        writer.Write(ext.size);
        writer.Write((uint8_t)ext.type);
    }

    writer.Write((uint32_t)reloc->mDecompressedData.size());
    writer.Write((char*)reloc->mDecompressedData.data(),
                 reloc->mDecompressedData.size());

    writer.Finish(write);

    // Build chain-slot byte-offset lookup once. Used by the DL rewriter to
    // resolve cmd w1's target when w1 holds chain encoding (the common case
    // for ssb64 model DLs whose vertex / texture pointers come from runtime
    // chain rewrites rather than segment-0x0E in-file references).
    std::unordered_map<uint32_t, uint32_t> slotToTarget;
    slotToTarget.reserve(reloc->mInternSlots.size());
    for (const auto& s : reloc->mInternSlots) {
        slotToTarget.emplace(s.slotOffset, s.targetOffset);
    }

    // Emit each sub-resource as a separate archive entry. The bundle's main
    // entry is what the parent Companion writer will store under `replacement`;
    // sub-resources land at `<replacement>/<sub.Path>`.
    for (const auto& sub : reloc->mSubResources) {
        if (sub.Offset + sub.Size > reloc->mDecompressedData.size()) continue;
        std::string archivePath = (*replacement) + "/" + sub.Path;
        const uint8_t* subData = reloc->mDecompressedData.data() + sub.Offset;
        switch (sub.Kind) {
        case SSB64::SubResourceKind::Vertex:
            WriteVertexSubResource(archivePath, subData, sub.Size / 16);
            break;
        case SSB64::SubResourceKind::TextureBytes:
            WriteTextureSubResource(archivePath, subData, sub.Size, /*isU16=*/false);
            break;
        case SSB64::SubResourceKind::TextureU16:
            WriteTextureSubResource(archivePath, subData, sub.Size, /*isU16=*/true);
            break;
        case SSB64::SubResourceKind::DisplayList: {
            // Phase 1c-2/-3/-4: rewrite G_VTX, G_SETTIMG, G_DL cmds that
            // point at known sub-resources to OTR hash forms. Other cmds
            // copy verbatim. Vertex / texture / sub-DL refs are now
            // resolved by hash through Ship::ResourceManager rather than
            // through the chain-token slot in main blob.
            auto rewritten = RewriteDisplayListCmds(
                reloc->mDecompressedData.data(),
                static_cast<uint32_t>(reloc->mDecompressedData.size()),
                sub.Offset, sub.Size,
                *replacement,
                slotToTarget,
                reloc->mSubResources);
            WriteDisplayListSubResource(archivePath,
                                         rewritten.data(),
                                         static_cast<uint32_t>(rewritten.size()));
            break;
        }
        case SSB64::SubResourceKind::Matrix:
            WriteMatrixSubResource(archivePath, subData);
            break;
        }
    }

    return std::nullopt;
}

// ----------------------------------------------------------------------------
//  Factory — parse reloc file from ROM buffer
// ----------------------------------------------------------------------------

std::optional<std::shared_ptr<IParsedData>>
SSB64::RelocFactory::parse(std::vector<uint8_t>& buffer, YAML::Node& node) {
    auto fileId = GetSafeNode<uint32_t>(node, "file_id");

    if (fileId >= RELOC_FILE_COUNT) {
        throw std::runtime_error(
            "SSB64:RELOC file_id " + std::to_string(fileId) + " out of range");
    }

    // --- Read this file's table entry and the next (for computing extern region) ---
    size_t tableOffset = RELOC_TABLE_ROM_ADDR + fileId * RELOC_TABLE_ENTRY_SIZE;
    if (tableOffset + RELOC_TABLE_ENTRY_SIZE * 2 > buffer.size()) {
        throw std::runtime_error("ROM too small to read table entry for file " +
                                  std::to_string(fileId));
    }

    LUS::BinaryReader tableReader(
        reinterpret_cast<char*>(buffer.data() + tableOffset),
        RELOC_TABLE_ENTRY_SIZE * 2);
    tableReader.SetEndianness(Torch::Endianness::Big);

    // Current entry
    uint32_t firstWord = tableReader.ReadUInt32();
    bool isCompressed = (firstWord >> 31) != 0;
    uint32_t dataOffset = firstWord & 0x7FFFFFFF;
    uint16_t relocIntern = tableReader.ReadUInt16();
    uint16_t compressedSizeWords = tableReader.ReadUInt16();
    uint16_t relocExtern = tableReader.ReadUInt16();
    uint16_t decompressedSizeWords = tableReader.ReadUInt16();

    // Next entry (sentinel exists for the last file)
    uint32_t nextFirstWord = tableReader.ReadUInt32();
    uint32_t nextDataOffset = nextFirstWord & 0x7FFFFFFF;

    uint32_t compressedSizeBytes = (uint32_t)compressedSizeWords * 4;
    uint32_t decompressedSizeBytes = (uint32_t)decompressedSizeWords * 4;

    // --- Locate data in ROM ---
    size_t dataRomAddr = RELOC_DATA_START + dataOffset;

    if (dataRomAddr + compressedSizeBytes > buffer.size()) {
        throw std::runtime_error(
            "ROM too small to read file data for file " + std::to_string(fileId));
    }

    const uint8_t* fileData = buffer.data() + dataRomAddr;

    // --- Decompress if VPK0-compressed ---
    std::vector<uint8_t> decompressed;

    if (isCompressed) {
        decompressed.resize(decompressedSizeBytes);

        uint32_t result = vpk0_decode(fileData, compressedSizeBytes,
                                       decompressed.data(), decompressedSizeBytes);
        if (result == 0) {
            throw std::runtime_error(
                "VPK0 decompression failed for file " + std::to_string(fileId) +
                " (compressed=" + std::to_string(compressedSizeBytes) +
                " decompressed=" + std::to_string(decompressedSizeBytes) + ")");
        }

        spdlog::debug("SSB64:RELOC file {} decompressed {} -> {} bytes",
                       fileId, compressedSizeBytes, decompressedSizeBytes);
    } else {
        decompressed.assign(fileData, fileData + decompressedSizeBytes);
    }

    // --- Extract external file ID list ---
    // External file IDs are stored as big-endian u16 values in ROM
    // immediately after the compressed data.
    size_t externRegionStart = dataRomAddr + compressedSizeBytes;
    size_t externRegionEnd = RELOC_DATA_START + nextDataOffset;

    std::vector<uint16_t> externFileIds;

    if (externRegionEnd > externRegionStart && externRegionEnd <= buffer.size()) {
        size_t externBytes = externRegionEnd - externRegionStart;
        size_t numExternIds = externBytes / 2;

        for (size_t i = 0; i < numExternIds; i++) {
            size_t addr = externRegionStart + i * 2;
            uint16_t extId = ((uint16_t)buffer[addr] << 8) | buffer[addr + 1];
            externFileIds.push_back(extId);
        }
    }

    // --- Phase 0a: pass-1 BSWAP32 + pass-2 DL-aware fixups ---
    auto canonicalExtents = SSB64::RelocByteSwapBlob(decompressed.data(),
                                                      decompressed.size());

    // --- Phase 0b: chain decode → flat slot lists + chain-driven fixup ---
    std::vector<SSB64::RelocInternSlot> internSlots;
    std::vector<SSB64::RelocExternSlot> externSlots;
    SSB64::RelocWalkAndFixupChains(decompressed.data(), decompressed.size(),
                                    relocIntern, relocExtern,
                                    externFileIds,
                                    internSlots, externSlots, canonicalExtents);

    // Figatree files (fighter animations / submotions / SCExplainMain) need
    // an additional u16-halfswap applied to every non-chain-slot word so the
    // game's u16-pair reads through u32 casts produce the original BE-ordered
    // values on a little-endian host. Detect via the bundle's virtual path.
    //
    // Phase 2a: before halfswap, scan chain targets for AObj EVENT32 streams.
    // EVENT32 streams want native u32 access — they must be EXEMPT from the
    // halfswap. The detection mirrors port/port_aobj_fixup.cpp's two-phase
    // walker, run once at extraction here instead of lazily per-stream at
    // first parse on the runtime side.
    bool isFigatree = false;
    auto vpathNode = node["vpath"];
    if (vpathNode.IsDefined() && vpathNode.IsScalar()) {
        std::string vpath = vpathNode.as<std::string>();
        if (SSB64::RelocIsFigatreeBundle(vpath)) {
            isFigatree = true;
            auto e32Words = SSB64::RelocCollectEvent32WordIndices(
                decompressed.data(), decompressed.size(),
                internSlots, canonicalExtents);
            auto figExtents = SSB64::RelocFigatreeHalfswap(
                decompressed.data(), decompressed.size(),
                internSlots, externSlots, e32Words);
            for (auto& e : figExtents) {
                canonicalExtents.push_back(e);
            }
        }
    }

    // --- Phase 1c-4 sub-DL discovery ---
    // Top-level DL roots came from chain entries (chain walker). Their cmd
    // streams may call sub-DLs via two encodings:
    //
    //   (a) `G_DL seg=0x0E offset` — direct in-file segment reference. w1's
    //       high byte is 0x0E, low 24 bits are the byte offset.
    //   (b) Chain-encoded slot: when the original ROM stored a G_DL whose
    //       target was assembled by the chain encoder, w1 carries the on-
    //       disk encoding `(next_word << 16) | wordsNum`. high byte is the
    //       top of the next-pointer (almost never 0x0E by coincidence) so
    //       the seg-0x0E filter alone misses every (b) case. Cross-check
    //       the slot's byte offset against the chain walker's InternSlots —
    //       if it's a known chain slot, the target is `targetOffset`.
    //
    // Without (b) handling, sub-DLs reached via chain-encoded G_DL refs
    // never get emitted as sub-resources, so layered .o2r modder overrides
    // can't replace them and the rewriter falls through to a seg-0x0E
    // substitution that round-trips through the parent ram_dst at runtime.
    {
        // Build slot-byte-offset → target-byte-offset map for chain-encoded
        // G_DL detection. Reused below by RewriteDisplayListCmds via local
        // copy; kept here as a separate map to keep the BFS self-contained.
        std::unordered_map<uint32_t, uint32_t> bfsSlotToTarget;
        bfsSlotToTarget.reserve(internSlots.size());
        for (const auto& s : internSlots) {
            bfsSlotToTarget.emplace(s.slotOffset, s.targetOffset);
        }

        std::set<uint32_t> known;
        std::vector<SSB64::CanonicalExtent> queue;
        for (const auto& e : canonicalExtents) {
            if (e.type == SSB64::CanonicalExtentType::DisplayList) {
                if (known.insert(e.offset).second) queue.push_back(e);
            }
        }
        while (!queue.empty()) {
            auto cur = queue.back(); queue.pop_back();
            if (cur.offset >= decompressed.size()) continue;
            size_t end = std::min<size_t>(decompressed.size(),
                                            (size_t)cur.offset + cur.size);
            for (size_t off = cur.offset; off + 8 <= end; off += 8) {
                uint32_t w0 = (uint32_t)decompressed[off]
                            | ((uint32_t)decompressed[off+1] << 8)
                            | ((uint32_t)decompressed[off+2] << 16)
                            | ((uint32_t)decompressed[off+3] << 24);
                uint32_t w1 = (uint32_t)decompressed[off+4]
                            | ((uint32_t)decompressed[off+5] << 8)
                            | ((uint32_t)decompressed[off+6] << 16)
                            | ((uint32_t)decompressed[off+7] << 24);
                uint8_t op = (uint8_t)(w0 >> 24);
                if (op == 0xDE) {  // G_DL
                    uint32_t target = UINT32_MAX;
                    if (((w1 >> 24) & 0xFFu) == 0x0Eu) {
                        // Path (a): direct seg-0x0E + offset.
                        target = w1 & 0x00FFFFFFu;
                    } else {
                        // Path (b): chain-encoded slot. The cmd's w1 byte
                        // position is at off+4 within the parent file; if
                        // it's a known chain slot, follow the resolved
                        // target.
                        auto it = bfsSlotToTarget.find(static_cast<uint32_t>(off + 4));
                        if (it != bfsSlotToTarget.end()) {
                            target = it->second;
                        }
                    }
                    if (target != UINT32_MAX &&
                        target < decompressed.size() &&
                        known.insert(target).second) {
                        size_t dlSize = SSB64::WalkDLLength(
                            decompressed.data(), decompressed.size(), target);
                        if (dlSize > 0) {
                            SSB64::CanonicalExtent ce{
                                target, (uint32_t)dlSize,
                                SSB64::CanonicalExtentType::DisplayList};
                            canonicalExtents.push_back(ce);
                            queue.push_back(ce);
                        }
                    }
                }
                if (op == 0xDF) break;  // G_ENDDL
            }
        }
    }

    // --- Phase 1a/1b: carve sub-resources from canonical extents ---
    // Pass-2 (segment-0x0E DL refs) and the chain-walker both pushed Vertex
    // and Texture extents during the byteswap passes. Dedupe by start offset
    // (a single array / texture can be referenced from multiple cmds), pick
    // the largest size for each unique start, and assign sequential paths.
    std::vector<SSB64::SubResourceRegion> subResources;
    if (!canonicalExtents.empty()) {
        // Helper: merge a list of [start, end) byte ranges into the
        // smallest set of disjoint covering ranges. Two ranges that
        // overlap or touch are coalesced. This is the load-bearing fix
        // for the Phase 1a vertex-stretching bug: a G_VTX cmd can
        // dispatch vertices starting at a non-zero offsetInSub, and if
        // the sub-resource at that offset is too small (because another
        // cmd at a slightly-higher start offset got its own undersized
        // sub-resource) the runtime reads past the buffer end. ASan
        // catch (libultraship/src/fast/interpreter.cpp:2268, GfxSpVertex).
        // Merging overlapping extents into a single sub-resource keeps
        // findVtxSub's first-match behavior correct: any cmd whose
        // (target, n*16) range falls inside the merged sub.Offset/Size
        // window can dispatch without OOB.
        auto mergeRanges = [](const std::vector<std::pair<uint32_t, uint32_t>>& in) {
            std::vector<std::pair<uint32_t, uint32_t>> sorted = in;
            std::sort(sorted.begin(), sorted.end());
            std::vector<std::pair<uint32_t, uint32_t>> out;
            for (const auto& r : sorted) {
                if (!out.empty() && r.first <= out.back().second) {
                    out.back().second = std::max(out.back().second, r.second);
                } else {
                    out.push_back(r);
                }
            }
            return out;
        };

        // Phase 1a — Vtx (with overlap merge)
        std::vector<std::pair<uint32_t, uint32_t>> vtxRanges;
        for (const auto& e : canonicalExtents) {
            if (e.type != SSB64::CanonicalExtentType::Vertex) continue;
            vtxRanges.push_back({e.offset, e.offset + e.size});
        }
        auto vtxMerged = mergeRanges(vtxRanges);
        size_t vtxIdx = 0;
        for (const auto& r : vtxMerged) {
            SSB64::SubResourceRegion sub;
            sub.Offset = r.first;
            sub.Size = r.second - r.first;
            sub.Kind = SSB64::SubResourceKind::Vertex;
            sub.Path = "vtx_" + std::to_string(vtxIdx++);
            subResources.push_back(sub);
        }

        // Phase 1b — Textures (TextureBytes for 4b/8b/32b, TextureU16 for
        // 16b / palette). Merge overlapping ranges separately per kind,
        // then resolve cross-kind overlaps by keeping the kind that
        // dominates on byte coverage (typically TextureBytes for 4b/8b
        // wins over a smaller TextureU16 palette at the same address).
        std::vector<std::pair<uint32_t, uint32_t>> texBytesRanges;
        std::vector<std::pair<uint32_t, uint32_t>> texU16Ranges;
        for (const auto& e : canonicalExtents) {
            if (e.type == SSB64::CanonicalExtentType::TextureBytes) {
                texBytesRanges.push_back({e.offset, e.offset + e.size});
            } else if (e.type == SSB64::CanonicalExtentType::TextureU16) {
                texU16Ranges.push_back({e.offset, e.offset + e.size});
            }
        }
        auto texBytesMerged = mergeRanges(texBytesRanges);
        auto texU16Merged = mergeRanges(texU16Ranges);
        struct TexEmit {
            uint32_t offset;
            uint32_t size;
            SSB64::CanonicalExtentType type;
        };
        std::vector<TexEmit> texEmits;
        for (const auto& r : texBytesMerged) {
            texEmits.push_back({r.first, r.second - r.first,
                                SSB64::CanonicalExtentType::TextureBytes});
        }
        for (const auto& r : texU16Merged) {
            texEmits.push_back({r.first, r.second - r.first,
                                SSB64::CanonicalExtentType::TextureU16});
        }
        // Resolve cross-kind overlaps: keep the larger range, drop the
        // smaller one. (Phase 1c's cmd-context-aware texture rewriter
        // selects format from the actual G_SETTIMG cmd; the sub-resource
        // size just needs to cover the byte range.)
        std::sort(texEmits.begin(), texEmits.end(),
                  [](const TexEmit& a, const TexEmit& b) { return a.offset < b.offset; });
        std::vector<TexEmit> texDeduped;
        for (const auto& e : texEmits) {
            if (!texDeduped.empty() &&
                e.offset < texDeduped.back().offset + texDeduped.back().size) {
                if (e.size > texDeduped.back().size) {
                    texDeduped.back() = e;
                }
            } else {
                texDeduped.push_back(e);
            }
        }
        size_t texIdx = 0;
        for (const auto& e : texDeduped) {
            SSB64::SubResourceRegion sub;
            sub.Offset = e.offset;
            sub.Size = e.size;
            sub.Kind = (e.type == SSB64::CanonicalExtentType::TextureU16)
                ? SSB64::SubResourceKind::TextureU16
                : SSB64::SubResourceKind::TextureBytes;
            sub.Path = "tex_" + std::to_string(texIdx++);
            subResources.push_back(sub);
        }

        // Phase 1c-1 — DisplayList. DL extents come from segment-0x0E G_DL
        // refs in stored DLs (pass-2) plus chain entries whose preceding
        // cmd is G_DL (chain walker). Dedupe by offset; the longer extent
        // wins (a DL might be reached via a SHORTER prefix and a longer
        // path through G_BRANCH_LIST — keep the maximum so the sub-resource
        // covers the full reachable cmd stream).
        std::map<uint32_t, uint32_t> uniqueDL;
        for (const auto& e : canonicalExtents) {
            if (e.type != SSB64::CanonicalExtentType::DisplayList) continue;
            auto& slot = uniqueDL[e.offset];
            if (e.size > slot) slot = e.size;
        }
        size_t dlIdx = 0;
        for (const auto& kv : uniqueDL) {
            SSB64::SubResourceRegion sub;
            sub.Offset = kv.first;
            sub.Size = kv.second;
            sub.Kind = SSB64::SubResourceKind::DisplayList;
            sub.Path = "dlist_" + std::to_string(dlIdx++);
            subResources.push_back(sub);
        }

        // Phase 1d — Matrix. All Mtx are exactly 64 bytes; dedupe by start
        // offset, ignore reported size (the canonical extent always carries
        // 64 anyway).
        std::set<uint32_t> uniqueMtx;
        for (const auto& e : canonicalExtents) {
            if (e.type != SSB64::CanonicalExtentType::Matrix) continue;
            uniqueMtx.insert(e.offset);
        }
        size_t mtxIdx = 0;
        for (uint32_t offset : uniqueMtx) {
            SSB64::SubResourceRegion sub;
            sub.Offset = offset;
            sub.Size = 64;
            sub.Kind = SSB64::SubResourceKind::Matrix;
            sub.Path = "mtx_" + std::to_string(mtxIdx++);
            subResources.push_back(sub);
        }
    }

    return std::make_shared<SSB64::RelocData>(
        fileId,
        std::move(internSlots), std::move(externSlots),
        std::move(subResources),
        std::move(decompressed),
        std::move(canonicalExtents), isFigatree);
}
