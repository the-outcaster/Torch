#pragma once

#include <factories/BaseFactory.h>
#include "RelocByteSwap.h"
#include <vector>
#include <cstdint>

namespace SSB64 {

// ROM layout constants for the US NTSC v1.0 ROM
static constexpr uint32_t RELOC_TABLE_ROM_ADDR   = 0x001AC870;
static constexpr uint32_t RELOC_FILE_COUNT        = 2132;
static constexpr uint32_t RELOC_TABLE_ENTRY_SIZE  = 12;
static constexpr uint32_t RELOC_TABLE_SIZE        = (RELOC_FILE_COUNT + 1) * RELOC_TABLE_ENTRY_SIZE;
static constexpr uint32_t RELOC_DATA_START        = RELOC_TABLE_ROM_ADDR + RELOC_TABLE_SIZE;

// Sub-resource kind matches CanonicalExtentType where applicable so the port
// can route loaded sub-resources to the right LUS factory.
enum class SubResourceKind : uint8_t {
    Vertex       = 0,  // Fast::Vertex (16-byte Vtx records)
    TextureBytes = 1,  // Fast::Texture, Grayscale8bpp placeholder for 4b/8b/32b
    TextureU16   = 2,  // Fast::Texture, RGBA16bpp placeholder for 16b / palette
    DisplayList  = 4,  // Fast::DisplayList with OTR-rewritten cmds (1c-2..1c-4)
    Matrix       = 5,  // Fast::Matrix (64-byte 4x4 fixed-point or float)
};

// One byte range inside the bundle's main blob that has been split out as a
// standalone LUS resource. The port iterates these on load: any intern-slot
// whose target falls in the region is resolved to the sub-resource's data
// pointer instead of `main_blob_base + target_offset`. This is the hook
// modders use to override per-Vtx (and later per-DL / per-Texture) data.
struct SubResourceRegion {
    uint32_t Offset;
    uint32_t Size;
    SubResourceKind Kind;
    std::string Path;   // bundle-relative archive path (e.g. "vtx_0")
};

/**
 * Parsed reloc file data — holds decompressed file contents and relocation metadata.
 *
 * Phase 1a: vertex arrays referenced through the relocation chain or via
 * segment 0x0E inside in-blob DLs are carved out as Vertex sub-resources.
 * mSubResources lists the byte ranges and archive paths so the runtime can
 * register tokens whose pointer targets the sub-resource's data instead of
 * the main blob. This is what makes per-Vtx-array overrides moddable.
 *
 * The chain encoding remains in the data block; the port writes pointer
 * tokens over the slots at load time. Vertex bytes stay in the main blob
 * too (no excision yet) — they're harmless dead bytes there since slots
 * pointing at them now resolve to the sub-resource buffer instead.
 */
class RelocData : public IParsedData {
public:
    uint32_t mFileId;
    std::vector<RelocInternSlot> mInternSlots;
    std::vector<RelocExternSlot> mExternSlots;
    std::vector<SubResourceRegion> mSubResources;
    std::vector<uint8_t> mDecompressedData;
    std::vector<CanonicalExtent> mCanonicalExtents;
    bool mIsFigatree;

    RelocData(uint32_t fileId,
              std::vector<RelocInternSlot> internSlots,
              std::vector<RelocExternSlot> externSlots,
              std::vector<SubResourceRegion> subResources,
              std::vector<uint8_t> data,
              std::vector<CanonicalExtent> extents, bool isFigatree)
        : mFileId(fileId)
        , mInternSlots(std::move(internSlots))
        , mExternSlots(std::move(externSlots))
        , mSubResources(std::move(subResources))
        , mDecompressedData(std::move(data))
        , mCanonicalExtents(std::move(extents))
        , mIsFigatree(isFigatree)
    {}
};

class RelocHeaderExporter : public BaseExporter {
    ExportResult Export(std::ostream& write, std::shared_ptr<IParsedData> data,
                        std::string& entryName, YAML::Node& node,
                        std::string* replacement) override;
};

class RelocBinaryExporter : public BaseExporter {
    ExportResult Export(std::ostream& write, std::shared_ptr<IParsedData> data,
                        std::string& entryName, YAML::Node& node,
                        std::string* replacement) override;
};

class RelocCodeExporter : public BaseExporter {
    ExportResult Export(std::ostream& write, std::shared_ptr<IParsedData> data,
                        std::string& entryName, YAML::Node& node,
                        std::string* replacement) override;
};

class RelocFactory : public BaseFactory {
public:
    std::optional<std::shared_ptr<IParsedData>> parse(std::vector<uint8_t>& buffer,
                                                       YAML::Node& data) override;
    inline std::unordered_map<ExportType, std::shared_ptr<BaseExporter>> GetExporters() override {
        return {
            REGISTER(Header, RelocHeaderExporter)
            REGISTER(Binary, RelocBinaryExporter)
            REGISTER(Code, RelocCodeExporter)
        };
    }
};

} // namespace SSB64
