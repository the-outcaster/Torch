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

/**
 * Parsed reloc file data — holds decompressed file contents and relocation metadata.
 *
 * Phase 0b: in addition to canonical-LE data + canonical extents (Phase 0a),
 * the relocation chains are decoded into flat slot lists. mInternSlots and
 * mExternSlots replace the (relocInternOffset, relocExternOffset, externFileIds[])
 * triple — the port no longer walks chains at load time; it iterates the flat
 * lists and registers pointer tokens directly.
 *
 * The chain-driven texture/vertex fixup that ran during the port's load-time
 * chain walk is also applied at extraction; its byte-extents are folded into
 * mCanonicalExtents alongside the Pass-2 ones.
 */
class RelocData : public IParsedData {
public:
    uint32_t mFileId;
    std::vector<RelocInternSlot> mInternSlots;
    std::vector<RelocExternSlot> mExternSlots;
    std::vector<uint8_t> mDecompressedData;
    std::vector<CanonicalExtent> mCanonicalExtents;
    bool mIsFigatree;

    RelocData(uint32_t fileId,
              std::vector<RelocInternSlot> internSlots,
              std::vector<RelocExternSlot> externSlots,
              std::vector<uint8_t> data,
              std::vector<CanonicalExtent> extents, bool isFigatree)
        : mFileId(fileId)
        , mInternSlots(std::move(internSlots))
        , mExternSlots(std::move(externSlots))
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
