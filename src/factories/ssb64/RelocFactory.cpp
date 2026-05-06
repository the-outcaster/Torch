#include "RelocFactory.h"
#include "RelocByteSwap.h"

#include "Companion.h"
#include "spdlog/spdlog.h"

#include <iomanip>
#include <stdexcept>

extern "C" {
#include <libvpk0/vpk0.h>
}

// ============================================================================
//  Torch → .o2r binary export — RelocFile resource v2
// ============================================================================
//
//  Binary format written into the .o2r archive (after the 0x40-byte LUS header):
//
//    u32  file_id
//    u8   is_figatree              (1 if the figatree halfswap was applied)
//    u32  num_intern_slots
//    repeat: u32 slot_offset, u32 target_offset           (both in bytes)
//    u32  num_extern_slots
//    repeat: u32 slot_offset, u32 target_offset, u16 dep_file_id
//    u32  num_canonical_extents
//    repeat: u32 offset, u32 size, u8 type                (CanonicalExtentType)
//    u32  decompressed_data_size
//    u8[decompressed_data_size]  decompressed_data        (canonical host-LE)
//
//  Phase 0b: pass-1 BSWAP32, pass-2 DL-aware fixups, the chain-walk-driven
//  texture/vertex fixup, and (for figatree bundles only) the u16 halfswap
//  have all been applied at extraction time. The reloc chains are decoded
//  into flat slot lists; the port walks those directly and writes tokens
//  into the recorded slot offsets at load time without any chain decoding.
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

ExportResult SSB64::RelocBinaryExporter::Export(std::ostream& write,
                                                 std::shared_ptr<IParsedData> raw,
                                                 std::string& entryName,
                                                 YAML::Node& node,
                                                 std::string* replacement) {
    auto reloc = std::static_pointer_cast<SSB64::RelocData>(raw);
    auto writer = LUS::BinaryWriter();

    WriteHeader(writer, Torch::ResourceType::SSB64Reloc, /*version=*/2);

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
    bool isFigatree = false;
    auto vpathNode = node["vpath"];
    if (vpathNode.IsDefined() && vpathNode.IsScalar()) {
        std::string vpath = vpathNode.as<std::string>();
        if (SSB64::RelocIsFigatreeBundle(vpath)) {
            isFigatree = true;
            auto figExtents = SSB64::RelocFigatreeHalfswap(
                decompressed.data(), decompressed.size(),
                internSlots, externSlots);
            for (auto& e : figExtents) {
                canonicalExtents.push_back(e);
            }
        }
    }

    return std::make_shared<SSB64::RelocData>(
        fileId,
        std::move(internSlots), std::move(externSlots),
        std::move(decompressed),
        std::move(canonicalExtents), isFigatree);
}
