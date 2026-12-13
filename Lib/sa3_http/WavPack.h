#pragma once

#include <sa3_codec/WavFile.h>

#include <eacp/Core/Utils/Zip.h>
#include <ea_data_structures/Structures/Vector.h>

#include <cstdint>
#include <span>
#include <string_view>

namespace eacp::SA3Http
{
inline constexpr auto wavPackGzipContentType =
    std::string_view {"application/x-sa3-wav-pack+gzip"};
inline constexpr auto wavPackFormatVersion = std::uint32_t {1};

struct PackedWavClip
{
    std::uint64_t seed = 0;
    int sampleRate = 0;
    EA::Vector<std::uint8_t> wavBytes;
};

PackedWavClip encodeWaveformToPackedClip(const SA3Codec::StereoWaveform& waveform,
                                         int sampleRate,
                                         std::uint64_t seed);

SA3Codec::WavFileContents decodeWaveformFromPackedClip(const PackedWavClip& clip);

EA::Vector<std::uint8_t> packWavArray(std::span<const PackedWavClip> clips);

EA::Vector<PackedWavClip> unpackWavArray(std::span<const std::uint8_t> packedBytes);

EA::Vector<std::uint8_t> packWavArrayGzip(std::span<const PackedWavClip> clips,
                                          Zip::Level level = Zip::Level::fastest);

EA::Vector<PackedWavClip>
    unpackWavArrayGzip(std::span<const std::uint8_t> gzippedBytes);
} // namespace eacp::SA3Http
