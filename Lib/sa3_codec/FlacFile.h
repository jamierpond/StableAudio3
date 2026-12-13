#pragma once

#include "PatchedPretransform.h"
#include "WavFile.h"

#include <ea_data_structures/Structures/Vector.h>

#include <cstdint>
#include <span>
#include <string_view>

namespace eacp::SA3Codec
{
EA::Vector<std::uint8_t> encodeFlacBytes(const StereoWaveform& waveform,
                                         int sampleRate);

WavFileContents decodeFlacBytes(std::span<const std::uint8_t> bytes,
                                std::string_view sourceName = "FLAC bytes");
} // namespace eacp::SA3Codec
