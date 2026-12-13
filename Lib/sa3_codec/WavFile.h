#pragma once

#include "PatchedPretransform.h"

#include <ea_data_structures/Structures/Vector.h>

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace eacp::SA3Codec
{
EA::Vector<std::uint8_t> encodeWavBytes(const StereoWaveform& waveform,
                                        int sampleRate);

bool writeWavFile(const std::string& path,
                  const StereoWaveform& waveform,
                  int sampleRate);

struct WavFileContents
{
    StereoWaveform waveform;
    int sampleRate = 0;
    int channels = 0;
};

WavFileContents decodeWavBytes(std::span<const std::uint8_t> bytes,
                               std::string_view sourceName = "WAV bytes");

// PCM at 16, 24 or 32 bits, or 32-bit float. A mono file comes back with the
// same samples in both channels; more than two channels is an error. Throws
// std::runtime_error naming what it could not read.
WavFileContents readWavFile(const std::string& path);
} // namespace eacp::SA3Codec
