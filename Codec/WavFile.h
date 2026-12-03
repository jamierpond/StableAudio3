#pragma once

#include "PatchedPretransform.h"

#include <string>

namespace eacp::SA3Codec
{
bool writeWavFile(const std::string& path,
                  const StereoWaveform& waveform,
                  int sampleRate);

struct WavFileContents
{
    StereoWaveform waveform;
    int sampleRate = 0;
    int channels = 0;
};

// PCM at 16, 24 or 32 bits, or 32-bit float. A mono file comes back with the
// same samples in both channels; more than two channels is an error. Throws
// std::runtime_error naming what it could not read.
WavFileContents readWavFile(const std::string& path);
} // namespace eacp::SA3Codec
