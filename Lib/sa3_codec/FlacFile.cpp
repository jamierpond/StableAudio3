#include "FlacFile.h"

#include <choc/audio/choc_AudioFileFormat_FLAC.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace eacp::SA3Codec
{
namespace
{
constexpr auto monoChannelCount = std::uint32_t {1};
constexpr auto stereoChannelCount = std::uint32_t {2};
constexpr auto leftChannelIndex = std::uint32_t {0};
constexpr auto rightChannelIndex = std::uint32_t {1};
constexpr auto firstFrameIndex = std::uint64_t {0};
constexpr auto normalizedSampleMin = -1.0f;
constexpr auto normalizedSampleMax = 1.0f;

struct FlacStreamSpec
{
    int sampleRate = 0;
    std::uint32_t frameCount = 0;
};

struct DecodedFlacBuffer
{
    choc::buffer::ChannelArrayBuffer<float> frames;
    std::uint32_t channelCount = 0;
};

choc::buffer::ChannelArrayBuffer<float>
    buildClampedStereoBuffer(const StereoWaveform& waveform,
                             const FlacStreamSpec& spec)
{
    auto buffer = choc::buffer::ChannelArrayBuffer<float> {stereoChannelCount,
                                                           spec.frameCount};

    for (auto frameIndex = std::uint32_t {0}; frameIndex < spec.frameCount;
         ++frameIndex)
    {
        const auto sampleIndex = static_cast<std::size_t>(frameIndex);
        const auto leftSample = std::clamp(
            waveform.left[sampleIndex], normalizedSampleMin, normalizedSampleMax);
        const auto rightSample = std::clamp(
            waveform.right[sampleIndex], normalizedSampleMin, normalizedSampleMax);
        buffer.getSample(leftChannelIndex, frameIndex) = leftSample;
        buffer.getSample(rightChannelIndex, frameIndex) = rightSample;
    }

    return buffer;
}

choc::audio::AudioFileProperties
    buildStereoFlacProperties(const FlacStreamSpec& spec)
{
    auto properties = choc::audio::AudioFileProperties {};
    properties.sampleRate = static_cast<double>(spec.sampleRate);
    properties.numChannels = stereoChannelCount;
    properties.bitDepth = choc::audio::BitDepth::int16;
    properties.numFrames = static_cast<std::uint64_t>(spec.frameCount);
    return properties;
}

EA::Vector<std::uint8_t> extractStreamBytes(const std::ostringstream& stream)
{
    const auto text = stream.str();
    auto bytes = EA::Vector<std::uint8_t> {};
    bytes.reserve(static_cast<int>(text.size()));

    for (const auto character: text)
    {
        bytes.add(static_cast<std::uint8_t>(character));
    }

    return bytes;
}

StereoWaveform copyDecodedBufferToStereoWaveform(const DecodedFlacBuffer& decoded)
{
    const auto frameCount = static_cast<std::size_t>(decoded.frames.getNumFrames());
    const auto sourceRightChannel = decoded.channelCount == stereoChannelCount
                                        ? rightChannelIndex
                                        : leftChannelIndex;

    auto waveform = StereoWaveform {};
    waveform.left.resize(frameCount);
    waveform.right.resize(frameCount);

    for (auto index = std::size_t {0}; index < frameCount; ++index)
    {
        const auto frameIndex = static_cast<std::uint32_t>(index);
        waveform.left[index] =
            decoded.frames.getSample(leftChannelIndex, frameIndex);
        waveform.right[index] =
            decoded.frames.getSample(sourceRightChannel, frameIndex);
    }

    return waveform;
}

bool hasSupportedChannelCount(const choc::audio::AudioFileProperties& properties)
{
    return properties.numChannels >= monoChannelCount
           && properties.numChannels <= stereoChannelCount;
}
} // namespace

EA::Vector<std::uint8_t> encodeFlacBytes(const StereoWaveform& waveform,
                                         int sampleRate)
{
    const auto sampleCount = std::min(waveform.left.size(), waveform.right.size());

    if (sampleCount > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::runtime_error {"FLAC frame count exceeds 32-bit buffer limit"};
    }

    const auto spec = FlacStreamSpec {
        .sampleRate = sampleRate,
        .frameCount = static_cast<std::uint32_t>(sampleCount),
    };
    auto stream = std::make_shared<std::ostringstream>(std::ios::binary);
    auto format = choc::audio::FLACAudioFileFormat<true> {};
    auto writer = format.createWriter(stream, buildStereoFlacProperties(spec));

    if (writer == nullptr)
    {
        throw std::runtime_error {"Could not create FLAC encoder for stereo audio"};
    }

    if (spec.frameCount > 0)
    {
        const auto buffer = buildClampedStereoBuffer(waveform, spec);

        if (!writer->appendFrames(buffer.getView()))
        {
            throw std::runtime_error {"Could not append frames to FLAC encoder"};
        }
    }

    if (!writer->flush())
    {
        throw std::runtime_error {"Could not flush FLAC encoder"};
    }

    // Destroying the writer finishes the libflac stream and writes STREAMINFO.
    writer.reset();
    return extractStreamBytes(*stream);
}

WavFileContents decodeFlacBytes(std::span<const std::uint8_t> bytes,
                                std::string_view sourceName)
{
    const auto label = std::string {sourceName};
    const auto rawData = reinterpret_cast<const char*>(bytes.data());
    auto stream = std::make_shared<std::istringstream>(
        std::string {rawData, bytes.size()}, std::ios::binary);
    auto format = choc::audio::FLACAudioFileFormat<false> {};
    auto reader = format.createReader(stream);

    if (reader == nullptr)
    {
        throw std::runtime_error {label + " is not a valid FLAC stream"};
    }

    const auto properties = reader->getProperties();

    if (!hasSupportedChannelCount(properties))
    {
        throw std::runtime_error {label + " has "
                                  + std::to_string(properties.numChannels)
                                  + " channels; only mono and stereo are read"};
    }

    if (properties.numFrames > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::runtime_error {label
                                  + " frame count exceeds 32-bit buffer limit"};
    }

    const auto frameCount = static_cast<std::uint32_t>(properties.numFrames);
    auto decoded = DecodedFlacBuffer {
        .frames = choc::buffer::ChannelArrayBuffer<float> {properties.numChannels,
                                                           frameCount},
        .channelCount = properties.numChannels,
    };

    if (frameCount > 0
        && !reader->readFrames(firstFrameIndex, decoded.frames.getView()))
    {
        throw std::runtime_error {"Could not decode FLAC frames from " + label};
    }

    return {
        .waveform = copyDecodedBufferToStereoWaveform(decoded),
        .sampleRate = static_cast<int>(properties.sampleRate),
        .channels = static_cast<int>(properties.numChannels),
    };
}
} // namespace eacp::SA3Codec
