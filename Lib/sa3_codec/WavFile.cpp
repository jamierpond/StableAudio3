#include "WavFile.h"

#include <ea_data_structures/Structures/Vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace eacp::SA3Codec
{
namespace
{
constexpr auto fourCharacterCodeByteCount = std::size_t {4};
constexpr auto riffWaveHeaderByteCount = std::size_t {12};
constexpr auto riffWaveTagByteOffset = std::size_t {8};
constexpr auto chunkHeaderByteCount = std::size_t {8};
constexpr auto chunkSizeByteOffset = std::size_t {4};

constexpr auto minimumFormatChunkByteCount = std::size_t {16};
constexpr auto extensibleFormatChunkByteCount = std::size_t {26};
constexpr auto formatChannelsByteOffset = std::size_t {2};
constexpr auto formatSampleRateByteOffset = std::size_t {4};
constexpr auto formatBitsPerSampleByteOffset = std::size_t {14};
constexpr auto extensibleSubformatByteOffset = std::size_t {24};

constexpr auto uint16ByteCount = std::size_t {2};
constexpr auto uint32ByteCount = std::size_t {4};
constexpr auto bitsPerByte = 8;
constexpr auto int32BitWidth = 32;
constexpr auto singleByteBitMask = std::uint32_t {0xFF};
constexpr auto oddChunkAlignmentMask = std::size_t {1};

constexpr auto waveFormatPcm = 1;
constexpr auto waveFormatIeeeFloat = 3;
constexpr auto waveFormatExtensible = 0xFFFE;

constexpr auto pcm16BitDepth = 16;
constexpr auto pcm24BitDepth = 24;
constexpr auto pcm32BitDepth = 32;
constexpr auto float32BitDepth = 32;
constexpr auto stereoChannelCount = 2;

constexpr auto supportedPcmBitDepths =
    std::to_array<int>({pcm16BitDepth, pcm24BitDepth, pcm32BitDepth});

constexpr auto normalizedSampleMin = -1.f;
constexpr auto normalizedSampleMax = 1.f;
constexpr auto pcm16MaxMagnitude = 32767.f;
constexpr auto int32SignScale = 2147483648.0;

constexpr auto riffChunkBaseSizeWithoutData = std::uint32_t {36};
constexpr auto pcmFormatChunkPayloadSize = std::uint32_t {16};
constexpr auto pcm16WavHeaderByteCount = std::size_t {44};

struct WavByteSlice
{
    std::span<const std::uint8_t> bytes;
};

struct RiffChunkCursor
{
    WavByteSlice fileBytes;
    std::size_t offset = riffWaveHeaderByteCount;
};

struct RiffChunkView
{
    std::string_view identifier;
    WavByteSlice body;
};

struct WavFormatInfo
{
    int audioFormat = 0;
    int channels = 0;
    int sampleRate = 0;
    int bitsPerSample = 0;
};

struct ParsedWavChunks
{
    std::optional<WavFormatInfo> format;
    std::optional<WavByteSlice> data;
};

struct Pcm16WavLayout
{
    std::size_t sampleCount = 0;
    int sampleRate = 0;
};

struct FourCharacterCode
{
    std::string_view text;
};

struct LittleEndianWord32
{
    std::uint32_t value = 0;
};

struct LittleEndianWord16
{
    std::uint16_t value = 0;
};

struct NormalizedAudioSample
{
    float value = 0.f;
};

EA::Vector<std::uint8_t> readBinaryFileBytes(const std::string& path)
{
    auto file = std::ifstream {path, std::ios::binary};

    if (!file.is_open())
        throw std::runtime_error("Could not open " + path);

    auto bytes = EA::Vector<std::uint8_t> {};
    bytes.assign(std::istreambuf_iterator<char> {file},
                 std::istreambuf_iterator<char> {});
    return bytes;
}

std::string_view readFourCharacterCode(WavByteSlice slice)
{
    const auto chars = reinterpret_cast<const char*>(slice.bytes.data());
    return {chars, fourCharacterCodeByteCount};
}

std::uint32_t readLittleEndianUint(WavByteSlice slice)
{
    auto value = std::uint32_t {};

    for (auto index = std::size_t {}; index < slice.bytes.size(); ++index)
    {
        const auto byteValue = static_cast<std::uint32_t>(slice.bytes[index]);
        const auto bitShift = static_cast<int>(index) * bitsPerByte;
        value |= byteValue << bitShift;
    }

    return value;
}

bool hasRiffWaveSignature(WavByteSlice fileBytes)
{
    if (fileBytes.bytes.size() < riffWaveHeaderByteCount)
        return false;

    const auto riffTag = readFourCharacterCode(fileBytes);
    const auto waveSlice =
        WavByteSlice {fileBytes.bytes.subspan(riffWaveTagByteOffset)};
    const auto waveTag = readFourCharacterCode(waveSlice);
    return riffTag == "RIFF" && waveTag == "WAVE";
}

std::optional<RiffChunkView> advanceRiffChunk(RiffChunkCursor& cursor)
{
    if (cursor.offset + chunkHeaderByteCount > cursor.fileBytes.bytes.size())
        return std::nullopt;

    const auto chunkBytes = cursor.fileBytes.bytes.subspan(cursor.offset);
    const auto identifier = readFourCharacterCode({chunkBytes});
    const auto sizeField =
        WavByteSlice {chunkBytes.subspan(chunkSizeByteOffset, uint32ByteCount)};
    const auto declaredSize =
        static_cast<std::size_t>(readLittleEndianUint(sizeField));
    const auto remainingBytes =
        cursor.fileBytes.bytes.size() - cursor.offset - chunkHeaderByteCount;
    const auto availableBodySize = std::min(declaredSize, remainingBytes);
    const auto body =
        WavByteSlice {chunkBytes.subspan(chunkHeaderByteCount, availableBodySize)};

    const auto alignmentPadding = declaredSize & oddChunkAlignmentMask;
    cursor.offset += chunkHeaderByteCount + declaredSize + alignmentPadding;
    return RiffChunkView {identifier, body};
}

std::optional<WavFormatInfo> parseWaveFormatChunk(WavByteSlice body)
{
    if (body.bytes.size() < minimumFormatChunkByteCount)
        return std::nullopt;

    const auto rawFormat =
        readLittleEndianUint({body.bytes.subspan(0, uint16ByteCount)});
    const auto rawChannels = readLittleEndianUint(
        {body.bytes.subspan(formatChannelsByteOffset, uint16ByteCount)});
    const auto rawSampleRate = readLittleEndianUint(
        {body.bytes.subspan(formatSampleRateByteOffset, uint32ByteCount)});
    const auto rawBitsPerSample = readLittleEndianUint(
        {body.bytes.subspan(formatBitsPerSampleByteOffset, uint16ByteCount)});

    auto info = WavFormatInfo {};
    info.audioFormat = static_cast<int>(rawFormat);
    info.channels = static_cast<int>(rawChannels);
    info.sampleRate = static_cast<int>(rawSampleRate);
    info.bitsPerSample = static_cast<int>(rawBitsPerSample);

    // SubFormat's first two bytes hold the underlying extensible wave format tag.
    if (info.audioFormat == waveFormatExtensible
        && body.bytes.size() >= extensibleFormatChunkByteCount)
    {
        const auto subformat = readLittleEndianUint(
            {body.bytes.subspan(extensibleSubformatByteOffset, uint16ByteCount)});
        info.audioFormat = static_cast<int>(subformat);
    }

    return info;
}

ParsedWavChunks parseRiffWaveChunks(WavByteSlice fileBytes)
{
    auto parsed = ParsedWavChunks {};
    auto cursor = RiffChunkCursor {fileBytes};

    while (const auto chunk = advanceRiffChunk(cursor))
    {
        if (chunk->identifier == "fmt ")
        {
            if (const auto format = parseWaveFormatChunk(chunk->body))
                parsed.format = format;
        }
        else if (chunk->identifier == "data")
        {
            parsed.data = chunk->body;
        }
    }

    return parsed;
}

bool hasRequiredWavChunks(const ParsedWavChunks& chunks)
{
    if (!chunks.format.has_value() || chunks.format->channels == 0)
        return false;

    return chunks.data.has_value();
}

bool isSupportedPcmFormat(const WavFormatInfo& format)
{
    if (format.audioFormat != waveFormatPcm)
        return false;

    return std::ranges::find(supportedPcmBitDepths, format.bitsPerSample)
           != supportedPcmBitDepths.end();
}

bool isSupportedFloatFormat(const WavFormatInfo& format)
{
    return format.audioFormat == waveFormatIeeeFloat
           && format.bitsPerSample == float32BitDepth;
}

bool isSupportedWaveFormat(const WavFormatInfo& format)
{
    return isSupportedPcmFormat(format) || isSupportedFloatFormat(format);
}

float decodeFloat32Sample(WavByteSlice sampleBytes)
{
    const auto rawBits =
        readLittleEndianUint({sampleBytes.bytes.subspan(0, uint32ByteCount)});
    auto sampleValue = 0.f;
    std::memcpy(&sampleValue, &rawBits, uint32ByteCount);
    return sampleValue;
}

float decodeSignedPcmSample(WavByteSlice sampleBytes, const WavFormatInfo& format)
{
    const auto bytesPerSample =
        static_cast<std::size_t>(format.bitsPerSample / bitsPerByte);
    const auto rawUnsigned =
        readLittleEndianUint({sampleBytes.bytes.subspan(0, bytesPerSample)});
    // Top-align in 32 bits so signed conversion sign-extends 16 and 24-bit PCM.
    const auto topAlignedBits = rawUnsigned
                                << (int32BitWidth - format.bitsPerSample);
    const auto signedBits = static_cast<std::int32_t>(topAlignedBits);
    const auto scaledSample = static_cast<double>(signedBits) / int32SignScale;
    return static_cast<float>(scaledSample);
}

float decodeWaveSample(WavByteSlice sampleBytes, const WavFormatInfo& format)
{
    if (format.audioFormat == waveFormatIeeeFloat)
        return decodeFloat32Sample(sampleBytes);

    return decodeSignedPcmSample(sampleBytes, format);
}

StereoWaveform decodeStereoWaveform(WavByteSlice dataBytes,
                                    const WavFormatInfo& format)
{
    const auto bytesPerSample =
        static_cast<std::size_t>(format.bitsPerSample / bitsPerByte);
    const auto channelCount = static_cast<std::size_t>(format.channels);
    const auto frameByteSize = bytesPerSample * channelCount;
    const auto frameCount = dataBytes.bytes.size() / frameByteSize;

    auto waveform = StereoWaveform {};
    waveform.left.resize(frameCount);
    waveform.right.resize(frameCount);

    for (auto frameIndex = std::size_t {}; frameIndex < frameCount; ++frameIndex)
    {
        const auto frameSlice =
            dataBytes.bytes.subspan(frameIndex * frameByteSize, frameByteSize);
        const auto leftSample = decodeWaveSample({frameSlice}, format);
        auto rightSample = leftSample;

        if (format.channels == stereoChannelCount)
        {
            const auto rightSlice =
                WavByteSlice {frameSlice.subspan(bytesPerSample)};
            rightSample = decodeWaveSample(rightSlice, format);
        }

        waveform.left[frameIndex] = leftSample;
        waveform.right[frameIndex] = rightSample;
    }

    return waveform;
}

void appendFourCharacterCode(EA::Vector<std::uint8_t>& buffer,
                             FourCharacterCode code)
{
    for (const auto character: code.text)
    {
        buffer.add(static_cast<std::uint8_t>(character));
    }
}

void appendLittleEndian32(EA::Vector<std::uint8_t>& buffer, LittleEndianWord32 word)
{
    constexpr auto secondByteShift = 2 * bitsPerByte;
    constexpr auto thirdByteShift = 3 * bitsPerByte;
    const auto byte0 = static_cast<std::uint8_t>(word.value & singleByteBitMask);
    const auto byte1 =
        static_cast<std::uint8_t>((word.value >> bitsPerByte) & singleByteBitMask);
    const auto byte2 = static_cast<std::uint8_t>((word.value >> secondByteShift)
                                                 & singleByteBitMask);
    const auto byte3 = static_cast<std::uint8_t>((word.value >> thirdByteShift)
                                                 & singleByteBitMask);
    buffer.add(byte0);
    buffer.add(byte1);
    buffer.add(byte2);
    buffer.add(byte3);
}

void appendLittleEndian16(EA::Vector<std::uint8_t>& buffer, LittleEndianWord16 word)
{
    const auto wideValue = static_cast<std::uint32_t>(word.value);
    const auto byte0 = static_cast<std::uint8_t>(wideValue & singleByteBitMask);
    const auto byte1 =
        static_cast<std::uint8_t>((wideValue >> bitsPerByte) & singleByteBitMask);
    buffer.add(byte0);
    buffer.add(byte1);
}

LittleEndianWord16 quantizeFloatSampleToPcm16(NormalizedAudioSample sample)
{
    const auto clamped =
        std::clamp(sample.value, normalizedSampleMin, normalizedSampleMax);
    const auto rounded = std::lround(clamped * pcm16MaxMagnitude);
    const auto signedPcm = static_cast<std::int16_t>(rounded);
    return {static_cast<std::uint16_t>(signedPcm)};
}

void appendPcm16WavHeader(EA::Vector<std::uint8_t>& buffer,
                          const Pcm16WavLayout& layout)
{
    constexpr auto bytesPerSample = pcm16BitDepth / bitsPerByte;
    constexpr auto blockAlign =
        static_cast<std::uint16_t>(stereoChannelCount * bytesPerSample);
    constexpr auto pcmFormatTag = static_cast<std::uint16_t>(waveFormatPcm);
    constexpr auto channelCountTag = static_cast<std::uint16_t>(stereoChannelCount);
    constexpr auto bitsPerSampleTag = static_cast<std::uint16_t>(pcm16BitDepth);
    const auto sampleRateUint = static_cast<std::uint32_t>(layout.sampleRate);
    const auto blockAlignUint = static_cast<std::uint32_t>(blockAlign);
    const auto blockAlignSize = static_cast<std::size_t>(blockAlign);
    const auto byteRate = sampleRateUint * blockAlignUint;
    const auto dataByteSize =
        static_cast<std::uint32_t>(layout.sampleCount * blockAlignSize);

    appendFourCharacterCode(buffer, {"RIFF"});
    appendLittleEndian32(buffer, {riffChunkBaseSizeWithoutData + dataByteSize});
    appendFourCharacterCode(buffer, {"WAVE"});

    appendFourCharacterCode(buffer, {"fmt "});
    appendLittleEndian32(buffer, {pcmFormatChunkPayloadSize});
    appendLittleEndian16(buffer, {pcmFormatTag});
    appendLittleEndian16(buffer, {channelCountTag});
    appendLittleEndian32(buffer, {sampleRateUint});
    appendLittleEndian32(buffer, {byteRate});
    appendLittleEndian16(buffer, {blockAlign});
    appendLittleEndian16(buffer, {bitsPerSampleTag});

    appendFourCharacterCode(buffer, {"data"});
    appendLittleEndian32(buffer, {dataByteSize});
}

void appendPcm16StereoSamples(EA::Vector<std::uint8_t>& buffer,
                              const StereoWaveform& waveform,
                              const Pcm16WavLayout& layout)
{
    for (auto index = std::size_t {}; index < layout.sampleCount; ++index)
    {
        appendLittleEndian16(buffer,
                             quantizeFloatSampleToPcm16({waveform.left[index]}));
        appendLittleEndian16(buffer,
                             quantizeFloatSampleToPcm16({waveform.right[index]}));
    }
}
} // namespace

WavFileContents decodeWavBytes(std::span<const std::uint8_t> bytes,
                               std::string_view sourceName)
{
    const auto fileBytes = WavByteSlice {bytes};
    const auto label = std::string {sourceName};

    if (!hasRiffWaveSignature(fileBytes))
    {
        throw std::runtime_error(label + " is not a WAV file");
    }

    const auto chunks = parseRiffWaveChunks(fileBytes);

    if (!hasRequiredWavChunks(chunks))
    {
        throw std::runtime_error(label + " has no fmt or data chunk");
    }

    if (!isSupportedWaveFormat(*chunks.format))
    {
        throw std::runtime_error(label
                                 + " is not 16, 24 or 32-bit PCM or 32-bit float");
    }

    if (chunks.format->channels > stereoChannelCount)
    {
        throw std::runtime_error(label + " has "
                                 + std::to_string(chunks.format->channels)
                                 + " channels; only mono and stereo are read");
    }

    return {.waveform = decodeStereoWaveform(*chunks.data, *chunks.format),
            .sampleRate = chunks.format->sampleRate,
            .channels = chunks.format->channels};
}

WavFileContents readWavFile(const std::string& path)
{
    const auto rawBytes = readBinaryFileBytes(path);
    const auto span =
        std::span<const std::uint8_t> {rawBytes.data(), rawBytes.getSize()};
    return decodeWavBytes(span, path);
}

EA::Vector<std::uint8_t> encodeWavBytes(const StereoWaveform& waveform,
                                        int sampleRate)
{
    constexpr auto bytesPerSample = pcm16BitDepth / bitsPerByte;
    constexpr auto frameByteCount =
        static_cast<std::size_t>(stereoChannelCount * bytesPerSample);
    const auto sampleCount = std::min(waveform.left.size(), waveform.right.size());
    const auto layout = Pcm16WavLayout {sampleCount, sampleRate};

    auto bytes = EA::Vector<std::uint8_t> {};
    bytes.reserve(pcm16WavHeaderByteCount + sampleCount * frameByteCount);
    appendPcm16WavHeader(bytes, layout);
    appendPcm16StereoSamples(bytes, waveform, layout);
    return bytes;
}

bool writeWavFile(const std::string& path,
                  const StereoWaveform& waveform,
                  int sampleRate)
{
    auto file = std::ofstream {path, std::ios::binary};

    if (!file.is_open())
    {
        return false;
    }

    const auto bytes = encodeWavBytes(waveform, sampleRate);
    const auto dataChars = reinterpret_cast<const char*>(bytes.data());
    const auto streamSize = static_cast<std::streamsize>(bytes.getSize());
    file.write(dataChars, streamSize);
    return file.good();
}
} // namespace eacp::SA3Codec
