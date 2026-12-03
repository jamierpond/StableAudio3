#include "WavFile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace eacp::SA3Codec
{
namespace
{
void writeLittleEndian32(std::ofstream& file, std::uint32_t value)
{
    unsigned char bytes[4] = {(unsigned char) (value & 0xFF),
                              (unsigned char) ((value >> 8) & 0xFF),
                              (unsigned char) ((value >> 16) & 0xFF),
                              (unsigned char) ((value >> 24) & 0xFF)};
    file.write(reinterpret_cast<const char*>(bytes), 4);
}

void writeLittleEndian16(std::ofstream& file, std::uint16_t value)
{
    unsigned char bytes[2] = {(unsigned char) (value & 0xFF),
                              (unsigned char) ((value >> 8) & 0xFF)};
    file.write(reinterpret_cast<const char*>(bytes), 2);
}

std::int16_t floatToInt16(float value)
{
    auto clamped = std::clamp(value, -1.f, 1.f);
    return (std::int16_t) std::lround(clamped * 32767.f);
}

constexpr auto pcmFormat = 1;
constexpr auto floatFormat = 3;
constexpr auto extensibleFormat = 0xFFFE;

std::uint32_t readLittleEndian(const unsigned char* bytes, int count)
{
    auto value = std::uint32_t {};

    for (auto i = 0; i < count; ++i)
        value |= (std::uint32_t) bytes[i] << (8 * i);

    return value;
}

float readSample(const unsigned char* bytes, int format, int bitsPerSample)
{
    if (format == floatFormat)
    {
        auto bits = readLittleEndian(bytes, 4);
        auto value = 0.f;
        std::memcpy(&value, &bits, 4);
        return value;
    }

    // Shifted to the top of 32 bits so the sign comes with it.
    auto bytesPerSample = bitsPerSample / 8;
    auto raw = readLittleEndian(bytes, bytesPerSample) << (32 - bitsPerSample);
    return (float) ((double) (std::int32_t) raw / 2147483648.0);
}
} // namespace

WavFileContents readWavFile(const std::string& path)
{
    auto file = std::ifstream {path, std::ios::binary};

    if (!file.is_open())
        throw std::runtime_error("Could not open " + path);

    auto bytes = std::vector<unsigned char> {std::istreambuf_iterator<char> {file},
                                             std::istreambuf_iterator<char> {}};

    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0
        || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        throw std::runtime_error(path + " is not a WAV file");

    auto format = 0;
    auto channels = 0;
    auto sampleRate = 0;
    auto bitsPerSample = 0;
    auto data = (const unsigned char*) nullptr;
    auto dataSize = std::size_t {};

    for (auto offset = std::size_t {12}; offset + 8 <= bytes.size();)
    {
        auto chunk = bytes.data() + offset;
        auto chunkSize = (std::size_t) readLittleEndian(chunk + 4, 4);
        auto body = chunk + 8;
        auto available = std::min(chunkSize, bytes.size() - offset - 8);

        if (std::memcmp(chunk, "fmt ", 4) == 0 && available >= 16)
        {
            format = (int) readLittleEndian(body, 2);
            channels = (int) readLittleEndian(body + 2, 2);
            sampleRate = (int) readLittleEndian(body + 4, 4);
            bitsPerSample = (int) readLittleEndian(body + 14, 2);

            // The real format is the first two bytes of the subformat GUID.
            if (format == extensibleFormat && available >= 26)
                format = (int) readLittleEndian(body + 24, 2);
        }
        else if (std::memcmp(chunk, "data", 4) == 0)
        {
            data = body;
            dataSize = available;
        }

        offset += 8 + chunkSize + (chunkSize & 1);
    }

    if (data == nullptr || channels == 0)
        throw std::runtime_error(path + " has no fmt or data chunk");

    auto isPcm =
        format == pcmFormat
        && (bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32);
    auto isFloat = format == floatFormat && bitsPerSample == 32;

    if (!isPcm && !isFloat)
        throw std::runtime_error(path
                                 + " is not 16, 24 or 32-bit PCM or 32-bit float");

    if (channels > 2)
        throw std::runtime_error(path + " has " + std::to_string(channels)
                                 + " channels; only mono and stereo are read");

    auto bytesPerSample = bitsPerSample / 8;
    auto frameSize = (std::size_t) (bytesPerSample * channels);
    auto frames = dataSize / frameSize;

    auto contents = WavFileContents {};
    contents.sampleRate = sampleRate;
    contents.channels = channels;
    contents.waveform.left.resize(frames);
    contents.waveform.right.resize(frames);

    for (auto i = std::size_t {}; i < frames; ++i)
    {
        auto frame = data + i * frameSize;
        auto left = readSample(frame, format, bitsPerSample);
        auto right = channels == 2
                         ? readSample(frame + bytesPerSample, format, bitsPerSample)
                         : left;

        contents.waveform.left[i] = left;
        contents.waveform.right[i] = right;
    }

    return contents;
}

bool writeWavFile(const std::string& path,
                  const StereoWaveform& waveform,
                  int sampleRate)
{
    auto sampleCount = std::min(waveform.left.size(), waveform.right.size());

    auto file = std::ofstream {path, std::ios::binary};

    if (!file.is_open())
        return false;

    constexpr auto channels = 2;
    constexpr auto bitsPerSample = 16;
    auto byteRate = (std::uint32_t) (sampleRate * channels * bitsPerSample / 8);
    auto blockAlign = (std::uint16_t) (channels * bitsPerSample / 8);
    auto dataSize = (std::uint32_t) (sampleCount * channels * (bitsPerSample / 8));

    file.write("RIFF", 4);
    writeLittleEndian32(file, 36 + dataSize);
    file.write("WAVE", 4);

    file.write("fmt ", 4);
    writeLittleEndian32(file, 16);
    writeLittleEndian16(file, 1);
    writeLittleEndian16(file, channels);
    writeLittleEndian32(file, (std::uint32_t) sampleRate);
    writeLittleEndian32(file, byteRate);
    writeLittleEndian16(file, blockAlign);
    writeLittleEndian16(file, bitsPerSample);

    file.write("data", 4);
    writeLittleEndian32(file, dataSize);

    for (auto i = std::size_t {}; i < sampleCount; ++i)
    {
        writeLittleEndian16(file, (std::uint16_t) floatToInt16(waveform.left[i]));
        writeLittleEndian16(file, (std::uint16_t) floatToInt16(waveform.right[i]));
    }

    return file.good();
}
} // namespace eacp::SA3Codec
