#include <sa3_codec/WavFile.h>

#include <ea_data_structures/Structures/Vector.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>

using namespace nano;
using namespace eacp::SA3Codec;

namespace
{
constexpr auto testSampleRate = 44100;
constexpr auto expectedStereoChannels = 2;
constexpr auto wavHeaderByteCount = std::size_t {44};
constexpr auto stereoPcm16FrameByteCount = std::size_t {4};
constexpr auto pcm16MaxMagnitude = 32767.f;
constexpr auto pcm16RoundTripTolerance = 1.f / pcm16MaxMagnitude;

constexpr auto leftSampleZero = -1.f;
constexpr auto leftSampleOne = -0.25f;
constexpr auto leftSampleTwo = 0.f;
constexpr auto leftSampleThree = 0.5f;
constexpr auto leftSampleFour = 0.95f;

constexpr auto rightSampleZero = 0.875f;
constexpr auto rightSampleOne = 0.125f;
constexpr auto rightSampleTwo = -0.5f;
constexpr auto rightSampleThree = -0.75f;
constexpr auto rightSampleFour = 0.f;

struct ScopedTemporaryFile
{
    std::filesystem::path path;

    explicit ScopedTemporaryFile(std::string_view fileName)
        : path(std::filesystem::temp_directory_path() / fileName)
    {
    }

    ~ScopedTemporaryFile()
    {
        auto errorCode = std::error_code {};
        std::filesystem::remove(path, errorCode);
    }

    ScopedTemporaryFile(const ScopedTemporaryFile&) = delete;
    ScopedTemporaryFile& operator=(const ScopedTemporaryFile&) = delete;
};

StereoWaveform buildTestStereoWaveform()
{
    auto waveform = StereoWaveform {};
    waveform.left = {leftSampleZero,
                     leftSampleOne,
                     leftSampleTwo,
                     leftSampleThree,
                     leftSampleFour};
    waveform.right = {rightSampleZero,
                      rightSampleOne,
                      rightSampleTwo,
                      rightSampleThree,
                      rightSampleFour};
    return waveform;
}

EA::Vector<std::uint8_t> readDiskFileBytes(const std::filesystem::path& path)
{
    auto file = std::ifstream {path, std::ios::binary};
    auto bytes = EA::Vector<std::uint8_t> {};
    bytes.assign(std::istreambuf_iterator<char> {file},
                 std::istreambuf_iterator<char> {});
    return bytes;
}

void checkWaveformsMatchWithinTolerance(const StereoWaveform& actual,
                                        const StereoWaveform& expected)
{
    check(actual.left.size() == expected.left.size());
    check(actual.right.size() == expected.right.size());

    for (auto index = std::size_t {}; index < expected.left.size(); ++index)
    {
        check(std::abs(actual.left[index] - expected.left[index])
              <= pcm16RoundTripTolerance);
        check(std::abs(actual.right[index] - expected.right[index])
              <= pcm16RoundTripTolerance);
    }
}
} // namespace

auto tInMemoryWavRoundTripAndFileParity =
    test("SA3Codec/encodeAndDecodeWavBytesRoundTripAndMatchFileIoByteForByte") = []
{
    const auto original = buildTestStereoWaveform();
    const auto encodedBytes = encodeWavBytes(original, testSampleRate);
    const auto expectedByteCount =
        wavHeaderByteCount + original.left.size() * stereoPcm16FrameByteCount;

    check(encodedBytes.getSize() == expectedByteCount);

    const auto encodedSpan =
        std::span<const std::uint8_t> {encodedBytes.data(), encodedBytes.getSize()};
    const auto decodedFromBytes = decodeWavBytes(encodedSpan, "in-memory test WAV");

    check(decodedFromBytes.sampleRate == testSampleRate);
    check(decodedFromBytes.channels == expectedStereoChannels);
    checkWaveformsMatchWithinTolerance(decodedFromBytes.waveform, original);

    const auto temporaryFile =
        ScopedTemporaryFile {"sa3_codec_wav_bytes_parity.wav"};
    const auto temporaryPathString = temporaryFile.path.string();
    check(writeWavFile(temporaryPathString, original, testSampleRate));

    const auto diskBytes = readDiskFileBytes(temporaryFile.path);
    check(diskBytes == encodedBytes);

    const auto decodedFromFile = readWavFile(temporaryPathString);
    check(decodedFromFile.sampleRate == decodedFromBytes.sampleRate);
    check(decodedFromFile.channels == decodedFromBytes.channels);
    check(decodedFromFile.waveform.left == decodedFromBytes.waveform.left);
    check(decodedFromFile.waveform.right == decodedFromBytes.waveform.right);
};

auto tDecodeWavBytesNamesSourceOnInvalidHeader =
    test("SA3Codec/decodeWavBytesReportsSourceNameOnInvalidInput") = []
{
    constexpr auto badByteZero = std::uint8_t {'N'};
    constexpr auto badByteOne = std::uint8_t {'O'};
    constexpr auto badByteTwo = std::uint8_t {'P'};
    constexpr auto badByteThree = std::uint8_t {'E'};
    const auto invalidBytes =
        EA::Vector<std::uint8_t> {badByteZero, badByteOne, badByteTwo, badByteThree};
    const auto invalidSpan =
        std::span<const std::uint8_t> {invalidBytes.data(), invalidBytes.getSize()};

    auto caughtMessage = std::string {};

    try
    {
        (void) decodeWavBytes(invalidSpan, "custom-buffer.wav");
    }
    catch (const std::runtime_error& error)
    {
        caughtMessage = error.what();
    }

    check(caughtMessage.find("custom-buffer.wav") != std::string::npos);
};
