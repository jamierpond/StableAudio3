#include <sa3_codec/FlacFile.h>
#include <sa3_codec/WavFile.h>

#include <ea_data_structures/Structures/Vector.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

using namespace nano;
using namespace eacp::SA3Codec;

namespace
{
constexpr auto testSampleRate = 44100;
constexpr auto expectedStereoChannels = 2;
constexpr auto stereoTestFrameCount = std::size_t {4096};
constexpr auto leftFrequencyHz = 220.0;
constexpr auto rightFrequencyHz = 330.0;
constexpr auto twoPi = 6.28318530717958647692;
constexpr auto leftWaveAmplitude = 0.75;
constexpr auto rightWaveAmplitude = 0.5;
constexpr auto pcm16MaxMagnitude = 32767.0f;
constexpr auto pcm16RoundTripTolerance = 1.0f / pcm16MaxMagnitude;

constexpr auto flacMagicByteCount = std::size_t {4};
constexpr auto flacMagicByteZero = std::uint8_t {'f'};
constexpr auto flacMagicByteOne = std::uint8_t {'L'};
constexpr auto flacMagicByteTwo = std::uint8_t {'a'};
constexpr auto flacMagicByteThree = std::uint8_t {'C'};

constexpr auto invalidByteZero = std::uint8_t {'B'};
constexpr auto invalidByteOne = std::uint8_t {'A'};
constexpr auto invalidByteTwo = std::uint8_t {'D'};
constexpr auto invalidByteThree = std::uint8_t {'!'};

StereoWaveform buildStereoToneWaveform()
{
    auto waveform = StereoWaveform {};
    waveform.left.resize(stereoTestFrameCount);
    waveform.right.resize(stereoTestFrameCount);

    const auto sampleRateDouble = static_cast<double>(testSampleRate);

    for (auto index = std::size_t {0}; index < stereoTestFrameCount; ++index)
    {
        const auto timeSeconds = static_cast<double>(index) / sampleRateDouble;
        const auto leftSample =
            leftWaveAmplitude * std::sin(twoPi * leftFrequencyHz * timeSeconds);
        const auto rightSample =
            rightWaveAmplitude * std::cos(twoPi * rightFrequencyHz * timeSeconds);
        waveform.left[index] = static_cast<float>(leftSample);
        waveform.right[index] = static_cast<float>(rightSample);
    }

    return waveform;
}

bool hasFlacSignature(const EA::Vector<std::uint8_t>& bytes)
{
    if (bytes.getSize() < flacMagicByteCount)
    {
        return false;
    }

    return bytes[0] == flacMagicByteZero && bytes[1] == flacMagicByteOne
           && bytes[2] == flacMagicByteTwo && bytes[3] == flacMagicByteThree;
}

float calculateMaxAbsoluteStereoDifference(const StereoWaveform& actual,
                                           const StereoWaveform& expected)
{
    auto maxDifference = 0.0f;

    for (auto index = std::size_t {0}; index < expected.left.size(); ++index)
    {
        const auto leftDiff = std::abs(actual.left[index] - expected.left[index]);
        const auto rightDiff = std::abs(actual.right[index] - expected.right[index]);
        maxDifference = std::max(maxDifference, std::max(leftDiff, rightDiff));
    }

    return maxDifference;
}
} // namespace

auto tFlacRoundTripsStereoPcm16 =
    test("encodeAndDecodeFlacBytesRoundTripsStereoPcm16") = []
{
    const auto original = buildStereoToneWaveform();
    const auto flacBytes = encodeFlacBytes(original, testSampleRate);
    const auto wavBytes = encodeWavBytes(original, testSampleRate);

    check(hasFlacSignature(flacBytes));
    check(flacBytes.getSize() < wavBytes.getSize());

    const auto flacSpan =
        std::span<const std::uint8_t> {flacBytes.data(), flacBytes.getSize()};
    const auto decoded = decodeFlacBytes(flacSpan, "in-memory test FLAC");

    check(decoded.sampleRate == testSampleRate);
    check(decoded.channels == expectedStereoChannels);
    check(decoded.waveform.left.size() == original.left.size());
    check(decoded.waveform.right.size() == original.right.size());
    check(calculateMaxAbsoluteStereoDifference(decoded.waveform, original)
          <= pcm16RoundTripTolerance);
};

auto tDecodeFlacBytesReportsSourceNameOnInvalidInput =
    test("decodeFlacBytesReportsSourceNameOnInvalidInput") = []
{
    const auto invalidBytes = EA::Vector<std::uint8_t> {
        invalidByteZero, invalidByteOne, invalidByteTwo, invalidByteThree};
    const auto invalidSpan =
        std::span<const std::uint8_t> {invalidBytes.data(), invalidBytes.getSize()};

    auto caughtMessage = std::string {};

    try
    {
        (void) decodeFlacBytes(invalidSpan, "corrupt-clip.flac");
    }
    catch (const std::runtime_error& error)
    {
        caughtMessage = error.what();
    }

    check(caughtMessage.find("corrupt-clip.flac") != std::string::npos);
};
