#include <NanoTest/NanoTest.h>
#include <Tests/SkipWithoutCheckpoint.h>

#include <sa3_pipeline/Batcher.h>
#include <sa3_pipeline/Pipeline.h>

#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Time.h>
#include <eacp/GPU/Device/Device.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>

namespace BatchGoldenTests
{
using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::SA3Pipeline;

constexpr auto firstClipSeconds = 1.0f;
constexpr auto secondClipSeconds = 2.0f;
constexpr auto thirdClipSeconds = 1.0f;
constexpr auto firstClipSeed = std::uint64_t {42};
constexpr auto secondClipSeed = std::uint64_t {99};
constexpr auto thirdClipSeed = std::uint64_t {77};
constexpr auto sharedSamplerSteps = 2;
constexpr auto alternateSamplerSteps = 1;
constexpr auto mixedPairCount = 2;
constexpr auto mixedStepGroupCount = 3;
constexpr auto batcherQueueDepth = 8;
constexpr auto batcherCoalesceWait = Time::MS {5000};
constexpr auto waveformParityTolerance = 1.0e-5f;
constexpr auto minimumAudiblePeak = 1.0e-4f;

struct StereoWaveformPair
{
    const SA3Codec::StereoWaveform& actual;
    const SA3Codec::StereoWaveform& expected;
};

struct ChannelComparisonStats
{
    float maxAbsDiff = 0.f;
    float maxAbsPeak = 0.f;
    bool allFinite = true;
};

bool hasSmallMusicCheckpointCached()
{
    const auto& repo = SA3Checkpoints::smallMusic;

    if (SA3Checkpoints::skipWithoutCheckpoint(repo, "model.safetensors"))
    {
        return false;
    }

    if (SA3Checkpoints::skipWithoutCheckpoint(repo,
                                              "t5gemma-b-b-ul2/tokenizer.json"))
    {
        return false;
    }

    if (SA3Checkpoints::skipWithoutCheckpoint(repo,
                                              "t5gemma-b-b-ul2/model.safetensors"))
    {
        return false;
    }

    return true;
}

CheckpointFiles cachedSmallMusicFiles()
{
    auto base = SA3Checkpoints::directory(SA3Checkpoints::smallMusic);
    return CheckpointFiles {
        .model = base / "model.safetensors",
        .tokenizer = base / "t5gemma-b-b-ul2/tokenizer.json",
        .textEncoder = base / "t5gemma-b-b-ul2/model.safetensors",
    };
}

Request makeFirstMixedRequest()
{
    auto request = Request {};
    request.prompt = "lofi house loop";
    request.seconds = firstClipSeconds;
    request.seed = firstClipSeed;
    request.samplerSteps = sharedSamplerSteps;
    return request;
}

Request makeSecondMixedRequest()
{
    auto request = Request {};
    request.prompt = "warm Rhodes chords";
    request.seconds = secondClipSeconds;
    request.seed = secondClipSeed;
    request.samplerSteps = sharedSamplerSteps;
    return request;
}

Request makeAlternateStepRequest()
{
    auto request = Request {};
    request.prompt = "minimal techno kick";
    request.seconds = thirdClipSeconds;
    request.seed = thirdClipSeed;
    request.samplerSteps = alternateSamplerSteps;
    return request;
}

ChannelComparisonStats compareChannel(std::span<const float> actual,
                                      std::span<const float> expected)
{
    check(actual.size() == expected.size());
    auto stats = ChannelComparisonStats {};

    for (auto index = std::size_t {0}; index < expected.size(); ++index)
    {
        auto actualSample = actual[index];
        auto expectedSample = expected[index];

        if (!std::isfinite(actualSample) || !std::isfinite(expectedSample))
        {
            stats.allFinite = false;
            continue;
        }

        stats.maxAbsPeak = std::max(stats.maxAbsPeak, std::abs(actualSample));
        stats.maxAbsDiff =
            std::max(stats.maxAbsDiff, std::abs(actualSample - expectedSample));
    }

    return stats;
}

float verifyStereoWaveformMatchesSolo(StereoWaveformPair pair,
                                      int expectedSampleCount)
{
    auto expectedSamples = static_cast<std::size_t>(expectedSampleCount);
    check(pair.actual.left.size() == expectedSamples);
    check(pair.actual.right.size() == expectedSamples);

    auto leftStats = compareChannel(pair.actual.left, pair.expected.left);
    auto rightStats = compareChannel(pair.actual.right, pair.expected.right);

    check(leftStats.allFinite && rightStats.allFinite);
    check(std::max(leftStats.maxAbsPeak, rightStats.maxAbsPeak)
          >= minimumAudiblePeak);

    auto worstDiff = std::max(leftStats.maxAbsDiff, rightStats.maxAbsDiff);
    check(worstDiff <= waveformParityTolerance);
    return worstDiff;
}

auto tGenerateBatchMixedLengthMultiPromptMatchesSolo =
    test("BatchGolden/generateBatchMixedLengthMultiPromptMatchesSoloGenerate") = []
{
    auto& device = Device::shared();

    if (!device.isValid() || !hasSmallMusicCheckpointCached())
    {
        return;
    }

    auto files = cachedSmallMusicFiles();
    auto model = load(files, "small", device);
    check(model != nullptr);

    auto firstRequest = makeFirstMixedRequest();
    auto secondRequest = makeSecondMixedRequest();
    auto alternateRequest = makeAlternateStepRequest();

    auto soloFirst = generate(*model, firstRequest, device);
    auto soloSecond = generate(*model, secondRequest, device);
    auto soloAlternate = generate(*model, alternateRequest, device);

    auto pairRequests = Vector<Request> {firstRequest, secondRequest};
    auto pairSpan =
        std::span<const Request> {pairRequests.data(), pairRequests.getSize()};
    auto batchedPair = generateBatch(*model, pairSpan, device);

    check(batchedPair.size() == mixedPairCount);
    auto firstDiff =
        verifyStereoWaveformMatchesSolo({batchedPair[0], soloFirst}, sampleRate);
    auto secondDiff = verifyStereoWaveformMatchesSolo({batchedPair[1], soloSecond},
                                                      mixedPairCount * sampleRate);
    std::printf("generateBatch maxAbsDiff vs solo: clip0=%.8f clip1=%.8f\n",
                static_cast<double>(firstDiff),
                static_cast<double>(secondDiff));

    auto mixedStepRequests =
        Vector<Request> {firstRequest, alternateRequest, secondRequest};
    auto mixedStepSpan = std::span<const Request> {mixedStepRequests.data(),
                                                   mixedStepRequests.getSize()};
    auto mixedStepWaveforms = generateBatch(*model, mixedStepSpan, device);

    check(mixedStepWaveforms.size() == mixedStepGroupCount);
    verifyStereoWaveformMatchesSolo({mixedStepWaveforms[0], soloFirst}, sampleRate);
    verifyStereoWaveformMatchesSolo({mixedStepWaveforms[1], soloAlternate},
                                    sampleRate);
    verifyStereoWaveformMatchesSolo({mixedStepWaveforms[2], soloSecond},
                                    mixedPairCount * sampleRate);
};

auto tBatcherWorkerMatchesSoloGenerate =
    test("BatchGolden/batcherWorkerCoalescesMixedRequestsToMatchSoloGenerate") = []
{
    auto& device = Device::shared();

    if (!device.isValid() || !hasSmallMusicCheckpointCached())
    {
        return;
    }

    auto files = cachedSmallMusicFiles();
    auto soloModel = load(files, "small", device);
    check(soloModel != nullptr);

    auto firstRequest = makeFirstMixedRequest();
    auto secondRequest = makeSecondMixedRequest();
    auto soloFirst = generate(*soloModel, firstRequest, device);
    auto soloSecond = generate(*soloModel, secondRequest, device);

    auto settings = BatcherSettings {
        .maxBatchSize = mixedPairCount,
        .maxWait = batcherCoalesceWait,
        .maxQueueDepth = batcherQueueDepth,
    };
    auto batcher = Batcher {files, "small", settings};

    auto firstTicket = batcher.submit(firstRequest);
    auto secondTicket = batcher.submit(secondRequest);

    auto batcherFirst = firstTicket.wait();
    auto batcherSecond = secondTicket.wait();

    auto firstDiff =
        verifyStereoWaveformMatchesSolo({batcherFirst, soloFirst}, sampleRate);
    auto secondDiff = verifyStereoWaveformMatchesSolo({batcherSecond, soloSecond},
                                                      mixedPairCount * sampleRate);
    std::printf("Batcher maxAbsDiff vs solo: clip0=%.8f clip1=%.8f\n",
                static_cast<double>(firstDiff),
                static_cast<double>(secondDiff));
};
} // namespace BatchGoldenTests
