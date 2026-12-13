#include "BatchTestSupport.h"

#include <Tests/SkipWithoutCheckpoint.h>

#include <eacp/Core/Utils/FilePath.h>
#include <eacp/GPU/Device/Device.h>
#include <sa3_ml/Loader/SafetensorsFile.h>
#include <sa3_dit/SA3DiT.h>
#include <sa3_dit/Weights.h>

#include <optional>
#include <sa3_checkpoints/Checkpoints.h>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;
using namespace eacp::SA3DiT;
using namespace eacp::SA3DiT::TestSupport;

namespace
{
constexpr auto sensitivityMinimumDelta = 1.0e-4f;
constexpr auto checkpointBatchParityTolerance = 1.0e-5f;
constexpr auto sensitivityLatentRows = 8;
constexpr auto sensitivityContextRows = 5;
constexpr auto baselineTimestep = 0.5f;
constexpr auto shiftedTimestep = 0.9f;
constexpr auto sensitivitySecondsTotal = 20.f;

std::optional<SafetensorsFile>
    openCheckpointIfPresent(const SA3Checkpoints::Repo& repo)
{
    if (SA3Checkpoints::skipWithoutCheckpoint(repo, "model.safetensors"))
    {
        return std::nullopt;
    }

    return SafetensorsFile::open(SA3Checkpoints::directory(repo)
                                 / "model.safetensors");
}

std::optional<Weights> loadCheckpointWeights(const SA3Checkpoints::Repo& repo,
                                             const DiTConfig& config,
                                             Device& device)
{
    if (!device.isValid())
    {
        return std::nullopt;
    }

    auto file = openCheckpointIfPresent(repo);

    if (!file.has_value())
    {
        return std::nullopt;
    }

    return loadWeights(*file, config, device);
}
} // namespace

auto tMediumInputSensitivity = test("SA3DiT/mediumForwardVariesWithInput") = []
{
    auto& device = Device::shared();
    auto config = DiTConfig::medium();
    auto weights = loadCheckpointWeights(SA3Checkpoints::medium, config, device);

    if (!weights.has_value())
    {
        return;
    }

    auto ioChannelsCount = config.ioChannels;
    auto condTokenDimCount = config.condTokenDim;

    auto latentA =
        makeDeterministicFloats({sensitivityLatentRows * ioChannelsCount, 1});
    auto latentB =
        makeDeterministicFloats({sensitivityLatentRows * ioChannelsCount, 2});
    auto contextA =
        makeDeterministicFloats({sensitivityContextRows * condTokenDimCount, 3});
    auto contextB =
        makeDeterministicFloats({sensitivityContextRows * condTokenDimCount, 4});

    auto baseline = runSingleClipForward(
        {*weights, latentA, {baselineTimestep, sensitivitySecondsTotal}, contextA});
    auto differentLatent = runSingleClipForward(
        {*weights, latentB, {baselineTimestep, sensitivitySecondsTotal}, contextA});
    auto differentContext = runSingleClipForward(
        {*weights, latentA, {baselineTimestep, sensitivitySecondsTotal}, contextB});
    auto differentTimestep = runSingleClipForward(
        {*weights, latentA, {shiftedTimestep, sensitivitySecondsTotal}, contextA});

    auto baselineSpan = std::span<const float> {baseline.data(), baseline.getSize()};
    auto latentSpan =
        std::span<const float> {differentLatent.data(), differentLatent.getSize()};
    auto contextSpan =
        std::span<const float> {differentContext.data(), differentContext.getSize()};
    auto timestepSpan = std::span<const float> {differentTimestep.data(),
                                                differentTimestep.getSize()};

    check(calculateMaxAbsDifference({baselineSpan, latentSpan})
          > sensitivityMinimumDelta);
    check(calculateMaxAbsDifference({baselineSpan, contextSpan})
          > sensitivityMinimumDelta);
    check(calculateMaxAbsDifference({baselineSpan, timestepSpan})
          > sensitivityMinimumDelta);
};

auto tSmallMixedLengthBatchMatchesSolo =
    test("SA3DiT/smallMixedLengthBatchMatchesSoloForward") = []
{
    auto& device = Device::shared();
    auto weights = loadCheckpointWeights(
        SA3Checkpoints::smallMusic, DiTConfig::smallMusic(), device);

    if (!weights.has_value())
    {
        return;
    }

    verifyMixedLengthBatchMatchesSolo(
        {*weights, device, checkpointBatchParityTolerance});
};

auto tMediumMixedLengthBatchMatchesSolo =
    test("SA3DiT/mediumMixedLengthBatchMatchesSoloForward") = []
{
    auto& device = Device::shared();
    auto weights =
        loadCheckpointWeights(SA3Checkpoints::medium, DiTConfig::medium(), device);

    if (!weights.has_value())
    {
        return;
    }

    verifyMixedLengthBatchMatchesSolo(
        {*weights, device, checkpointBatchParityTolerance});
};
