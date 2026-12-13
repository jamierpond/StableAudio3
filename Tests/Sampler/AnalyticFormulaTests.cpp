#include <Tests/DiT/BatchTestSupport.h>

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/TensorOps.h>
#include <sa3_ml/Tensor/Tensor.h>
#include <sa3_sampler/Sampler.h>

#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;
using namespace eacp::SA3Sampler;

namespace
{
constexpr auto latentColumns = 4;
constexpr auto velocityGain = 0.5f;
constexpr auto fixedNoiseValue = 2.f;
constexpr auto zeroTailNoiseValue = 7.f;
constexpr auto recurrenceTolerance = 1.0e-4f;
constexpr auto zeroTailTolerance = 1.0e-5f;
constexpr auto batchSamplingTolerance = 1.0e-5f;
constexpr auto batchStepCount = 3;

struct RecurrenceSpec
{
    float initialValue = 0.f;
    int steps = 0;
    float gain = 0.f;
    float noiseValue = 0.f;
};

double referenceFinalValue(RecurrenceSpec spec)
{
    auto x = static_cast<double>(spec.initialValue);

    for (auto i = 0; i < spec.steps; ++i)
    {
        auto tCurr = 1.0 - static_cast<double>(i) / static_cast<double>(spec.steps);
        auto tNext =
            1.0 - static_cast<double>(i + 1) / static_cast<double>(spec.steps);

        auto velocity = spec.gain * x;
        auto denoised = x - tCurr * velocity;

        x = (1.0 - tNext) * denoised + tNext * static_cast<double>(spec.noiseValue);
    }

    return x;
}

struct SoloSamplerReferencePair
{
    std::vector<float> clipZero;
    std::vector<float> clipOne;
    Tensor stackedContext;
};

SoloSamplerReferencePair runSoloSamplerReferencePair(const SA3DiT::Weights& weights,
                                                     Device& device)
{
    using namespace SA3DiT::TestSupport;

    auto condDim = weights.config.condTokenDim;
    auto hostInputs = makeMixedClipHostInputs(weights.config);
    auto stackedContextHost = stackContextBuffers(hostInputs);

    auto contextZero = Tensor::fromHostF32(
        hostInputs.clipZeroContext.data(), {mixedBatchContextRows, condDim}, device);
    auto contextOne = Tensor::fromHostF32(
        hostInputs.clipOneContext.data(), {mixedBatchContextRows, condDim}, device);
    auto stackedContext =
        Tensor::fromHostF32(stackedContextHost.data(),
                            {mixedBatchSize * mixedBatchContextRows, condDim},
                            device);

    auto soloZero =
        pingpongSample(weights,
                       {.crossAttnContext = contextZero,
                        .latentLength = clipZeroValidLatentRows,
                        .secondsTotal = clipZeroSecondsTotal},
                       {.steps = batchStepCount,
                        .noiseSource = randomNoiseSource(seedClipZeroLatent)},
                       device)
            .toHostF32();

    auto soloOne =
        pingpongSample(weights,
                       {.crossAttnContext = contextOne,
                        .latentLength = clipOneValidLatentRows,
                        .secondsTotal = clipOneSecondsTotal},
                       {.steps = batchStepCount,
                        .noiseSource = randomNoiseSource(seedClipOneLatent)},
                       device)
            .toHostF32();

    return SoloSamplerReferencePair {
        .clipZero = std::move(soloZero),
        .clipOne = std::move(soloOne),
        .stackedContext = std::move(stackedContext),
    };
}

void verifyBatchSamplerMatchesSolo(SA3DiT::TestSupport::SyntheticWeightsSpec spec,
                                   Device& device)
{
    using namespace SA3DiT::TestSupport;

    auto weights = makeSyntheticWeights(spec, device);
    auto ioDim = weights.config.ioChannels;
    auto reference = runSoloSamplerReferencePair(weights, device);

    auto items = Vector<BatchSampleItem> {
        {.latentLength = clipZeroValidLatentRows,
         .secondsTotal = clipZeroSecondsTotal,
         .noiseSource = randomNoiseSource(seedClipZeroLatent)},
        {.latentLength = clipOneValidLatentRows,
         .secondsTotal = clipOneSecondsTotal,
         .noiseSource = randomNoiseSource(seedClipOneLatent)},
    };
    auto itemsSpan =
        std::span<const BatchSampleItem> {items.data(), items.getSize()};
    auto recordedSteps = 0;

    auto batched = pingpongSampleBatch(weights,
                                       {.crossAttnContext = reference.stackedContext,
                                        .items = itemsSpan,
                                        .promptRowsPerItem = mixedBatchContextRows},
                                       {.steps = batchStepCount,
                                        .onStep =
                                            [&](int done, int total)
                                        {
                                            ++recordedSteps;
                                            check(done == recordedSteps);
                                            check(total == batchStepCount);
                                        }},
                                       device);

    check(recordedSteps == batchStepCount);
    check(batched.size() == mixedBatchSize);
    check(batched[0].rows() == clipZeroValidLatentRows);
    check(batched[0].cols() == ioDim);
    check(batched[1].rows() == clipOneValidLatentRows);
    check(batched[1].cols() == ioDim);

    auto batchZero = batched[0].toHostF32();
    auto batchOne = batched[1].toHostF32();
    check(calculateMaxAbsDifference({batchZero, reference.clipZero})
          <= batchSamplingTolerance);
    check(calculateMaxAbsDifference({batchOne, reference.clipOne})
          <= batchSamplingTolerance);
}
} // namespace

auto tPingpongMatchesHandDerivedRecurrence =
    test("SA3Sampler/pingpongWithLinearModelMatchesHandDerivedRecurrence") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto constantNoise = [](int count)
    { return std::vector<float>(static_cast<std::size_t>(count), fixedNoiseValue); };

    auto model = [&](ComputePass& pass, const Tensor& x, float)
    { return scaleAndAdd(pass, x, velocityGain, x, 0.f, device); };

    constexpr auto steps = 3;
    constexpr auto shape = LatentShape {.rows = 1, .columns = latentColumns};

    auto result = pingpongSampleWithModel(
        model, shape, {.steps = steps, .noiseSource = constantNoise}, device);

    auto actual = result.toHostF32();
    auto expected = referenceFinalValue({.initialValue = fixedNoiseValue,
                                         .steps = steps,
                                         .gain = velocityGain,
                                         .noiseValue = fixedNoiseValue});

    auto worst = 0.f;

    for (auto value: actual)
    {
        worst = std::max(worst, std::abs(value - static_cast<float>(expected)));
    }

    check(worst <= recurrenceTolerance);
};

auto tPingpongLastStepEqualsDenoisedWithZeroTail =
    test("SA3Sampler/pingpongFinalStepDropsToDenoisedAsSigmaReachesZero") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto constantNoise = [](int count)
    {
        return std::vector<float>(static_cast<std::size_t>(count),
                                  zeroTailNoiseValue);
    };

    auto zeroVelocityModel = [&](ComputePass& pass, const Tensor& x, float)
    { return scaleAndAdd(pass, x, 0.f, x, 0.f, device); };

    constexpr auto shape = LatentShape {.rows = 1, .columns = latentColumns};
    constexpr auto singleStep = 1;

    auto result =
        pingpongSampleWithModel(zeroVelocityModel,
                                shape,
                                {.steps = singleStep, .noiseSource = constantNoise},
                                device);

    auto actual = result.toHostF32();

    for (auto value: actual)
    {
        check(std::abs(value - zeroTailNoiseValue) <= zeroTailTolerance);
    }
};

auto tPingpongBatchMixedLengthsMatchesSolo =
    test("SA3Sampler/pingpongBatchMixedLengthsMatchesSoloSampling") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    verifyBatchSamplerMatchesSolo({false}, device);
    verifyBatchSamplerMatchesSolo({true}, device);
};
