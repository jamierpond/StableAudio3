#pragma once

#include <NanoTest/NanoTest.h>

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_dit/SA3DiT.h>
#include <sa3_dit/Weights.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>

namespace eacp::SA3DiT::TestSupport
{
constexpr auto standardNormalMean = 0.f;
constexpr auto standardNormalStdDev = 0.25f;
constexpr auto clipZeroValidLatentRows = 5;
constexpr auto clipOneValidLatentRows = 9;
constexpr auto mixedBatchContextRows = 5;
constexpr auto mixedBatchSize = 2;
constexpr auto paddedLatentGarbageValue = 999.f;
constexpr auto clipZeroTimestep = 0.7f;
constexpr auto clipZeroSecondsTotal = 8.f;
constexpr auto clipOneTimestep = 0.3f;
constexpr auto clipOneSecondsTotal = 22.f;
constexpr auto seedClipZeroLatent = std::uint64_t {101};
constexpr auto seedClipOneLatent = std::uint64_t {202};
constexpr auto seedClipZeroContext = std::uint64_t {303};
constexpr auto seedClipOneContext = std::uint64_t {404};

constexpr auto syntheticModulationPartCount = 6;
constexpr auto syntheticFourierMinFrequency = 0.5f;
constexpr auto syntheticFourierMaxFrequency = 10000.f;
constexpr auto syntheticEmbedDim = 16;
constexpr auto syntheticDepth = 2;
constexpr auto syntheticHeads = 2;
constexpr auto syntheticHeadDim = 8;
constexpr auto syntheticCondTokenDim = 12;
constexpr auto syntheticIoChannels = 8;
constexpr auto syntheticMemoryTokens = 4;
constexpr auto syntheticLocalCondDim = 5;
constexpr auto syntheticTimestepFeaturesDim = 8;
constexpr auto syntheticFfInnerDim = 16;
constexpr auto syntheticQkvStandardParts = 3;
constexpr auto syntheticQkvDiffParts = 5;
constexpr auto syntheticCrossQStandardParts = 1;
constexpr auto syntheticCrossQDiffParts = 2;
constexpr auto syntheticCrossKVStandardParts = 2;
constexpr auto syntheticCrossKVDiffParts = 3;
constexpr auto syntheticSwiGLUMultiplier = 2;
constexpr auto syntheticRotaryDivisor = 2;
constexpr auto syntheticInitialSeed = std::uint64_t {500};

struct DeterministicFloatSpec
{
    int count = 0;
    std::uint64_t seed = 0;
};

struct FloatSpanPair
{
    std::span<const float> first;
    std::span<const float> second;
};

struct SingleClipForwardJob
{
    const Weights& weights;
    const Vector<float>& latentHost;
    ConditioningInputs conditioning;
    const Vector<float>& contextHost;
};

struct MixedClipHostInputs
{
    Vector<float> clipZeroLatent;
    Vector<float> clipOneLatent;
    Vector<float> clipZeroContext;
    Vector<float> clipOneContext;
};

struct MixedBatchExpectedOutputs
{
    Vector<float> clipZero;
    Vector<float> clipOne;
    int ioChannelsCount = 0;
    float tolerance = 0.f;
};

struct BatchParityVerification
{
    const Weights& weights;
    GPU::Device& device;
    float tolerance = 0.f;
};

inline Vector<float> makeDeterministicFloats(DeterministicFloatSpec spec)
{
    auto engine = std::mt19937_64 {spec.seed};
    auto distribution =
        std::normal_distribution<float> {standardNormalMean, standardNormalStdDev};
    auto values = Vector<float>(spec.count);

    for (auto index = 0; index < spec.count; ++index)
    {
        values[index] = distribution(engine);
    }

    return values;
}

inline float calculateMaxAbsDifference(FloatSpanPair spans)
{
    nano::check(spans.first.size() == spans.second.size());
    auto worst = 0.f;

    for (auto index = std::size_t {0}; index < spans.second.size(); ++index)
    {
        auto diff = std::abs(spans.first[index] - spans.second[index]);
        worst = std::max(worst, diff);
    }

    return worst;
}

inline Vector<float> runSingleClipForward(const SingleClipForwardJob& job)
{
    auto& device = GPU::Device::shared();
    auto ioChannelsCount = job.weights.config.ioChannels;
    auto condTokenDimCount = job.weights.config.condTokenDim;
    auto latentRows = job.latentHost.size() / ioChannelsCount;
    auto contextRows = job.contextHost.size() / condTokenDimCount;

    auto latentTensor = ML::Tensor::fromHostF32(
        job.latentHost.data(), {latentRows, ioChannelsCount}, device);
    auto contextTensor = ML::Tensor::fromHostF32(
        job.contextHost.data(), {contextRows, condTokenDimCount}, device);

    auto commands = device.makeCommandBuffer();
    auto output =
        ML::Tensor::uninitializedF32({latentRows, ioChannelsCount}, device);

    {
        auto pass = commands.beginCompute();
        output = forward(pass,
                         job.weights,
                         {latentTensor, job.conditioning, contextTensor},
                         device);
    }

    commands.commit();
    auto hostOutput = output.toHostF32();
    auto result = Vector<float>(static_cast<int>(hostOutput.size()));

    for (auto index = 0; index < result.size(); ++index)
    {
        result[index] = hostOutput[static_cast<std::size_t>(index)];
    }

    return result;
}

inline MixedClipHostInputs makeMixedClipHostInputs(const DiTConfig& config)
{
    auto ioChannelsCount = config.ioChannels;
    auto condTokenDimCount = config.condTokenDim;

    return MixedClipHostInputs {
        .clipZeroLatent = makeDeterministicFloats(
            {clipZeroValidLatentRows * ioChannelsCount, seedClipZeroLatent}),
        .clipOneLatent = makeDeterministicFloats(
            {clipOneValidLatentRows * ioChannelsCount, seedClipOneLatent}),
        .clipZeroContext = makeDeterministicFloats(
            {mixedBatchContextRows * condTokenDimCount, seedClipZeroContext}),
        .clipOneContext = makeDeterministicFloats(
            {mixedBatchContextRows * condTokenDimCount, seedClipOneContext}),
    };
}

inline Vector<float> buildMixedPaddedLatentHost(const MixedClipHostInputs& inputs,
                                                const DiTConfig& config)
{
    auto ioChannelsCount = config.ioChannels;
    auto maxRows = clipOneValidLatentRows;
    auto totalFloats = mixedBatchSize * maxRows * ioChannelsCount;
    auto stacked = Vector<float>(totalFloats);
    stacked.assign(totalFloats, paddedLatentGarbageValue);

    for (auto index = 0; index < inputs.clipZeroLatent.size(); ++index)
    {
        stacked[index] = inputs.clipZeroLatent[index];
    }

    auto clipOneOffset = maxRows * ioChannelsCount;

    for (auto index = 0; index < inputs.clipOneLatent.size(); ++index)
    {
        stacked[clipOneOffset + index] = inputs.clipOneLatent[index];
    }

    return stacked;
}

inline Vector<float> stackContextBuffers(const MixedClipHostInputs& inputs)
{
    auto total = inputs.clipZeroContext.size() + inputs.clipOneContext.size();
    auto stacked = Vector<float>(total);

    for (auto index = 0; index < inputs.clipZeroContext.size(); ++index)
    {
        stacked[index] = inputs.clipZeroContext[index];
    }

    auto secondOffset = inputs.clipZeroContext.size();

    for (auto index = 0; index < inputs.clipOneContext.size(); ++index)
    {
        stacked[secondOffset + index] = inputs.clipOneContext[index];
    }

    return stacked;
}

inline void
    checkBatchOutputMatchesExpected(const ML::Tensor& batchOutput,
                                    const MixedBatchExpectedOutputs& expected)
{
    auto hostValues = batchOutput.toHostF32();
    auto batchSpan = std::span<const float> {hostValues.data(), hostValues.size()};

    auto clipZeroCount =
        static_cast<std::size_t>(clipZeroValidLatentRows * expected.ioChannelsCount);
    auto clipOneOffset =
        static_cast<std::size_t>(clipOneValidLatentRows * expected.ioChannelsCount);
    auto clipOneCount =
        static_cast<std::size_t>(clipOneValidLatentRows * expected.ioChannelsCount);

    auto actualClipZero = batchSpan.subspan(0, clipZeroCount);
    auto actualClipOne = batchSpan.subspan(clipOneOffset, clipOneCount);

    auto expectedZeroSpan = std::span<const float> {expected.clipZero.data(),
                                                    expected.clipZero.getSize()};
    auto expectedOneSpan =
        std::span<const float> {expected.clipOne.data(), expected.clipOne.getSize()};

    nano::check(calculateMaxAbsDifference({actualClipZero, expectedZeroSpan})
                <= expected.tolerance);
    nano::check(calculateMaxAbsDifference({actualClipOne, expectedOneSpan})
                <= expected.tolerance);
}

inline MixedBatchExpectedOutputs
    computeMixedBatchExpectedOutputs(const BatchParityVerification& verification,
                                     const MixedClipHostInputs& inputs)
{
    auto condZero = ConditioningInputs {clipZeroTimestep, clipZeroSecondsTotal};
    auto condOne = ConditioningInputs {clipOneTimestep, clipOneSecondsTotal};

    auto soloZero = runSingleClipForward({verification.weights,
                                          inputs.clipZeroLatent,
                                          condZero,
                                          inputs.clipZeroContext});
    auto soloOne = runSingleClipForward({verification.weights,
                                         inputs.clipOneLatent,
                                         condOne,
                                         inputs.clipOneContext});

    return MixedBatchExpectedOutputs {
        .clipZero = std::move(soloZero),
        .clipOne = std::move(soloOne),
        .ioChannelsCount = verification.weights.config.ioChannels,
        .tolerance = verification.tolerance,
    };
}

struct UploadedMixedBatchTensors
{
    ML::Tensor stackedLatent;
    ML::Tensor stackedContext;
    Vector<ConditioningInputs> conditioningItems;
    Vector<int> validLengths;
    GPU::Buffer validSeqBuffer;
    Prompt preparedPrompt;
};

inline UploadedMixedBatchTensors
    uploadMixedBatchTensors(const Weights& weights,
                            const MixedClipHostInputs& hostInputs,
                            GPU::Device& device)
{
    auto ioChannelsCount = weights.config.ioChannels;
    auto condTokenDimCount = weights.config.condTokenDim;
    auto stackedLatentHost = buildMixedPaddedLatentHost(hostInputs, weights.config);
    auto stackedContextHost = stackContextBuffers(hostInputs);

    auto stackedLatent = ML::Tensor::fromHostF32(
        stackedLatentHost.data(),
        {mixedBatchSize * clipOneValidLatentRows, ioChannelsCount},
        device);
    auto stackedContext = ML::Tensor::fromHostF32(
        stackedContextHost.data(),
        {mixedBatchSize * mixedBatchContextRows, condTokenDimCount},
        device);

    auto conditioningItems = Vector<ConditioningInputs> {
        {clipZeroTimestep, clipZeroSecondsTotal},
        {clipOneTimestep, clipOneSecondsTotal},
    };
    auto validLengths =
        Vector<int> {clipZeroValidLatentRows, clipOneValidLatentRows};
    auto validSeqBuffer = makeValidSequenceLengthsBuffer(
        weights.config, {validLengths.data(), validLengths.getSize()}, device);
    auto preparedPrompt = preparePrompt(weights, stackedContext, device);

    return UploadedMixedBatchTensors {
        .stackedLatent = std::move(stackedLatent),
        .stackedContext = std::move(stackedContext),
        .conditioningItems = std::move(conditioningItems),
        .validLengths = std::move(validLengths),
        .validSeqBuffer = std::move(validSeqBuffer),
        .preparedPrompt = std::move(preparedPrompt),
    };
}

inline void
    verifyMixedLengthBatchMatchesSolo(const BatchParityVerification& verification)
{
    const auto& weights = verification.weights;
    auto& device = verification.device;
    auto ioChannelsCount = weights.config.ioChannels;

    auto hostInputs = makeMixedClipHostInputs(weights.config);
    auto expected = computeMixedBatchExpectedOutputs(verification, hostInputs);
    auto uploaded = uploadMixedBatchTensors(weights, hostInputs, device);

    auto observedBlocks = 0;
    auto expectedSeqRows =
        mixedBatchSize * (weights.config.numMemoryTokens + clipOneValidLatentRows);
    auto outShape =
        std::vector<int> {mixedBatchSize * clipOneValidLatentRows, ioChannelsCount};
    auto promptBatchOut = ML::Tensor::uninitializedF32(outShape, device);
    auto contextBatchOut = ML::Tensor::uninitializedF32(outShape, device);

    auto commands = device.makeCommandBuffer();
    {
        auto pass = commands.beginCompute();
        auto layout = BatchSequenceLayout {
            .batchSize = mixedBatchSize,
            .maxLatentRows = clipOneValidLatentRows,
            .promptRowsPerItem = mixedBatchContextRows,
            .validSequenceLengths = GPU::BufferRange::of(uploaded.validSeqBuffer),
        };
        promptBatchOut =
            forwardBatch(pass,
                         weights,
                         {.latent = uploaded.stackedLatent,
                          .conditioning = {uploaded.conditioningItems.data(),
                                           uploaded.conditioningItems.getSize()},
                          .prompt = uploaded.preparedPrompt,
                          .layout = layout,
                          .afterBlock =
                              [&](GPU::ComputePass&, int, const ML::Tensor& hidden)
                          {
                              nano::check(hidden.rows() == expectedSeqRows);
                              ++observedBlocks;
                          }},
                         device);
        contextBatchOut =
            forwardBatch(pass,
                         weights,
                         {.latent = uploaded.stackedLatent,
                          .conditioning = {uploaded.conditioningItems.data(),
                                           uploaded.conditioningItems.getSize()},
                          .crossAttnContext = uploaded.stackedContext,
                          .validLatentLengths = {uploaded.validLengths.data(),
                                                 uploaded.validLengths.getSize()}},
                         device);
    }
    commands.commit();

    nano::check(observedBlocks == static_cast<int>(weights.layers.size()));
    checkBatchOutputMatchesExpected(promptBatchOut, expected);
    checkBatchOutputMatchesExpected(contextBatchOut, expected);
}

struct SyntheticWeightsSpec
{
    bool differential = false;
};

inline ML::Tensor makeSyntheticTensor(std::initializer_list<int> shapeList,
                                      std::uint64_t& seedCounter,
                                      GPU::Device& device)
{
    auto shape = std::vector<int>(shapeList);
    auto count = ML::elementCountOf(shape);
    ++seedCounter;
    auto values = makeDeterministicFloats({count, seedCounter});
    return ML::Tensor::fromHostF32(values.data(), std::move(shape), device);
}

inline DiTConfig makeSyntheticConfig(SyntheticWeightsSpec spec)
{
    return DiTConfig {
        .embedDim = syntheticEmbedDim,
        .depth = syntheticDepth,
        .numHeads = syntheticHeads,
        .headDim = syntheticHeadDim,
        .condTokenDim = syntheticCondTokenDim,
        .ioChannels = syntheticIoChannels,
        .numMemoryTokens = syntheticMemoryTokens,
        .localAddCondDim = syntheticLocalCondDim,
        .timestepFeaturesDim = syntheticTimestepFeaturesDim,
        .timestepMinFreq = syntheticFourierMinFrequency,
        .timestepMaxFreq = syntheticFourierMaxFrequency,
        .secondsMinVal = 0.f,
        .secondsMaxVal = 384.f,
        .rmsNormEpsilon = 1.0e-5f,
        .qkNormEpsilon = 1.0e-6f,
        .differential = spec.differential,
    };
}

inline LayerWeights makeSyntheticLayerWeights(const DiTConfig& config,
                                              std::uint64_t& seedCounter,
                                              GPU::Device& device)
{
    auto embed = config.embedDim;
    auto qkvRows =
        (config.differential ? syntheticQkvDiffParts : syntheticQkvStandardParts)
        * embed;
    auto crossQRows = (config.differential ? syntheticCrossQDiffParts
                                           : syntheticCrossQStandardParts)
                      * embed;
    auto crossKVRows = (config.differential ? syntheticCrossKVDiffParts
                                            : syntheticCrossKVStandardParts)
                       * embed;
    auto ff0Rows = syntheticSwiGLUMultiplier * syntheticFfInnerDim;

    return LayerWeights {
        .preNormGamma = makeSyntheticTensor({embed}, seedCounter, device),
        .selfAttnQNormGamma =
            makeSyntheticTensor({config.headDim}, seedCounter, device),
        .selfAttnKNormGamma =
            makeSyntheticTensor({config.headDim}, seedCounter, device),
        .selfAttnQKVWeight =
            makeSyntheticTensor({qkvRows, embed}, seedCounter, device),
        .selfAttnOutWeight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .crossAttendNormGamma = makeSyntheticTensor({embed}, seedCounter, device),
        .crossAttnQNormGamma =
            makeSyntheticTensor({config.headDim}, seedCounter, device),
        .crossAttnKNormGamma =
            makeSyntheticTensor({config.headDim}, seedCounter, device),
        .crossAttnQWeight =
            makeSyntheticTensor({crossQRows, embed}, seedCounter, device),
        .crossAttnKVWeight =
            makeSyntheticTensor({crossKVRows, embed}, seedCounter, device),
        .crossAttnOutWeight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toLocalEmbed0Weight = makeSyntheticTensor(
            {embed, config.localAddCondDim}, seedCounter, device),
        .toLocalEmbed0Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .toLocalEmbed2Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toLocalEmbed2Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .ffNormGamma = makeSyntheticTensor({embed}, seedCounter, device),
        .ff0ProjWeight = makeSyntheticTensor({ff0Rows, embed}, seedCounter, device),
        .ff0ProjBias = makeSyntheticTensor({ff0Rows}, seedCounter, device),
        .ff2Weight =
            makeSyntheticTensor({embed, syntheticFfInnerDim}, seedCounter, device),
        .ff2Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .toScaleShiftGate = makeSyntheticTensor(
            {syntheticModulationPartCount * embed}, seedCounter, device),
    };
}

inline Weights makeSyntheticWeights(SyntheticWeightsSpec spec, GPU::Device& device)
{
    auto config = makeSyntheticConfig(spec);
    auto seedCounter = syntheticInitialSeed;
    auto embed = config.embedDim;
    auto io = config.ioChannels;
    auto tDim = config.timestepFeaturesDim;

    auto weights = Weights {
        .config = config,
        .preprocessConvWeight = makeSyntheticTensor({io, io}, seedCounter, device),
        .postprocessConvWeight = makeSyntheticTensor({io, io}, seedCounter, device),
        .toCondEmbed0Weight =
            makeSyntheticTensor({embed, config.condTokenDim}, seedCounter, device),
        .toCondEmbed2Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toGlobalEmbed0Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toGlobalEmbed2Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toTimestepEmbed0Weight =
            makeSyntheticTensor({embed, tDim}, seedCounter, device),
        .toTimestepEmbed0Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .toTimestepEmbed2Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .toTimestepEmbed2Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .secondsEmbedWeight =
            makeSyntheticTensor({embed, tDim}, seedCounter, device),
        .secondsEmbedBias = makeSyntheticTensor({embed}, seedCounter, device),
        .memoryTokens = makeSyntheticTensor(
            {config.numMemoryTokens, embed}, seedCounter, device),
        .projectInWeight = makeSyntheticTensor({embed, io}, seedCounter, device),
        .projectOutWeight = makeSyntheticTensor({io, embed}, seedCounter, device),
        .rotaryInvFreq = makeSyntheticTensor(
            {config.headDim / syntheticRotaryDivisor}, seedCounter, device),
        .globalCondEmbedder0Weight =
            makeSyntheticTensor({embed, embed}, seedCounter, device),
        .globalCondEmbedder0Bias = makeSyntheticTensor({embed}, seedCounter, device),
        .globalCondEmbedder2Weight = makeSyntheticTensor(
            {syntheticModulationPartCount * embed, embed}, seedCounter, device),
        .globalCondEmbedder2Bias = makeSyntheticTensor(
            {syntheticModulationPartCount * embed}, seedCounter, device),
    };

    for (auto layer = 0; layer < config.depth; ++layer)
    {
        weights.layers.push_back(
            makeSyntheticLayerWeights(config, seedCounter, device));
    }

    return weights;
}
} // namespace eacp::SA3DiT::TestSupport
