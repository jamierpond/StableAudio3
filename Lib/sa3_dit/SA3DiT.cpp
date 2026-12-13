#include "SA3DiT.h"

#include "Ops.h"

#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <sa3_ml/Kernels/Activation.h>
#include <sa3_ml/Kernels/Attention.h>
#include <sa3_ml/Kernels/Linear.h>
#include <sa3_ml/Kernels/Norm.h>
#include <sa3_ml/Kernels/RoPE.h>
#include <sa3_ml/Kernels/SwiGLU.h>
#include <sa3_ml/Kernels/TensorOps.h>

#include <algorithm>
#include <optional>

namespace eacp::SA3DiT
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto selfQuerySlice = 0;
constexpr auto selfKeySlice = 1;
constexpr auto selfValueSlice = 2;
constexpr auto selfDiffQuerySlice = 3;
constexpr auto selfDiffKeySlice = 4;

constexpr auto crossMainKeySlice = 0;
constexpr auto crossStandardValueSlice = 1;
constexpr auto crossDiffKeySlice = 1;
constexpr auto crossDiffValueSlice = 2;

constexpr auto crossMainQuerySlice = 0;
constexpr auto crossDiffQuerySlice = 1;

constexpr auto selfScalePart = 0;
constexpr auto selfShiftPart = 1;
constexpr auto selfGatePart = 2;
constexpr auto feedForwardScalePart = 3;
constexpr auto feedForwardShiftPart = 4;
constexpr auto feedForwardGatePart = 5;

struct LayerContext
{
    const DiTConfig& config;
    const LayerWeights& layer;
    Device& device;
};

struct BlockExecutionContext
{
    const DiTConfig& config;
    const LayerWeights& layer;
    const Tensor& rotaryInvFreq;
    BatchSequenceLayout layout;
    int segmentRows = 0;
    Device& device;
};

struct SelfAttentionBranchSlices
{
    int querySlice = 0;
    int keySlice = 0;
};

struct CrossAttentionBranchInputs
{
    TensorView query;
    const Tensor& keys;
    TensorView values;
};

BatchSequenceLayout resolveBlockSequenceLayout(const DiTConfig& config,
                                               const PromptBlockInputs& inputs)
{
    auto resolved = inputs.layout;
    auto condBatchRows = inputs.globalCondBase.rows();

    if (resolved.batchSize <= 1 && condBatchRows > 1)
    {
        resolved.batchSize = condBatchRows;
    }

    resolved.batchSize = std::max(resolved.batchSize, 1);

    if (resolved.maxLatentRows <= 0)
    {
        auto rowsPerSegment = inputs.hiddenStates.rows() / resolved.batchSize;
        resolved.maxLatentRows =
            std::max(rowsPerSegment - config.numMemoryTokens, 0);
    }

    if (resolved.promptRowsPerItem <= 0)
    {
        resolved.promptRowsPerItem = inputs.prompt.keys.rows() / resolved.batchSize;
    }

    return resolved;
}

BatchSequenceLayout resolveBatchForwardLayout(const BatchPromptForwardInputs& inputs)
{
    auto resolved = inputs.layout;
    auto conditioningCount = static_cast<int>(inputs.conditioning.size());

    if (resolved.batchSize <= 1 && conditioningCount > 1)
    {
        resolved.batchSize = conditioningCount;
    }

    resolved.batchSize = std::max(resolved.batchSize, 1);

    if (resolved.maxLatentRows <= 0)
    {
        resolved.maxLatentRows = inputs.latent.rows() / resolved.batchSize;
    }

    if (resolved.promptRowsPerItem <= 0 && !inputs.prompt.layers.empty())
    {
        resolved.promptRowsPerItem =
            inputs.prompt.layers[0].keys.rows() / resolved.batchSize;
    }

    return resolved;
}

AttentionOptions buildSelfAttentionOptions(const BlockExecutionContext& context)
{
    auto hasMultipleSegments = context.layout.batchSize > 1;
    auto hasPerSegmentKeyLengths = context.layout.validSequenceLengths.isValid();

    if (!hasMultipleSegments && !hasPerSegmentKeyLengths)
    {
        return {};
    }

    return AttentionOptions {
        .segments =
            {
                .querySegmentRows = context.segmentRows,
                .keySegmentRows = context.segmentRows,
                .validKeyLengths = context.layout.validSequenceLengths,
            },
    };
}

AttentionOptions buildCrossAttentionOptions(const BlockExecutionContext& context)
{
    if (context.layout.batchSize <= 1)
    {
        return {};
    }

    return AttentionOptions {
        .segments =
            {
                .querySegmentRows = context.segmentRows,
                .keySegmentRows = context.layout.promptRowsPerItem,
            },
    };
}

Tensor addLocalConditioning(ComputePass& pass,
                            const BlockExecutionContext& context,
                            Tensor hiddenStates)
{
    auto& config = context.config;
    auto& layer = context.layer;
    auto& device = context.device;
    auto zeros = Vector<float>(config.localAddCondDim);
    auto zerosTensor =
        Tensor::fromHostF32(zeros.data(), {1, config.localAddCondDim}, device);
    auto localHidden = linear(pass,
                              zerosTensor,
                              layer.toLocalEmbed0Weight,
                              &layer.toLocalEmbed0Bias,
                              device);
    localHidden = applyActivation(pass, localHidden, ActivationKind::SiLU, device);
    auto localEmbedding = linear(pass,
                                 localHidden,
                                 layer.toLocalEmbed2Weight,
                                 &layer.toLocalEmbed2Bias,
                                 device);

    return addBroadcastRow(
        pass,
        hiddenStates,
        {localEmbedding, config.numMemoryTokens, context.segmentRows},
        device);
}

Tensor runSelfAttentionBranch(ComputePass& pass,
                              const BlockExecutionContext& context,
                              const Tensor& qkv,
                              SelfAttentionBranchSlices slices)
{
    auto& config = context.config;
    auto& layer = context.layer;
    auto& device = context.device;
    auto embedDimCount = config.embedDim;

    auto querySlice = qkv.columns(slices.querySlice * embedDimCount, embedDimCount);
    auto keySlice = qkv.columns(slices.keySlice * embedDimCount, embedDimCount);
    auto valueSlice = qkv.columns(selfValueSlice * embedDimCount, embedDimCount);

    auto normedQuery = rmsNormPerHead(pass,
                                      querySlice,
                                      layer.selfAttnQNormGamma,
                                      config.headDim,
                                      config.qkNormEpsilon,
                                      device);
    auto normedKey = rmsNormPerHead(pass,
                                    keySlice,
                                    layer.selfAttnKNormGamma,
                                    config.headDim,
                                    config.qkNormEpsilon,
                                    device);

    auto rotatedQuery = applyRoPE(pass,
                                  normedQuery,
                                  context.rotaryInvFreq,
                                  config.numHeads,
                                  config.headDim,
                                  context.segmentRows,
                                  device);
    auto rotatedKey = applyRoPE(pass,
                                normedKey,
                                context.rotaryInvFreq,
                                config.numHeads,
                                config.headDim,
                                context.segmentRows,
                                device);

    auto options = buildSelfAttentionOptions(context);
    return attention(pass,
                     rotatedQuery,
                     rotatedKey,
                     valueSlice,
                     config.numHeads,
                     config.headDim,
                     options,
                     device);
}

Tensor computeSelfAttentionOutput(ComputePass& pass,
                                  const BlockExecutionContext& context,
                                  const Tensor& modulatedInput)
{
    auto qkv = linear(pass,
                      modulatedInput,
                      context.layer.selfAttnQKVWeight,
                      nullptr,
                      context.device);
    auto mainAttention =
        runSelfAttentionBranch(pass, context, qkv, {selfQuerySlice, selfKeySlice});

    if (!context.config.differential)
    {
        return mainAttention;
    }

    auto diffAttention = runSelfAttentionBranch(
        pass, context, qkv, {selfDiffQuerySlice, selfDiffKeySlice});
    return subtract(pass, mainAttention, diffAttention, context.device);
}

PromptKeys computePromptKeys(ComputePass& pass,
                             const LayerContext& context,
                             const Tensor& projectedContext)
{
    auto& config = context.config;
    auto& layer = context.layer;
    auto& device = context.device;
    auto embedDimCount = config.embedDim;
    auto keysAndValues =
        linear(pass, projectedContext, layer.crossAttnKVWeight, nullptr, device);

    auto normalizeKeySlice = [&](int sliceIndex)
    {
        return rmsNormPerHead(
            pass,
            keysAndValues.columns(sliceIndex * embedDimCount, embedDimCount),
            layer.crossAttnKNormGamma,
            config.headDim,
            config.qkNormEpsilon,
            device);
    };

    if (!config.differential)
    {
        return PromptKeys {
            .keys = normalizeKeySlice(crossMainKeySlice),
            .diffKeys = std::nullopt,
            .keysAndValues = std::move(keysAndValues),
            .valueColumn = crossStandardValueSlice * embedDimCount,
        };
    }

    return PromptKeys {
        .keys = normalizeKeySlice(crossMainKeySlice),
        .diffKeys = normalizeKeySlice(crossDiffKeySlice),
        .keysAndValues = std::move(keysAndValues),
        .valueColumn = crossDiffValueSlice * embedDimCount,
    };
}

Tensor projectContext(ComputePass& pass,
                      const Weights& weights,
                      const Tensor& crossAttnContext,
                      Device& device)
{
    auto projected =
        linear(pass, crossAttnContext, weights.toCondEmbed0Weight, nullptr, device);
    projected = applyActivation(pass, projected, ActivationKind::SiLU, device);
    return linear(pass, projected, weights.toCondEmbed2Weight, nullptr, device);
}

Tensor runCrossAttentionBranch(ComputePass& pass,
                               const BlockExecutionContext& context,
                               const CrossAttentionBranchInputs& branch)
{
    auto& config = context.config;
    auto& layer = context.layer;
    auto& device = context.device;

    auto normedQuery = rmsNormPerHead(pass,
                                      branch.query,
                                      layer.crossAttnQNormGamma,
                                      config.headDim,
                                      config.qkNormEpsilon,
                                      device);
    auto options = buildCrossAttentionOptions(context);

    return attention(pass,
                     normedQuery,
                     branch.keys,
                     branch.values,
                     config.numHeads,
                     config.headDim,
                     options,
                     device);
}

Tensor computeCrossAttentionOutput(ComputePass& pass,
                                   const BlockExecutionContext& context,
                                   const Tensor& normalizedInput,
                                   const PromptKeys& prompt)
{
    auto& config = context.config;
    auto& layer = context.layer;
    auto& device = context.device;
    auto embedDimCount = config.embedDim;
    auto projectedQueries =
        linear(pass, normalizedInput, layer.crossAttnQWeight, nullptr, device);

    if (!config.differential)
    {
        return runCrossAttentionBranch(
            pass, context, {projectedQueries, prompt.keys, prompt.values()});
    }

    auto mainQuery =
        projectedQueries.columns(crossMainQuerySlice * embedDimCount, embedDimCount);
    auto diffQuery =
        projectedQueries.columns(crossDiffQuerySlice * embedDimCount, embedDimCount);

    auto mainCross = runCrossAttentionBranch(
        pass, context, {mainQuery, prompt.keys, prompt.values()});
    auto diffCross = runCrossAttentionBranch(
        pass, context, {diffQuery, *prompt.diffKeys, prompt.values()});

    return subtract(pass, mainCross, diffCross, device);
}
} // namespace

Tensor timestepEmbeddingBatch(ComputePass& pass,
                              const Weights& weights,
                              std::span<const float> timesteps,
                              Device& device)
{
    auto& config = weights.config;
    auto batchSize = static_cast<int>(timesteps.size());
    auto timestepTensor = Tensor::fromHostF32(timesteps.data(), {batchSize}, device);

    auto fourierTensor =
        expoFourierFeaturesBatch(pass,
                                 {timestepTensor,
                                  config.timestepFeaturesDim,
                                  {config.timestepMinFreq, config.timestepMaxFreq}},
                                 device);

    auto hidden = linear(pass,
                         fourierTensor,
                         weights.toTimestepEmbed0Weight,
                         &weights.toTimestepEmbed0Bias,
                         device);
    hidden = applyActivation(pass, hidden, ActivationKind::SiLU, device);
    return linear(pass,
                  hidden,
                  weights.toTimestepEmbed2Weight,
                  &weights.toTimestepEmbed2Bias,
                  device);
}

Tensor timestepEmbedding(ComputePass& pass,
                         const Weights& weights,
                         float timestep,
                         Device& device)
{
    return timestepEmbeddingBatch(
        pass, weights, std::span<const float> {&timestep, 1}, device);
}

Tensor globalConditioningBatch(ComputePass& pass,
                               const Weights& weights,
                               std::span<const ConditioningInputs> items,
                               Device& device)
{
    auto& config = weights.config;
    auto batchSize = static_cast<int>(items.size());
    auto timesteps = Vector<float>(batchSize);
    auto normalizedSeconds = Vector<float>(batchSize);

    for (auto index = 0; index < batchSize; ++index)
    {
        const auto& item = items[static_cast<std::size_t>(index)];
        auto clampedSeconds = std::clamp(
            item.secondsTotal, config.secondsMinVal, config.secondsMaxVal);
        timesteps[index] = item.timestep;
        normalizedSeconds[index] = clampedSeconds / config.secondsMaxVal;
    }

    auto timestepEmbed = timestepEmbeddingBatch(
        pass,
        weights,
        std::span<const float> {timesteps.data(), timesteps.getSize()},
        device);

    auto secondsTensor =
        Tensor::fromHostF32(normalizedSeconds.data(), {batchSize}, device);
    auto secondsFourierTensor =
        expoFourierFeaturesBatch(pass,
                                 {secondsTensor,
                                  config.timestepFeaturesDim,
                                  {config.timestepMinFreq, config.timestepMaxFreq}},
                                 device);

    auto secondsRaw = linear(pass,
                             secondsFourierTensor,
                             weights.secondsEmbedWeight,
                             &weights.secondsEmbedBias,
                             device);

    auto globalEmbed =
        linear(pass, secondsRaw, weights.toGlobalEmbed0Weight, nullptr, device);
    globalEmbed = applyActivation(pass, globalEmbed, ActivationKind::SiLU, device);
    globalEmbed =
        linear(pass, globalEmbed, weights.toGlobalEmbed2Weight, nullptr, device);
    globalEmbed = add(pass, globalEmbed, timestepEmbed, device);

    auto base = linear(pass,
                       globalEmbed,
                       weights.globalCondEmbedder0Weight,
                       &weights.globalCondEmbedder0Bias,
                       device);
    base = applyActivation(pass, base, ActivationKind::SiLU, device);
    return linear(pass,
                  base,
                  weights.globalCondEmbedder2Weight,
                  &weights.globalCondEmbedder2Bias,
                  device);
}

Tensor globalConditioning(ComputePass& pass,
                          const Weights& weights,
                          const ConditioningInputs& inputs,
                          Device& device)
{
    return globalConditioningBatch(
        pass, weights, std::span<const ConditioningInputs> {&inputs, 1}, device);
}

Buffer makeValidSequenceLengthsBuffer(const DiTConfig& config,
                                      std::span<const int> validLatentLengths,
                                      Device& device)
{
    auto count = static_cast<int>(validLatentLengths.size());
    auto sequenceLengths = Vector<std::uint32_t>(count);

    for (auto index = 0; index < count; ++index)
    {
        auto rawLength = validLatentLengths[static_cast<std::size_t>(index)];
        auto clampedLatentRows = std::max(rawLength, 0);
        auto validTotalRows = config.numMemoryTokens + clampedLatentRows;
        sequenceLengths[index] = static_cast<std::uint32_t>(validTotalRows);
    }

    return makeUIntBuffer(sequenceLengths, device);
}

Tensor transformerBlock(ComputePass& pass,
                        const TransformerBlockLayer& blockLayer,
                        const ContextBlockInputs& inputs,
                        Device& device)
{
    auto context = LayerContext {blockLayer.config, blockLayer.weights, device};
    auto prompt = computePromptKeys(pass, context, inputs.crossAttnContext);

    return transformerBlock(pass,
                            blockLayer,
                            {inputs.hiddenStates,
                             inputs.globalCondBase,
                             prompt,
                             inputs.applyLocalConditioning,
                             inputs.layout},
                            device);
}

Tensor transformerBlock(ComputePass& pass,
                        const TransformerBlockLayer& blockLayer,
                        const PromptBlockInputs& inputs,
                        Device& device)
{
    auto& config = blockLayer.config;
    auto& layer = blockLayer.weights;
    auto& hiddenStates = inputs.hiddenStates;
    auto embedDimCount = config.embedDim;
    auto totalRows = hiddenStates.rows();
    auto resolvedLayout = resolveBlockSequenceLayout(config, inputs);
    auto segmentRows = totalRows / resolvedLayout.batchSize;

    auto context = BlockExecutionContext {
        .config = config,
        .layer = layer,
        .rotaryInvFreq = blockLayer.rotaryInvFreq,
        .layout = resolvedLayout,
        .segmentRows = segmentRows,
        .device = device,
    };

    auto modulation =
        addRowBroadcast(pass, inputs.globalCondBase, layer.toScaleShiftGate, device);

    auto modulationPart = [&](int partIndex)
    { return modulation.columns(partIndex * embedDimCount, embedDimCount); };

    auto scaleSelf = modulationPart(selfScalePart);
    auto shiftSelf = modulationPart(selfShiftPart);
    auto gateSelf = modulationPart(selfGatePart);
    auto scaleFf = modulationPart(feedForwardScalePart);
    auto shiftFf = modulationPart(feedForwardShiftPart);
    auto gateFf = modulationPart(feedForwardGatePart);

    auto normedSelf = rmsNorm(
        pass, hiddenStates, layer.preNormGamma, config.rmsNormEpsilon, device);
    auto modulatedSelf =
        adaLNModulate(pass, normedSelf, {scaleSelf, shiftSelf, segmentRows}, device);

    auto attnOut = computeSelfAttentionOutput(pass, context, modulatedSelf);
    auto attnFlat = reshape(std::move(attnOut), {totalRows, embedDimCount});
    auto attnProj = linear(pass, attnFlat, layer.selfAttnOutWeight, nullptr, device);
    auto gatedSelf = sigmoidGate(pass, attnProj, {gateSelf, segmentRows}, device);

    auto afterSelf = add(pass, hiddenStates, gatedSelf, device);

    auto normedCross = rmsNorm(
        pass, afterSelf, layer.crossAttendNormGamma, config.rmsNormEpsilon, device);
    auto crossOut =
        computeCrossAttentionOutput(pass, context, normedCross, inputs.prompt);
    auto crossFlat = reshape(std::move(crossOut), {totalRows, embedDimCount});
    auto crossProj =
        linear(pass, crossFlat, layer.crossAttnOutWeight, nullptr, device);

    auto afterCross = add(pass, afterSelf, crossProj, device);

    if (inputs.applyLocalConditioning)
    {
        afterCross = addLocalConditioning(pass, context, std::move(afterCross));
    }

    auto normedFf =
        rmsNorm(pass, afterCross, layer.ffNormGamma, config.rmsNormEpsilon, device);
    auto modulatedFf =
        adaLNModulate(pass, normedFf, {scaleFf, shiftFf, segmentRows}, device);
    auto ffOut = swiGLU(pass,
                        modulatedFf,
                        layer.ff0ProjWeight,
                        layer.ff0ProjBias,
                        layer.ff2Weight,
                        layer.ff2Bias,
                        device);
    auto gatedFf = sigmoidGate(pass, ffOut, {gateFf, segmentRows}, device);

    return add(pass, afterCross, gatedFf, device);
}

Prompt preparePrompt(ComputePass& pass,
                     const Weights& weights,
                     const Tensor& crossAttnContext,
                     Device& device)
{
    auto projected = projectContext(pass, weights, crossAttnContext, device);
    auto prompt = Prompt {};
    prompt.layers.reserve(weights.layers.size());

    for (const auto& layer: weights.layers)
    {
        auto context = LayerContext {weights.config, layer, device};
        prompt.layers.push_back(computePromptKeys(pass, context, projected));
    }

    return prompt;
}

Prompt preparePrompt(const Weights& weights,
                     const Tensor& crossAttnContext,
                     Device& device)
{
    auto prompt = std::optional<Prompt> {};
    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        prompt = preparePrompt(pass, weights, crossAttnContext, device);
    }

    commands.commit();
    return std::move(*prompt);
}

Tensor forwardBatch(ComputePass& pass,
                    const Weights& weights,
                    const BatchPromptForwardInputs& inputs,
                    Device& device)
{
    auto& config = weights.config;
    auto& latent = inputs.latent;
    auto resolvedLayout = resolveBatchForwardLayout(inputs);
    auto maxLatentRows = resolvedLayout.maxLatentRows;
    auto segmentRows = config.numMemoryTokens + maxLatentRows;

    auto preprocessed =
        linear(pass, latent, weights.preprocessConvWeight, nullptr, device);
    preprocessed = add(pass, preprocessed, latent, device);

    auto projectedIn =
        linear(pass, preprocessed, weights.projectInWeight, nullptr, device);
    auto sequence = prependRowsPerSegment(
        pass, projectedIn, {weights.memoryTokens, maxLatentRows}, device);

    auto globalCondBase =
        globalConditioningBatch(pass, weights, inputs.conditioning, device);

    for (auto layerIndex = std::size_t {0}; layerIndex < weights.layers.size();
         ++layerIndex)
    {
        auto blockLayer = TransformerBlockLayer {
            config, weights.layers[layerIndex], weights.rotaryInvFreq};
        sequence = transformerBlock(pass,
                                    blockLayer,
                                    {sequence,
                                     globalCondBase,
                                     inputs.prompt.layers[layerIndex],
                                     false,
                                     resolvedLayout},
                                    device);
        auto observerBlockIndex = static_cast<int>(layerIndex);
        inputs.afterBlock(pass, observerBlockIndex, sequence);
    }

    auto latentOut = sliceRowsPerSegment(pass,
                                         sequence,
                                         {.segmentRows = segmentRows,
                                          .start = config.numMemoryTokens,
                                          .length = maxLatentRows},
                                         device);
    auto projectedOut =
        linear(pass, latentOut, weights.projectOutWeight, nullptr, device);
    auto postprocessed =
        linear(pass, projectedOut, weights.postprocessConvWeight, nullptr, device);
    return add(pass, postprocessed, projectedOut, device);
}

Tensor forwardBatch(ComputePass& pass,
                    const Weights& weights,
                    const BatchContextForwardInputs& inputs,
                    Device& device)
{
    auto prompt = preparePrompt(pass, weights, inputs.crossAttnContext, device);
    auto conditioningCount = static_cast<int>(inputs.conditioning.size());
    auto batchSize = std::max(conditioningCount, 1);
    auto maxLatentRows = inputs.latent.rows() / batchSize;
    auto promptRowsPerItem = inputs.crossAttnContext.rows() / batchSize;

    auto validLengthsBuffer = std::optional<Buffer> {};
    auto validSequenceRange = BufferRange {};

    if (!inputs.validLatentLengths.empty())
    {
        validLengthsBuffer.emplace(makeValidSequenceLengthsBuffer(
            weights.config, inputs.validLatentLengths, device));
        validSequenceRange = BufferRange::of(*validLengthsBuffer);
    }

    auto layout = BatchSequenceLayout {
        .batchSize = batchSize,
        .maxLatentRows = maxLatentRows,
        .promptRowsPerItem = promptRowsPerItem,
        .validSequenceLengths = validSequenceRange,
    };

    return forwardBatch(
        pass, weights, {inputs.latent, inputs.conditioning, prompt, layout}, device);
}

Tensor forward(ComputePass& pass,
               const Weights& weights,
               const PromptForwardInputs& inputs,
               Device& device)
{
    auto conditioningSpan =
        std::span<const ConditioningInputs> {&inputs.conditioning, 1};
    auto promptRows =
        inputs.prompt.layers.empty() ? 0 : inputs.prompt.layers[0].keys.rows();
    auto layout = BatchSequenceLayout {
        .batchSize = 1,
        .maxLatentRows = inputs.latent.rows(),
        .promptRowsPerItem = promptRows,
    };

    return forwardBatch(
        pass,
        weights,
        {inputs.latent, conditioningSpan, inputs.prompt, layout, inputs.afterBlock},
        device);
}

Tensor forward(ComputePass& pass,
               const Weights& weights,
               const ContextForwardInputs& inputs,
               Device& device)
{
    auto conditioningSpan =
        std::span<const ConditioningInputs> {&inputs.conditioning, 1};
    return forwardBatch(pass,
                        weights,
                        {inputs.latent, conditioningSpan, inputs.crossAttnContext},
                        device);
}
} // namespace eacp::SA3DiT
