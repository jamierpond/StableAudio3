#include "TransformerResamplingBlock.h"

#include "GpuOps.h"

#include <sa3_ml/Kernels/TensorOps.h>
#include <sa3_ml/Tensor/StorageReuse.h>

#include <optional>
#include <span>
#include <stdexcept>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

void checkChunkedRows(int rows, int effectiveChunkSize)
{
    if (effectiveChunkSize <= 0 || rows % effectiveChunkSize != 0)
    {
        throw std::invalid_argument(
            "SA3Codec: a chunked transformer stack needs its rows to be a whole "
            "number of chunks - pad the input to the chunk size first");
    }
}

namespace
{
struct ChunkedLayerSpan
{
    std::span<const CodecBlockWeights> layers;
    int effectiveChunkSize = 0;
};

Tensor runChunkedStack(ComputePass& pass,
                       const Tensor& input,
                       const ChunkedLayerSpan& stack,
                       Device& device)
{
    checkChunkedRows(input.rows(), stack.effectiveChunkSize);

    auto band = AttentionBand {stack.effectiveChunkSize,
                               stack.effectiveChunkSize,
                               stack.effectiveChunkSize};
    auto current = std::optional<Tensor> {};

    for (const auto& layer: stack.layers)
    {
        const auto& layerInput = current.has_value() ? *current : input;
        current = applyCodecTransformerBlock(
            pass, layerInput, {.weights = layer, .band = band}, device);
    }

    return std::move(*current);
}

Tensor runSlidingWindowStack(const Tensor& input,
                             const std::vector<CodecBlockWeights>& layers,
                             const AttentionBand& band,
                             Device& device)
{
    auto current = std::optional<Tensor> {};

    // A command buffer per layer, not one for the stack: a layer's temporaries
    // go back to the device's StorageReuse as the layer ends, and recycle()
    // hands them to the next layer once the GPU has finished the submission
    // that used them. One buffer for all twelve keeps every temporary of every
    // layer alive until the whole stack is done.
    for (const auto& layer: layers)
    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            const auto& layerInput = current.has_value() ? *current : input;
            current = applyCodecTransformerBlock(
                pass, layerInput, {.weights = layer, .band = band}, device);
        }

        commands.commit();
        StorageReuse::recycle(device);
    }

    return std::move(*current);
}

Tensor applyChunkMidpointShift(ComputePass& pass,
                               const Tensor& folded,
                               const ResamplingBlockWeights& weights,
                               Device& device)
{
    constexpr auto midpointDivisor = 2;
    auto effectiveChunkSize = weights.chunkSize + weights.chunkSize / weights.stride;
    auto split = weights.transformerDepth / midpointDivisor;
    auto shift = effectiveChunkSize / midpointDivisor;

    auto allLayers = std::span<const CodecBlockWeights> {weights.layers};
    auto firstLayerCount = (std::size_t) split;
    auto secondLayerCount = (std::size_t) (weights.transformerDepth - split);

    auto firstOut = runChunkedStack(pass,
                                    folded,
                                    {.layers = allLayers.first(firstLayerCount),
                                     .effectiveChunkSize = effectiveChunkSize},
                                    device);

    auto headPad = sliceRows(pass, firstOut, 0, shift, device);
    auto tailPad = sliceRows(pass, firstOut, firstOut.rows() - shift, shift, device);
    auto padded = ML::concatRows(pass, {headPad, firstOut, tailPad}, device);

    auto secondOut = runChunkedStack(
        pass,
        padded,
        {.layers = allLayers.subspan(firstLayerCount, secondLayerCount),
         .effectiveChunkSize = effectiveChunkSize},
        device);

    return sliceRows(pass, secondOut, shift, firstOut.rows(), device);
}

Tensor foldResamplingInput(const Tensor& input,
                           const ResamplingBlockWeights& weights,
                           Device& device)
{
    auto inputSegmentSize = weights.isEncoder ? weights.stride : 1;
    auto outputSegmentSize = weights.isEncoder ? 1 : weights.stride;
    auto usesChunkMidpoint =
        weights.attentionMode == CodecAttentionMode::ChunkMidpointShift;

    auto folded = std::optional<Tensor> {};
    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        auto mapped = std::optional<Tensor> {};

        if (weights.isEncoder)
        {
            auto encoderPadModulo =
                usesChunkMidpoint ? weights.chunkSize : inputSegmentSize;
            auto padded = padRowsWithZeros(pass, input, encoderPadModulo, device);
            mapped = applyWNConv1d(pass, padded, weights.mapping, device);
        }
        else
        {
            auto decoderPadModulo = usesChunkMidpoint
                                        ? weights.chunkSize / weights.stride
                                        : inputSegmentSize;
            mapped = padRowsWithZeros(pass, input, decoderPadModulo, device);
        }

        folded = foldWithNewTokens(pass,
                                   *mapped,
                                   {.inputSegmentSize = inputSegmentSize,
                                    .outputSegmentSize = outputSegmentSize,
                                    .newTokens = weights.newTokens},
                                   device);
    }

    commands.commit();
    return std::move(*folded);
}

Tensor unfoldResamplingOutput(const Tensor& stacked,
                              const ResamplingBlockWeights& weights,
                              Device& device)
{
    auto subChunkSize = weights.stride + 1;
    auto outputSegmentSize = weights.isEncoder ? 1 : weights.stride;

    auto result = std::optional<Tensor> {};
    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        auto unfolded = unfoldLastSegment(
            pass,
            stacked,
            {.subChunkSize = subChunkSize, .outputSegmentSize = outputSegmentSize},
            device);

        if (weights.isEncoder)
        {
            result = std::move(unfolded);
        }
        else
        {
            result = applyWNConv1d(pass, unfolded, weights.mapping, device);
        }
    }

    commands.commit();
    return std::move(*result);
}
} // namespace

Tensor applyTransformerResamplingBlock(const Tensor& input,
                                       const ResamplingBlockWeights& weights,
                                       Device& device)
{
    constexpr auto codecScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
    auto storageReuse = StorageReuse {device, codecScratchBudgetBytes};

    auto folded = foldResamplingInput(input, weights, device);
    StorageReuse::recycle(device);
    auto stacked = std::optional<Tensor> {};

    if (weights.attentionMode == CodecAttentionMode::ChunkMidpointShift)
    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            stacked = applyChunkMidpointShift(pass, folded, weights, device);
        }

        commands.commit();
    }
    else
    {
        auto subChunkSize = weights.stride + 1;
        auto radius = weights.slidingWindowRadiusChunks * subChunkSize;
        auto band = AttentionBand {radius, radius, folded.rows()};
        stacked = runSlidingWindowStack(folded, weights.layers, band, device);
    }

    return unfoldResamplingOutput(*stacked, weights, device);
}
} // namespace eacp::SA3Codec
