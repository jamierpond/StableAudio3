#include "TransformerResamplingBlock.h"

#include "GpuOps.h"

#include <eacp/ML/Kernels/TensorOps.h>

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
        throw std::invalid_argument(
            "SA3Codec: a chunked transformer stack needs its rows to be a whole "
            "number of chunks - pad the input to the chunk size first");
}

namespace
{
Tensor runChunkedStack(ComputePass& pass,
                       const Tensor& input,
                       int effectiveChunkSize,
                       std::span<const CodecBlockWeights> layers,
                       Device& device)
{
    checkChunkedRows(input.rows(), effectiveChunkSize);

    auto band =
        AttentionBand {effectiveChunkSize, effectiveChunkSize, effectiveChunkSize};
    auto x = std::optional<Tensor> {};

    for (const auto& layer: layers)
        x = applyCodecTransformerBlock(
            pass, x.has_value() ? *x : input, layer, band, device);

    return std::move(*x);
}

Tensor runSlidingWindowStack(const Tensor& input,
                             const std::vector<CodecBlockWeights>& layers,
                             const AttentionBand& band,
                             Device& device)
{
    auto x = std::optional<Tensor> {};

    // A command buffer per layer, not one for the stack: a layer's temporaries
    // go back to the device's BufferPool as the layer ends, and the pool hands
    // them to the next layer only once the GPU has finished the submission
    // that used them. One buffer for all twelve keeps every temporary of every
    // layer out of the pool until the whole stack is done.
    for (const auto& layer: layers)
    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            x = applyCodecTransformerBlock(
                pass, x.has_value() ? *x : input, layer, band, device);
        }

        commands.commit();
    }

    return std::move(*x);
}

Tensor applyChunkMidpointShift(ComputePass& pass,
                               const Tensor& folded,
                               const ResamplingBlockWeights& weights,
                               Device& device)
{
    auto effectiveChunkSize = weights.chunkSize + weights.chunkSize / weights.stride;
    auto split = weights.transformerDepth / 2;
    auto shift = effectiveChunkSize / 2;

    auto allLayers = std::span<const CodecBlockWeights> {weights.layers};
    auto firstLayerCount = (std::size_t) split;
    auto secondLayerCount = (std::size_t) (weights.transformerDepth - split);

    auto firstOut = runChunkedStack(
        pass, folded, effectiveChunkSize, allLayers.first(firstLayerCount), device);

    auto headPad = sliceRows(pass, firstOut, 0, shift, device);
    auto tailPad = sliceRows(pass, firstOut, firstOut.rows() - shift, shift, device);
    auto padded = ML::concatRows(pass, {headPad, firstOut, tailPad}, device);

    auto secondOut =
        runChunkedStack(pass,
                        padded,
                        effectiveChunkSize,
                        allLayers.subspan(firstLayerCount, secondLayerCount),
                        device);

    return sliceRows(pass, secondOut, shift, firstOut.rows(), device);
}
} // namespace

Tensor applyTransformerResamplingBlock(const Tensor& input,
                                       const ResamplingBlockWeights& weights,
                                       Device& device)
{
    auto inputSegSize = weights.isEncoder ? weights.stride : 1;
    auto outputSegSize = weights.isEncoder ? 1 : weights.stride;
    auto subChunkSize = weights.stride + 1;

    auto padModulo = weights.attentionMode == CodecAttentionMode::ChunkMidpointShift
                         ? weights.chunkSize
                         : inputSegSize;

    auto folded = std::optional<Tensor> {};

    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            auto x = std::optional<Tensor> {};

            if (weights.isEncoder)
            {
                auto padded = padRowsWithZeros(pass, input, padModulo, device);
                x = applyWNConv1d(pass, padded, weights.mapping, device);
            }
            else
            {
                auto decoderPadModulo =
                    weights.attentionMode == CodecAttentionMode::ChunkMidpointShift
                        ? weights.chunkSize / weights.stride
                        : inputSegSize;
                x = padRowsWithZeros(pass, input, decoderPadModulo, device);
            }

            folded = foldWithNewTokens(
                pass, *x, inputSegSize, outputSegSize, weights.newTokens, device);
        }

        commands.commit();
    }

    auto stacked = std::optional<Tensor> {};

    if (weights.attentionMode == CodecAttentionMode::ChunkMidpointShift)
    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            stacked = applyChunkMidpointShift(pass, *folded, weights, device);
        }

        commands.commit();
    }
    else
    {
        auto radius = weights.slidingWindowRadiusChunks * subChunkSize;
        auto band = AttentionBand {radius, radius, folded->rows()};
        stacked = runSlidingWindowStack(*folded, weights.layers, band, device);
    }

    auto result = std::optional<Tensor> {};

    {
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            auto unfolded = unfoldLastSegment(
                pass, *stacked, subChunkSize, outputSegSize, device);

            result = weights.isEncoder
                         ? std::move(unfolded)
                         : applyWNConv1d(pass, unfolded, weights.mapping, device);
        }

        commands.commit();
    }

    return std::move(*result);
}
} // namespace eacp::SA3Codec
