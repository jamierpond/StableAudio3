#include "T5GemmaEncoder.h"

#include "GemmaAttention.h"

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Codegen/PackedVertex.h>
#include <sa3_ml/Kernels/Activation.h>
#include <sa3_ml/Kernels/Attention.h>
#include <sa3_ml/Kernels/Linear.h>
#include <sa3_ml/Kernels/Norm.h>
#include <sa3_ml/Kernels/RoPE.h>
#include <sa3_ml/Kernels/TensorOps.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <span>

namespace eacp::SA3TextEncoder
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto rmsEpsilon = 1e-6f;
constexpr auto ropeTheta = 10000.f;
constexpr auto attentionScale = 0.125f;
constexpr auto attentionSoftcap = 50.f;
constexpr auto gammaIdentityOffset = 1.f;
constexpr auto float32ByteSize = sizeof(float);
constexpr auto float16ByteSize = sizeof(std::uint16_t);
constexpr auto ropePairStep = 2;

struct TensorKey
{
    std::string name;
};

struct RopeConfig
{
    int headDimension = 0;
    float theta = 0.f;
};

struct EmbeddingRowSlice
{
    SafetensorsDType dataType = SafetensorsDType::F32;
    std::span<const std::uint8_t> sourceBytes;
    std::span<float> destination;
};

Tensor loadGammaPlusOne(const SafetensorsFile& file,
                        const TensorKey& key,
                        Device& device)
{
    const auto* entry = file.find(key.name);
    auto values = file.readF32(key.name);

    for (auto& value: values)
    {
        value += gammaIdentityOffset;
    }

    return Tensor::fromHostF32(values.data(), entry->shape, device);
}

Tensor buildInverseFrequencies(const RopeConfig& config, Device& device)
{
    auto half = config.headDimension / ropePairStep;
    auto values = Vector<float>(half);
    auto headDimensionFloat = static_cast<float>(config.headDimension);

    for (auto i = 0; i < half; ++i)
    {
        auto exponentNumerator = static_cast<float>(ropePairStep * i);
        auto exponent = exponentNumerator / headDimensionFloat;
        values[i] = 1.f / std::pow(config.theta, exponent);
    }

    return Tensor::fromHostF32(values.data(), {half}, device);
}

std::size_t selectEmbeddingElementByteSize(SafetensorsDType dataType)
{
    if (dataType == SafetensorsDType::F32)
    {
        return float32ByteSize;
    }

    return float16ByteSize;
}

void decodeEmbeddingRow(const EmbeddingRowSlice& slice)
{
    if (slice.dataType == SafetensorsDType::F32)
    {
        std::memcpy(slice.destination.data(),
                    slice.sourceBytes.data(),
                    slice.destination.size_bytes());
        return;
    }

    for (auto d = std::size_t {0}; d < slice.destination.size(); ++d)
    {
        auto bits = std::uint16_t {};
        auto byteOffset = d * float16ByteSize;
        std::memcpy(&bits, slice.sourceBytes.data() + byteOffset, sizeof(bits));

        if (slice.dataType == SafetensorsDType::BF16)
        {
            slice.destination[d] = bfloat16ToFloat(bits);
        }
        else
        {
            slice.destination[d] = halfToFloat(bits);
        }
    }
}

Tensor gatherTokenEmbeddings(const SafetensorsFile& file,
                             std::span<const int> tokenIds,
                             Device& device)
{
    constexpr auto embedName = "model.encoder.embed_tokens.weight";
    const auto* entry = file.find(embedName);
    const auto* raw = file.rawBytes(embedName);
    auto elementBytes = selectEmbeddingElementByteSize(entry->dtype);

    auto hiddenDimension = static_cast<std::size_t>(T5GemmaEncoder::hiddenSize);
    auto rowByteStride = hiddenDimension * elementBytes;
    auto tokenCount = static_cast<int>(tokenIds.size());
    auto values = Vector<float>(tokenCount * T5GemmaEncoder::hiddenSize);

    for (auto i = std::size_t {0}; i < tokenIds.size(); ++i)
    {
        auto tokenIndex = static_cast<std::size_t>(tokenIds[i]);
        auto rowBytes = std::span<const std::uint8_t> {
            raw + tokenIndex * rowByteStride, rowByteStride};
        auto rowOut =
            std::span<float> {values.data() + i * hiddenDimension, hiddenDimension};
        decodeEmbeddingRow({.dataType = entry->dtype,
                            .sourceBytes = rowBytes,
                            .destination = rowOut});
    }

    auto hiddenFloat = static_cast<float>(T5GemmaEncoder::hiddenSize);
    auto normalizer = std::sqrt(hiddenFloat);

    for (auto& value: values)
    {
        value *= normalizer;
    }

    return Tensor::fromHostF32(
        values.data(), {tokenCount, T5GemmaEncoder::hiddenSize}, device);
}

Buffer buildValidLengthsBuffer(std::span<const int> validLengths, Device& device)
{
    auto segmentCount = static_cast<int>(validLengths.size());
    auto counts = Vector<std::uint32_t> {};
    counts.reserve(segmentCount);

    for (auto length: validLengths)
    {
        auto nonNegativeLength = std::max(0, length);
        auto countValue = static_cast<std::uint32_t>(nonNegativeLength);
        counts.add(countValue);
    }

    return makeUIntBuffer(counts, device);
}

bool isEmptyTokenBatch(const TokenBatch& batch)
{
    return batch.flatIds.empty() || batch.validLengths.empty()
           || batch.sequenceLength <= 0;
}
} // namespace

T5GemmaEncoder::T5GemmaEncoder(LoadedModel loadedModel)
    : model(std::move(loadedModel))
{
}

T5GemmaEncoder::Layer T5GemmaEncoder::loadLayerWeights(const SafetensorsFile& file,
                                                       const LayerPrefix& prefix,
                                                       Device& device)
{
    return Layer {
        .preSelfAttnNormGamma = loadGammaPlusOne(
            file, {prefix.value + "pre_self_attn_layernorm.weight"}, device),
        .postSelfAttnNormGamma = loadGammaPlusOne(
            file, {prefix.value + "post_self_attn_layernorm.weight"}, device),
        .preFeedforwardNormGamma = loadGammaPlusOne(
            file, {prefix.value + "pre_feedforward_layernorm.weight"}, device),
        .postFeedforwardNormGamma = loadGammaPlusOne(
            file, {prefix.value + "post_feedforward_layernorm.weight"}, device),
        .qWeight = file.loadF32(prefix.value + "self_attn.q_proj.weight", device),
        .kWeight = file.loadF32(prefix.value + "self_attn.k_proj.weight", device),
        .vWeight = file.loadF32(prefix.value + "self_attn.v_proj.weight", device),
        .oWeight = file.loadF32(prefix.value + "self_attn.o_proj.weight", device),
        .gateWeight = file.loadF32(prefix.value + "mlp.gate_proj.weight", device),
        .upWeight = file.loadF32(prefix.value + "mlp.up_proj.weight", device),
        .downWeight = file.loadF32(prefix.value + "mlp.down_proj.weight", device),
    };
}

std::optional<T5GemmaEncoder>
    T5GemmaEncoder::load(const std::string& safetensorsPath, Device& device)
{
    auto file = SafetensorsFile::open(FilePath {safetensorsPath});

    if (!file.has_value())
    {
        return std::nullopt;
    }

    auto layers = Vector<Layer> {};
    layers.reserve(numLayers);

    for (auto i = 0; i < numLayers; ++i)
    {
        auto prefix =
            LayerPrefix {"model.encoder.layers." + std::to_string(i) + "."};
        layers.add(loadLayerWeights(*file, prefix, device));
    }

    auto finalNormGamma =
        loadGammaPlusOne(*file, {"model.encoder.norm.weight"}, device);
    auto invFreq = buildInverseFrequencies(
        {.headDimension = headDim, .theta = ropeTheta}, device);

    return T5GemmaEncoder {LoadedModel {.file = std::move(*file),
                                        .layers = std::move(layers),
                                        .finalNormGamma = std::move(finalNormGamma),
                                        .invFreq = std::move(invFreq)}};
}

Tensor T5GemmaEncoder::applyLayerSelfAttention(ComputePass& pass,
                                               const Layer& layer,
                                               const LayerAttentionInput& input,
                                               Device& device) const
{
    auto rows = input.hidden.rows();
    auto normed =
        rmsNorm(pass, input.hidden, layer.preSelfAttnNormGamma, rmsEpsilon, device);

    auto q = linear(pass, normed, layer.qWeight, nullptr, device);
    auto k = linear(pass, normed, layer.kWeight, nullptr, device);
    auto v = linear(pass, normed, layer.vWeight, nullptr, device);

    auto qRope = applyRoPE(
        pass, q, model.invFreq, numHeads, headDim, input.segmentRows, device);
    auto kRope = applyRoPE(
        pass, k, model.invFreq, numHeads, headDim, input.segmentRows, device);

    auto attnOut = gemmaSelfAttention(pass,
                                      {.query = qRope,
                                       .key = kRope,
                                       .value = v,
                                       .validLengths = input.validLengths,
                                       .segmentRows = input.segmentRows},
                                      {.heads = numHeads,
                                       .headDim = headDim,
                                       .scale = attentionScale,
                                       .softcap = attentionSoftcap},
                                      device);

    auto attnFlat = reshape(std::move(attnOut), {rows, hiddenSize});
    auto attnProjected = linear(pass, attnFlat, layer.oWeight, nullptr, device);
    auto attnNormed = rmsNorm(
        pass, attnProjected, layer.postSelfAttnNormGamma, rmsEpsilon, device);

    return add(pass, input.hidden, attnNormed, device);
}

Tensor T5GemmaEncoder::applyLayerFeedforward(ComputePass& pass,
                                             const Layer& layer,
                                             const Tensor& hidden,
                                             Device& device) const
{
    auto normed =
        rmsNorm(pass, hidden, layer.preFeedforwardNormGamma, rmsEpsilon, device);

    auto gate = linear(pass, normed, layer.gateWeight, nullptr, device);
    auto gateActivated =
        applyActivation(pass, gate, ActivationKind::GeluTanh, device);
    auto up = linear(pass, normed, layer.upWeight, nullptr, device);
    auto gated = multiply(pass, gateActivated, up, device);
    auto mlpOut = linear(pass, gated, layer.downWeight, nullptr, device);
    auto mlpNormed =
        rmsNorm(pass, mlpOut, layer.postFeedforwardNormGamma, rmsEpsilon, device);

    return add(pass, hidden, mlpNormed, device);
}

Tensor T5GemmaEncoder::runLayers(ComputePass& pass,
                                 Tensor hidden,
                                 const LayerStackSlice& slice,
                                 Device& device) const
{
    for (auto i = 0; i < slice.layerCount; ++i)
    {
        const auto& layer = model.layers[i];

        hidden = applyLayerSelfAttention(pass,
                                         layer,
                                         {.hidden = hidden,
                                          .validLengths = slice.validLengths,
                                          .segmentRows = slice.segmentRows},
                                         device);
        hidden = applyLayerFeedforward(pass, layer, hidden, device);
    }

    return hidden;
}

EncodedTokenBatch T5GemmaEncoder::encodeTokenBatchThroughLayer(
    ComputePass& pass, const TokenBatch& batch, int layerCount, Device& device) const
{
    if (isEmptyTokenBatch(batch))
    {
        return {};
    }

    auto batchCount = static_cast<int>(batch.validLengths.size());
    auto expectedTokenCount = batchCount * batch.sequenceLength;
    assert(static_cast<int>(batch.flatIds.size()) == expectedTokenCount);
    (void) expectedTokenCount;

    auto hidden = gatherTokenEmbeddings(model.file, batch.flatIds, device);
    auto validLengthsBuffer = buildValidLengthsBuffer(batch.validLengths, device);
    auto encoded = runLayers(pass,
                             std::move(hidden),
                             {.validLengths = BufferRange::of(validLengthsBuffer),
                              .segmentRows = batch.sequenceLength,
                              .layerCount = layerCount},
                             device);

    return EncodedTokenBatch {.hidden = std::move(encoded),
                              .validLengthsBuffer = std::move(validLengthsBuffer)};
}

EncodedTokenBatch T5GemmaEncoder::encodeTokenBatch(ComputePass& pass,
                                                   const TokenBatch& batch,
                                                   Device& device) const
{
    auto encoded = encodeTokenBatchThroughLayer(pass, batch, numLayers, device);

    if (!encoded.validLengthsBuffer.has_value())
    {
        return encoded;
    }

    encoded.hidden =
        rmsNorm(pass, encoded.hidden, model.finalNormGamma, rmsEpsilon, device);
    return encoded;
}

Tensor T5GemmaEncoder::encodeTokensThroughLayer(ComputePass& pass,
                                                const TokenSequence& tokens,
                                                int layerCount,
                                                Device& device) const
{
    constexpr auto singlePromptCount = 1;
    auto sequenceLength = static_cast<int>(tokens.ids.size());
    auto singleValidLength =
        std::span<const int> {&tokens.validLength, singlePromptCount};
    auto encoded = encodeTokenBatchThroughLayer(pass,
                                                {.flatIds = tokens.ids,
                                                 .validLengths = singleValidLength,
                                                 .sequenceLength = sequenceLength},
                                                layerCount,
                                                device);

    return std::move(encoded.hidden);
}

Tensor T5GemmaEncoder::encodeTokens(ComputePass& pass,
                                    const std::vector<int>& tokenIds,
                                    int validLength,
                                    Device& device) const
{
    auto hidden = encodeTokensThroughLayer(
        pass, {.ids = tokenIds, .validLength = validLength}, numLayers, device);

    if (tokenIds.empty())
    {
        return hidden;
    }

    return rmsNorm(pass, hidden, model.finalNormGamma, rmsEpsilon, device);
}
} // namespace eacp::SA3TextEncoder
