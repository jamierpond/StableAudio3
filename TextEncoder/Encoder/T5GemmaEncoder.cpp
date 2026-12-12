#include "T5GemmaEncoder.h"

#include "GemmaAttention.h"

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Codegen/PackedVertex.h>
#include <ML/Kernels/Activation.h>
#include <ML/Kernels/Attention.h>
#include <ML/Kernels/Linear.h>
#include <ML/Kernels/Norm.h>
#include <ML/Kernels/RoPE.h>
#include <ML/Kernels/TensorOps.h>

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
constexpr auto maskedScore = -1.0e9f;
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
        value += gammaIdentityOffset;

    return Tensor::fromHostF32(values.data(), entry->shape, device);
}

Tensor buildInverseFrequencies(const RopeConfig& config, Device& device)
{
    auto half = config.headDimension / ropePairStep;
    auto halfCount = static_cast<std::size_t>(half);
    auto values = std::vector<float>(halfCount);
    auto headDimensionFloat = static_cast<float>(config.headDimension);

    for (auto i = 0; i < half; ++i)
    {
        auto index = static_cast<std::size_t>(i);
        auto exponentNumerator = static_cast<float>(ropePairStep * i);
        auto exponent = exponentNumerator / headDimensionFloat;
        values[index] = 1.f / std::pow(config.theta, exponent);
    }

    return Tensor::fromHostF32(values.data(), {half}, device);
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
            slice.destination[d] = bfloat16ToFloat(bits);
        else
            slice.destination[d] = halfToFloat(bits);
    }
}

Tensor gatherTokenEmbeddings(const SafetensorsFile& file,
                             const TokenSequence& tokens,
                             Device& device)
{
    constexpr auto embedName = "model.encoder.embed_tokens.weight";
    const auto* entry = file.find(embedName);
    const auto* raw = file.rawBytes(embedName);
    auto elementBytes =
        entry->dtype == SafetensorsDType::F32 ? float32ByteSize : float16ByteSize;

    auto hiddenDimension = static_cast<std::size_t>(T5GemmaEncoder::hiddenSize);
    auto rowByteStride = hiddenDimension * elementBytes;
    auto values = std::vector<float>(tokens.ids.size() * hiddenDimension);

    for (auto i = std::size_t {0}; i < tokens.ids.size(); ++i)
    {
        auto tokenIndex = static_cast<std::size_t>(tokens.ids[i]);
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
        value *= normalizer;

    auto tokenCount = static_cast<int>(tokens.ids.size());
    return Tensor::fromHostF32(
        values.data(), {tokenCount, T5GemmaEncoder::hiddenSize}, device);
}

Tensor buildPaddingMask(const TokenSequence& tokens, Device& device)
{
    auto sequenceLength = static_cast<int>(tokens.ids.size());
    auto sideLength = tokens.ids.size();
    auto values = std::vector<float>(sideLength * sideLength, 0.f);

    for (auto row = 0; row < sequenceLength; ++row)
    {
        auto rowIndex = static_cast<std::size_t>(row);

        for (auto col = tokens.validLength; col < sequenceLength; ++col)
        {
            auto colIndex = static_cast<std::size_t>(col);
            values[rowIndex * sideLength + colIndex] = maskedScore;
        }
    }

    return Tensor::fromHostF32(
        values.data(), {sequenceLength, sequenceLength}, device);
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
        return std::nullopt;

    auto layerReserveCount = static_cast<std::size_t>(numLayers);
    auto layers = std::vector<Layer> {};
    layers.reserve(layerReserveCount);

    for (auto i = 0; i < numLayers; ++i)
    {
        auto prefix =
            LayerPrefix {"model.encoder.layers." + std::to_string(i) + "."};
        layers.push_back(loadLayerWeights(*file, prefix, device));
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

    auto qRope = applyRoPE(pass, q, model.invFreq, numHeads, headDim, device);
    auto kRope = applyRoPE(pass, k, model.invFreq, numHeads, headDim, device);

    auto attnOut = gemmaSelfAttention(pass,
                                      {.query = qRope,
                                       .key = kRope,
                                       .value = v,
                                       .additiveMask = input.additiveMask},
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
        auto layerIndex = static_cast<std::size_t>(i);
        const auto& layer = model.layers[layerIndex];

        hidden = applyLayerSelfAttention(
            pass,
            layer,
            {.hidden = hidden, .additiveMask = slice.additiveMask},
            device);
        hidden = applyLayerFeedforward(pass, layer, hidden, device);
    }

    return hidden;
}

Tensor T5GemmaEncoder::encodeTokensThroughLayer(ComputePass& pass,
                                                const TokenSequence& tokens,
                                                int layerCount,
                                                Device& device) const
{
    auto hidden = gatherTokenEmbeddings(model.file, tokens, device);
    auto mask = buildPaddingMask(tokens, device);

    return runLayers(pass,
                     std::move(hidden),
                     {.additiveMask = mask, .layerCount = layerCount},
                     device);
}

Tensor T5GemmaEncoder::encodeTokens(ComputePass& pass,
                                    const std::vector<int>& tokenIds,
                                    int validLength,
                                    Device& device) const
{
    auto hidden = encodeTokensThroughLayer(
        pass, {.ids = tokenIds, .validLength = validLength}, numLayers, device);

    return rmsNorm(pass, hidden, model.finalNormGamma, rmsEpsilon, device);
}
} // namespace eacp::SA3TextEncoder
