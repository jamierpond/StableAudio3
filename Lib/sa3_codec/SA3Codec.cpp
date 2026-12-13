#include "SA3Codec.h"

#include "GpuOps.h"
#include "HostMatrix.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/Linear.h>
#include <sa3_ml/Kernels/TensorOps.h>

#include <optional>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
struct WeightKeyPrefix
{
    std::string name;
};

DynamicTanhWeights loadDynamicTanh(const SafetensorsFile& file,
                                   const WeightKeyPrefix& prefix,
                                   Device& device)
{
    return DynamicTanhWeights {.gamma = file.loadF32(prefix.name + ".gamma", device),
                               .beta = file.loadF32(prefix.name + ".beta", device),
                               .alpha = file.loadScalar(prefix.name + ".alpha")};
}

struct CodecBlockShape
{
    int heads = 0;
    int headDim = 0;
    bool useSinusoidalGate = false;
};

CodecBlockWeights loadCodecBlockWeights(const SafetensorsFile& file,
                                        const WeightKeyPrefix& prefix,
                                        const CodecBlockShape& shape,
                                        Device& device)
{
    return CodecBlockWeights {
        .preNorm = loadDynamicTanh(file, {prefix.name + ".pre_norm"}, device),
        .qkvWeight = file.loadF32(prefix.name + ".self_attn.to_qkv.weight", device),
        .toOutWeight =
            file.loadF32(prefix.name + ".self_attn.to_out.weight", device),
        .qNorm = loadDynamicTanh(file, {prefix.name + ".self_attn.q_norm"}, device),
        .kNorm = loadDynamicTanh(file, {prefix.name + ".self_attn.k_norm"}, device),
        .invFreq = file.loadF32(prefix.name + ".rope.inv_freq", device),
        .ffNorm = loadDynamicTanh(file, {prefix.name + ".ff_norm"}, device),
        .ff0Weight = file.loadF32(prefix.name + ".ff.ff.0.proj.weight", device),
        .ff0Bias = file.loadF32(prefix.name + ".ff.ff.0.proj.bias", device),
        .ff2Weight = file.loadF32(prefix.name + ".ff.ff.2.weight", device),
        .ff2Bias = file.loadF32(prefix.name + ".ff.ff.2.bias", device),
        .heads = shape.heads,
        .headDim = shape.headDim,
        .useSinusoidalGate = shape.useSinusoidalGate,
    };
}

struct ResamplingBlockSpec
{
    CodecConfig config;
    bool isEncoder = true;
    int inChannels = 0;
    int outChannels = 0;
    int mappingKernelSize = 1;
};

ResamplingBlockSpec makeEncoderBlockSpec(const CodecConfig& config)
{
    constexpr auto encoderMappingKernelSize = 1;
    return ResamplingBlockSpec {
        .config = config,
        .isEncoder = true,
        .inChannels = config.patchChannels,
        .outChannels = config.transformerDim,
        .mappingKernelSize = encoderMappingKernelSize,
    };
}

ResamplingBlockSpec makeDecoderBlockSpec(const CodecConfig& config)
{
    return ResamplingBlockSpec {
        .config = config,
        .isEncoder = false,
        .inChannels = config.transformerDim,
        .outChannels = config.patchChannels,
        .mappingKernelSize = config.decoderMappingKernelSize,
    };
}

std::vector<CodecBlockWeights> loadCodecBlockLayers(const SafetensorsFile& file,
                                                    const WeightKeyPrefix& prefix,
                                                    const ResamplingBlockSpec& spec,
                                                    Device& device)
{
    const auto& config = spec.config;
    auto layerTotal = (std::size_t) config.transformerDepth;
    auto layers = std::vector<CodecBlockWeights> {};
    layers.reserve(layerTotal);

    for (auto i = 0; i < config.transformerDepth; ++i)
    {
        auto useSinusoidalGate =
            !spec.isEncoder
            && (config.transformerDepth - i) < config.decoderSinusoidalBlockCount;

        layers.push_back(loadCodecBlockWeights(
            file,
            {prefix.name + ".transformers." + std::to_string(i)},
            {.heads = config.heads(),
             .headDim = config.dimHeads,
             .useSinusoidalGate = useSinusoidalGate},
            device));
    }

    return layers;
}

ResamplingBlockWeights loadResamplingBlock(const SafetensorsFile& file,
                                           const WeightKeyPrefix& prefix,
                                           const ResamplingBlockSpec& spec,
                                           Device& device)
{
    const auto& config = spec.config;
    return ResamplingBlockWeights {
        .isEncoder = spec.isEncoder,
        .inChannels = spec.inChannels,
        .outChannels = spec.outChannels,
        .stride = config.stride,
        .chunkSize = config.chunkSize,
        .transformerDepth = config.transformerDepth,
        .attentionMode = config.attentionMode,
        .slidingWindowRadiusChunks = config.slidingWindowRadiusChunks,
        .mapping = loadWNConv1d(file,
                                prefix.name + ".mapping",
                                {.inChannels = spec.inChannels,
                                 .outChannels = spec.outChannels,
                                 .kernelSize = spec.mappingKernelSize,
                                 .hasBias = true},
                                device),
        .newTokens = reshape(file.loadF32(prefix.name + ".new_tokens", device),
                             {config.transformerDim}),
        .layers = loadCodecBlockLayers(file, prefix, spec, device),
    };
}

SameEncoder loadSameEncoder(const SafetensorsFile& file,
                            const CodecConfig& config,
                            const WeightKeyPrefix& rootPrefix,
                            Device& device)
{
    return SameEncoder {
        .encoderBlock = loadResamplingBlock(file,
                                            {rootPrefix.name + "encoder.layers.0"},
                                            makeEncoderBlockSpec(config),
                                            device),
        .encoderProjectionWeight =
            file.loadF32(rootPrefix.name + "encoder.layers.2.weight", device),
        .encoderProjectionBias =
            file.loadF32(rootPrefix.name + "encoder.layers.2.bias", device),
    };
}

SoftNormBottleneckWeights loadBottleneck(const SafetensorsFile& file,
                                         const WeightKeyPrefix& rootPrefix,
                                         Device& device)
{
    return SoftNormBottleneckWeights {
        .scalingFactor =
            file.loadF32(rootPrefix.name + "bottleneck.scaling_factor", device),
        .bias = file.loadF32(rootPrefix.name + "bottleneck.bias", device),
        .runningStd = file.loadScalar(rootPrefix.name + "bottleneck.running_std"),
    };
}
} // namespace

Tensor SameEncoder::encode(const StereoWaveform& waveform,
                           const SoftNormBottleneckWeights& bottleneck,
                           Device& device) const
{
    auto patched = patchedPretransformEncode(waveform);
    auto patchedTensor = Tensor::fromHostF32(
        patched.data.data(), {patched.rows, patched.cols}, device);

    auto folded =
        applyTransformerResamplingBlock(patchedTensor, encoderBlock, device);

    auto result = std::optional<Tensor> {};

    auto commands = device.makeCommandBuffer();
    {
        auto pass = commands.beginCompute();

        auto projected = linear(
            pass, folded, encoderProjectionWeight, &encoderProjectionBias, device);

        result = softNormBottleneckEncode(pass, projected, bottleneck, device);
    }
    commands.commit();

    return std::move(*result);
}

SameCodec SameCodec::loadFromSafetensors(const SafetensorsFile& file,
                                         const CodecConfig& config,
                                         const std::string& prefix,
                                         Device& device)
{
    auto rootPrefix =
        WeightKeyPrefix {prefix.empty() ? std::string {} : prefix + "."};

    return SameCodec {
        .encoder = loadSameEncoder(file, config, rootPrefix, device),
        .decoder = SameDecoder::loadFromSafetensors(file, config, prefix, device),
    };
}

Tensor SameCodec::encode(const StereoWaveform& waveform, Device& device) const
{
    return encoder.encode(waveform, decoder.bottleneck, device);
}

StereoWaveform
    SameCodec::decode(const Tensor& latent, int sampleCount, Device& device) const
{
    return decoder.decode(latent, sampleCount, device);
}

SameDecoder SameDecoder::loadFromSafetensors(const SafetensorsFile& file,
                                             const CodecConfig& config,
                                             const std::string& prefix,
                                             Device& device)
{
    auto rootPrefix =
        WeightKeyPrefix {prefix.empty() ? std::string {} : prefix + "."};

    return SameDecoder {
        .decoderBlock = loadResamplingBlock(file,
                                            {rootPrefix.name + "decoder.layers.3"},
                                            makeDecoderBlockSpec(config),
                                            device),
        .decoderProjectionWeight =
            file.loadF32(rootPrefix.name + "decoder.layers.1.weight", device),
        .decoderProjectionBias =
            file.loadF32(rootPrefix.name + "decoder.layers.1.bias", device),
        .bottleneck = loadBottleneck(file, rootPrefix, device),
    };
}

StereoWaveform
    SameDecoder::decode(const Tensor& latent, int sampleCount, Device& device) const
{
    auto projected = std::optional<Tensor> {};

    auto commands = device.makeCommandBuffer();
    {
        auto pass = commands.beginCompute();

        auto denormalized =
            softNormBottleneckDecode(pass, latent, bottleneck, device);
        projected = linear(pass,
                           denormalized,
                           decoderProjectionWeight,
                           &decoderProjectionBias,
                           device);
    }
    commands.commit();

    auto waveformTensor =
        applyTransformerResamplingBlock(*projected, decoderBlock, device);

    auto waveformHost = HostMatrix {
        waveformTensor.toHostF32(), waveformTensor.rows(), waveformTensor.cols()};

    return patchedPretransformDecode(waveformHost, sampleCount);
}
} // namespace eacp::SA3Codec
