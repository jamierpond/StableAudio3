#include "SA3Codec.h"

#include "GpuOps.h"
#include "HostMatrix.h"

#include <eacp/GPU/Codegen/KernelCache.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <eacp/ML/Kernels/Linear.h>
#include <eacp/ML/Kernels/TensorOps.h>

#include <optional>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
DynamicTanhWeights loadDynamicTanh(const SafetensorsFile& file,
                                   const std::string& prefix,
                                   Device& device)
{
    return DynamicTanhWeights {.gamma = file.loadF32(prefix + ".gamma", device),
                               .beta = file.loadF32(prefix + ".beta", device),
                               .alpha = file.loadScalar(prefix + ".alpha")};
}

struct CodecBlockShape
{
    int heads = 0;
    int headDim = 0;
    bool useSinusoidalGate = false;
};

CodecBlockWeights loadCodecBlockWeights(const SafetensorsFile& file,
                                        const std::string& prefix,
                                        const CodecBlockShape& shape,
                                        Device& device)
{
    return CodecBlockWeights {
        .preNorm = loadDynamicTanh(file, prefix + ".pre_norm", device),
        .qkvWeight = file.loadF32(prefix + ".self_attn.to_qkv.weight", device),
        .toOutWeight = file.loadF32(prefix + ".self_attn.to_out.weight", device),
        .qNorm = loadDynamicTanh(file, prefix + ".self_attn.q_norm", device),
        .kNorm = loadDynamicTanh(file, prefix + ".self_attn.k_norm", device),
        .invFreq = file.loadF32(prefix + ".rope.inv_freq", device),
        .ffNorm = loadDynamicTanh(file, prefix + ".ff_norm", device),
        .ff0Weight = file.loadF32(prefix + ".ff.ff.0.proj.weight", device),
        .ff0Bias = file.loadF32(prefix + ".ff.ff.0.proj.bias", device),
        .ff2Weight = file.loadF32(prefix + ".ff.ff.2.weight", device),
        .ff2Bias = file.loadF32(prefix + ".ff.ff.2.bias", device),
        .heads = shape.heads,
        .headDim = shape.headDim,
        .useSinusoidalGate = shape.useSinusoidalGate,
    };
}

struct ResamplingBlockShape
{
    bool isEncoder = true;
    int inChannels = 0;
    int outChannels = 0;
    bool mappingConvKernelThree = false;
};

ResamplingBlockWeights loadResamplingBlock(const SafetensorsFile& file,
                                           const std::string& prefix,
                                           const ResamplingBlockShape& shape,
                                           const CodecConfig& config,
                                           Device& device)
{
    auto layers = std::vector<CodecBlockWeights> {};
    layers.reserve((std::size_t) config.transformerDepth);

    for (auto i = 0; i < config.transformerDepth; ++i)
    {
        auto useSinusoidalGate =
            !shape.isEncoder
            && (config.transformerDepth - i) < config.decoderSinusoidalBlockCount;

        layers.push_back(
            loadCodecBlockWeights(file,
                                  prefix + ".transformers." + std::to_string(i),
                                  {.heads = config.heads(),
                                   .headDim = config.dimHeads,
                                   .useSinusoidalGate = useSinusoidalGate},
                                  device));
    }

    return ResamplingBlockWeights {
        .isEncoder = shape.isEncoder,
        .inChannels = shape.inChannels,
        .outChannels = shape.outChannels,
        .stride = config.stride,
        .chunkSize = config.chunkSize,
        .transformerDepth = config.transformerDepth,
        .attentionMode = config.attentionMode,
        .slidingWindowRadiusChunks = config.slidingWindowRadiusChunks,
        .mapping = loadWNConv1d(file,
                                prefix + ".mapping",
                                {.inChannels = shape.inChannels,
                                 .outChannels = shape.outChannels,
                                 .kernelSize = shape.mappingConvKernelThree ? 3 : 1,
                                 .hasBias = true},
                                device),
        .newTokens = reshape(file.loadF32(prefix + ".new_tokens", device),
                             {config.transformerDim}),
        .layers = std::move(layers),
    };
}
} // namespace

SameCodec::SameCodec(ResamplingBlockWeights encoderBlockToUse,
                     Tensor encoderProjectionWeightToUse,
                     Tensor encoderProjectionBiasToUse,
                     SameDecoder decoderToUse)
    : encoderBlock(std::move(encoderBlockToUse))
    , encoderProjectionWeight(std::move(encoderProjectionWeightToUse))
    , encoderProjectionBias(std::move(encoderProjectionBiasToUse))
    , decoder(std::move(decoderToUse))
{
}

namespace
{
std::string joinedName(const std::string& prefix, const std::string& suffix)
{
    return prefix.empty() ? suffix : prefix + "." + suffix;
}

ResamplingBlockWeights loadDecoderBlock(const SafetensorsFile& file,
                                        const CodecConfig& config,
                                        const std::string& prefix,
                                        Device& device)
{
    return loadResamplingBlock(
        file,
        joinedName(prefix, "decoder.layers.3"),
        {.isEncoder = false,
         .inChannels = config.transformerDim,
         .outChannels = config.patchChannels,
         .mappingConvKernelThree = config.decoderMappingKernelSize == 3},
        config,
        device);
}

SoftNormBottleneckWeights loadBottleneck(const SafetensorsFile& file,
                                         const std::string& prefix,
                                         Device& device)
{
    return SoftNormBottleneckWeights {
        .scalingFactor =
            file.loadF32(joinedName(prefix, "bottleneck.scaling_factor"), device),
        .bias = file.loadF32(joinedName(prefix, "bottleneck.bias"), device),
        .runningStd = file.loadScalar(joinedName(prefix, "bottleneck.running_std")),
    };
}
} // namespace

SameCodec SameCodec::loadFromSafetensors(const SafetensorsFile& file,
                                         const CodecConfig& config,
                                         const std::string& prefix,
                                         Device& device)
{
    auto join = [&prefix](const std::string& suffix)
    { return joinedName(prefix, suffix); };

    auto encoderBlock = loadResamplingBlock(file,
                                            join("encoder.layers.0"),
                                            {.isEncoder = true,
                                             .inChannels = config.patchChannels,
                                             .outChannels = config.transformerDim,
                                             .mappingConvKernelThree = false},
                                            config,
                                            device);

    auto decoder = SameDecoder::loadFromSafetensors(file, config, prefix, device);

    return SameCodec {std::move(encoderBlock),
                      file.loadF32(join("encoder.layers.2.weight"), device),
                      file.loadF32(join("encoder.layers.2.bias"), device),
                      std::move(decoder)};
}

Tensor SameCodec::encode(const StereoWaveform& waveform, Device& device) const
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

        result =
            softNormBottleneckEncode(pass, projected, decoder.bottleneck, device);
    }
    commands.commit();

    return std::move(*result);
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
    auto join = [&prefix](const std::string& suffix)
    { return joinedName(prefix, suffix); };

    return SameDecoder {
        .decoderBlock = loadDecoderBlock(file, config, prefix, device),
        .decoderProjectionWeight =
            file.loadF32(join("decoder.layers.1.weight"), device),
        .decoderProjectionBias = file.loadF32(join("decoder.layers.1.bias"), device),
        .bottleneck = loadBottleneck(file, prefix, device),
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
