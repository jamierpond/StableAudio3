#pragma once

#include "CodecConfig.h"
#include "PatchedPretransform.h"
#include "SoftNormBottleneck.h"
#include "TransformerResamplingBlock.h"

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Device/Device.h>
#include <sa3_ml/Loader/SafetensorsFile.h>
#include <sa3_ml/Tensor/Tensor.h>

#include <string>

namespace eacp::SA3Codec
{
struct SameEncoder
{
    ML::Tensor encode(const StereoWaveform& waveform,
                      const SoftNormBottleneckWeights& bottleneck,
                      GPU::Device& device = GPU::Device::shared()) const;

    ResamplingBlockWeights encoderBlock;
    ML::Tensor encoderProjectionWeight;
    ML::Tensor encoderProjectionBias;
};

// SameCodec's decoding half on its own, for generation, which never encodes:
// loading it leaves the encoder's weights on disk.
struct SameDecoder
{
    static SameDecoder
        loadFromSafetensors(const ML::SafetensorsFile& file,
                            const CodecConfig& config = CodecConfig::sameS(),
                            const std::string& prefix = "pretransform.model",
                            GPU::Device& device = GPU::Device::shared());

    StereoWaveform decode(const ML::Tensor& latent,
                          int sampleCount,
                          GPU::Device& device = GPU::Device::shared()) const;

    ResamplingBlockWeights decoderBlock;
    ML::Tensor decoderProjectionWeight;
    ML::Tensor decoderProjectionBias;

    SoftNormBottleneckWeights bottleneck;
};

struct SameCodec
{
    static SameCodec
        loadFromSafetensors(const ML::SafetensorsFile& file,
                            const CodecConfig& config = CodecConfig::sameS(),
                            const std::string& prefix = "pretransform.model",
                            GPU::Device& device = GPU::Device::shared());

    ML::Tensor encode(const StereoWaveform& waveform,
                      GPU::Device& device = GPU::Device::shared()) const;

    StereoWaveform decode(const ML::Tensor& latent,
                          int sampleCount,
                          GPU::Device& device = GPU::Device::shared()) const;

    SameEncoder encoder;
    SameDecoder decoder;
};
} // namespace eacp::SA3Codec
