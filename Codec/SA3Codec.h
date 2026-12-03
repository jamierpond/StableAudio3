#pragma once

#include "CodecConfig.h"
#include "PatchedPretransform.h"
#include "SoftNormBottleneck.h"
#include "TransformerResamplingBlock.h"

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Codegen/KernelCache.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/ML/Loader/SafetensorsFile.h>
#include <eacp/ML/Tensor/Tensor.h>

#include <string>

namespace eacp::SA3Codec
{
// Every kernel the codec dispatches, encoding and decoding, for a caller to
// build ahead of its first use.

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

class SameCodec
{
public:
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

    ResamplingBlockWeights encoderBlock;
    ML::Tensor encoderProjectionWeight;
    ML::Tensor encoderProjectionBias;

    SameDecoder decoder;

private:
    SameCodec(ResamplingBlockWeights encoderBlockToUse,
              ML::Tensor encoderProjectionWeightToUse,
              ML::Tensor encoderProjectionBiasToUse,
              SameDecoder decoderToUse);
};
} // namespace eacp::SA3Codec
