#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Device/Device.h>
#include <sa3_ml/Kernels/BandedAttention.h>
#include <sa3_ml/Tensor/Tensor.h>

namespace eacp::SA3Codec
{
struct DynamicTanhWeights
{
    ML::Tensor gamma;
    ML::Tensor beta;
    float alpha = 4.f;
};

struct CodecBlockWeights
{
    DynamicTanhWeights preNorm;
    ML::Tensor qkvWeight;
    ML::Tensor toOutWeight;
    DynamicTanhWeights qNorm;
    DynamicTanhWeights kNorm;
    ML::Tensor invFreq;
    DynamicTanhWeights ffNorm;
    ML::Tensor ff0Weight;
    ML::Tensor ff0Bias;
    ML::Tensor ff2Weight;
    ML::Tensor ff2Bias;
    int heads = 0;
    int headDim = 0;
    bool useSinusoidalGate = false;
};

struct BandedCodecBlock
{
    const CodecBlockWeights& weights;
    ML::AttentionBand band;
};

ML::Tensor applyCodecTransformerBlock(GPU::ComputePass& pass,
                                      const ML::Tensor& input,
                                      const BandedCodecBlock& block,
                                      GPU::Device& device = GPU::Device::shared());

// Every kernel this file builds, handed over for the shader golden corpus.
void forEachTransformerBlockShaderGraph(const GPU::ShaderGraphVisitor& visit);
} // namespace eacp::SA3Codec
