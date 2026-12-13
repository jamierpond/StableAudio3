#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Device/Device.h>
#include <sa3_ml/Tensor/Tensor.h>

namespace eacp::SA3Codec
{
struct TokenFold
{
    int inputSegmentSize = 0;
    int outputSegmentSize = 0;
    const ML::Tensor& newTokens;
};

struct TrailingSegmentUnfold
{
    int subChunkSize = 0;
    int outputSegmentSize = 0;
};

struct Conv1dWindow
{
    int inChannels = 0;
    int kernelSize = 0;
};

ML::Tensor foldWithNewTokens(GPU::ComputePass& pass,
                             const ML::Tensor& input,
                             const TokenFold& fold,
                             GPU::Device& device = GPU::Device::shared());

ML::Tensor unfoldLastSegment(GPU::ComputePass& pass,
                             const ML::Tensor& input,
                             const TrailingSegmentUnfold& unfold,
                             GPU::Device& device = GPU::Device::shared());

ML::Tensor conv1dUnfoldGpu(GPU::ComputePass& pass,
                           const ML::Tensor& input,
                           const Conv1dWindow& window,
                           GPU::Device& device = GPU::Device::shared());

// Every kernel this file builds, handed over for the shader golden corpus.
void forEachGpuOpsShaderGraph(const GPU::ShaderGraphVisitor& visit);
} // namespace eacp::SA3Codec
