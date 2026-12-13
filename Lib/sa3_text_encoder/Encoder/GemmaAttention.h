#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <sa3_ml/Tensor/Tensor.h>

namespace eacp::SA3TextEncoder
{
class GemmaAttentionScoresKernel final : public GPU::ComputeProgram
{
public:
    GemmaAttentionScoresKernel();

    void dispatch(GPU::ComputePass& pass, int rows, int heads, int cols);

    GPU::Uniform<GPU::InputBuffer> query;
    GPU::Uniform<GPU::InputBuffer> key;
    GPU::Uniform<GPU::UIntInputBuffer> validLengths;
    GPU::Uniform<GPU::OutputBuffer> scores;
    GPU::Uniform<GPU::UInt> headCount;
    GPU::Uniform<GPU::UInt> headDimension;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> segmentRows;
    GPU::Uniform<GPU::Float> scale;
    GPU::Uniform<GPU::Float> softcap;

    EACP_SHADER(query,
                key,
                validLengths,
                scores,
                headCount,
                headDimension,
                columnCount,
                segmentRows,
                scale,
                softcap)

private:
    void define() override;
};

struct GemmaAttentionInputs
{
    const ML::Tensor& query;
    const ML::Tensor& key;
    const ML::Tensor& value;
    GPU::BufferRange validLengths = {};
    int segmentRows = 0;
};

struct GemmaAttentionSettings
{
    int heads = 0;
    int headDim = 0;
    float scale = 0.f;
    float softcap = 0.f;
};

ML::Tensor gemmaSelfAttention(GPU::ComputePass& pass,
                              const GemmaAttentionInputs& inputs,
                              const GemmaAttentionSettings& settings,
                              GPU::Device& device = GPU::Device::shared());
} // namespace eacp::SA3TextEncoder
