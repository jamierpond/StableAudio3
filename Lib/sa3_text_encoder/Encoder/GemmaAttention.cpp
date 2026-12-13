#include "GemmaAttention.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/Attention.h>
#include <sa3_ml/Kernels/KernelCache.h>

namespace eacp::SA3TextEncoder
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto unmaskedScoreOffset = 0.f;
constexpr auto maskedScoreOffset = -1.0e9f;

int resolveSegmentRowCount(const GemmaAttentionInputs& inputs)
{
    if (inputs.segmentRows > 0)
    {
        return inputs.segmentRows;
    }

    return inputs.key.rows();
}

int resolveQuerySegmentRows(int totalRows, int segmentRowCount)
{
    if (totalRows > segmentRowCount)
    {
        return segmentRowCount;
    }

    return 0;
}
} // namespace

GemmaAttentionScoresKernel::GemmaAttentionScoresKernel()
{
    compile();
}

void GemmaAttentionScoresKernel::dispatch(ComputePass& pass,
                                          int rows,
                                          int heads,
                                          int cols)
{
    auto headCountValue = static_cast<std::uint32_t>(heads);
    auto columnCountValue = static_cast<std::uint32_t>(cols);
    headCount = headCountValue;
    columnCount = columnCountValue;
    segmentRows = columnCountValue;
    pass.dispatch(*this, cols, rows, heads);
}

void GemmaAttentionScoresKernel::define()
{
    auto position = threadPosition3();
    auto col = position.x;
    auto row = position.y;
    auto head = position.z;

    auto rowHead = row * headCount + head;
    auto segment = row / segmentRows;
    auto keyRow = segment * segmentRows + col;

    auto queryBase = rowHead * headDimension;
    auto keyBase = (keyRow * headCount + head) * headDimension;

    auto dot = var(0.f);
    auto d = var(0u);

    loop(d.get() < headDimension,
         [&]
         {
             dot = dot.get() + query[queryBase + d.get()] * key[keyBase + d.get()];
             d = d.get() + 1u;
         });

    auto scaled = dot.get() * scale;
    auto capped = softcap * tanh(scaled / softcap);
    auto maskOffset =
        select(col < validLengths[segment], unmaskedScoreOffset, maskedScoreOffset);
    auto score = capped + maskOffset;
    auto scoreIndex = rowHead * columnCount + col;
    write(scores, scoreIndex, score);
}

ML::Tensor gemmaSelfAttention(ComputePass& pass,
                              const GemmaAttentionInputs& inputs,
                              const GemmaAttentionSettings& settings,
                              Device& device)
{
    auto rows = inputs.query.rows();
    auto cols = resolveSegmentRowCount(inputs);

    auto scores = Tensor::uninitializedF32({rows, settings.heads, cols}, device);

    auto headDimensionValue = static_cast<std::uint32_t>(settings.headDim);
    auto& scoresKernel = ML::sharedKernel<GemmaAttentionScoresKernel>(device);
    scoresKernel.query = inputs.query;
    scoresKernel.key = inputs.key;
    scoresKernel.validLengths = inputs.validLengths;
    scoresKernel.scores = scores;
    scoresKernel.headDimension = headDimensionValue;
    scoresKernel.scale = settings.scale;
    scoresKernel.softcap = settings.softcap;
    scoresKernel.dispatch(pass, rows, settings.heads, cols);

    auto querySegmentRows = resolveQuerySegmentRows(rows, cols);
    return attendWithScores(pass,
                            ScoredAttention {.scores = scores,
                                             .value = inputs.value,
                                             .heads = settings.heads,
                                             .headDim = settings.headDim,
                                             .querySegmentRows = querySegmentRows},
                            device);
}
} // namespace eacp::SA3TextEncoder
