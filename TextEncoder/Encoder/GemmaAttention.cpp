#include "GemmaAttention.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <ML/Kernels/Attention.h>
#include <ML/Kernels/KernelCache.h>

namespace eacp::SA3TextEncoder
{
using namespace eacp::GPU;
using namespace eacp::ML;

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
    pass.dispatch(*this, rows * heads * cols);
}

void GemmaAttentionScoresKernel::define()
{
    auto i = threadId();
    auto col = i % columnCount;
    auto rowHead = i / columnCount;
    auto row = rowHead / headCount;

    auto queryBase = rowHead * headDimension;
    auto head = rowHead % headCount;
    auto keyBase = (col * headCount + head) * headDimension;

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
    auto score = capped + additiveMask[row * columnCount + col];
    write(scores, i, score);
}

ML::Tensor gemmaSelfAttention(ComputePass& pass,
                              const GemmaAttentionInputs& inputs,
                              const GemmaAttentionSettings& settings,
                              Device& device)
{
    auto rows = inputs.query.rows();
    auto cols = inputs.key.rows();

    auto scores = Tensor::uninitializedF32({rows, settings.heads, cols}, device);

    auto headDimension = static_cast<std::uint32_t>(settings.headDim);
    auto& scoresKernel = ML::sharedKernel<GemmaAttentionScoresKernel>(device);
    scoresKernel.query = inputs.query;
    scoresKernel.key = inputs.key;
    scoresKernel.additiveMask = inputs.additiveMask;
    scoresKernel.scores = scores;
    scoresKernel.headDimension = headDimension;
    scoresKernel.scale = settings.scale;
    scoresKernel.softcap = settings.softcap;
    scoresKernel.dispatch(pass, rows, settings.heads, cols);

    return attendWithScores(
        pass, scores, inputs.value, settings.heads, settings.headDim, device);
}
} // namespace eacp::SA3TextEncoder
