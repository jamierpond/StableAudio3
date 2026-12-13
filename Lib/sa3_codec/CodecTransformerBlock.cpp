#include "CodecTransformerBlock.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/BandedAttention.h>
#include <sa3_ml/Kernels/KernelCache.h>
#include <sa3_ml/Kernels/Linear.h>
#include <sa3_ml/Kernels/Norm.h>
#include <sa3_ml/Kernels/RoPE.h>
#include <sa3_ml/Kernels/SwiGLU.h>
#include <sa3_ml/Kernels/TensorOps.h>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
class SinGateKernel final : public ComputeProgram
{
public:
    SinGateKernel() { compile(); }

    void dispatch(ComputePass& pass, const Tensor& destination)
    {
        auto inner = (std::uint32_t) destination.cols();
        innerDimension = inner;
        pass.dispatch(*this, destination.rows() * destination.cols());
    }

    Uniform<InputBuffer> hidden;
    Uniform<OutputBuffer> output;
    Uniform<UInt> innerDimension;

    EACP_SHADER(hidden, output, innerDimension)

private:
    void define() override
    {
        auto i = threadId();
        auto col = i % innerDimension;
        auto row = i / innerDimension;

        auto base = row * innerDimension * 2u;
        auto a = hidden[base + col];
        auto b = hidden[base + innerDimension + col];

        write(output, i, a * sin(b * 3.14159265359f));
    }
};

struct QueryKeyViewPair
{
    TensorView query;
    TensorView key;
};

struct QueryKeyPair
{
    Tensor query;
    Tensor key;
};

Tensor applyDynamicTanh(ComputePass& pass,
                        const Tensor& input,
                        const DynamicTanhWeights& norm,
                        Device& device)
{
    return dynamicTanh(pass, input, norm.gamma, norm.beta, norm.alpha, device);
}

Tensor applySinGatedFeedForward(ComputePass& pass,
                                const Tensor& input,
                                const CodecBlockWeights& weights,
                                Device& device)
{
    constexpr auto gatePairDivisor = 2;
    auto rows = input.rows();
    auto inner = weights.ff0Weight.dim(0) / gatePairDivisor;

    auto hidden = linear(pass, input, weights.ff0Weight, &weights.ff0Bias, device);
    auto gated = Tensor::uninitializedF32({rows, inner}, device);

    auto& gateKernel = ML::sharedKernel<SinGateKernel>(device);
    gateKernel.hidden = hidden;
    gateKernel.output = gated;
    gateKernel.dispatch(pass, gated);

    return linear(pass, gated, weights.ff2Weight, &weights.ff2Bias, device);
}

QueryKeyPair normalizeQueryAndKey(ComputePass& pass,
                                  const QueryKeyViewPair& pair,
                                  const CodecBlockWeights& weights,
                                  Device& device)
{
    return QueryKeyPair {
        .query = dynamicTanhPerHead(pass,
                                    pair.query,
                                    weights.qNorm.gamma,
                                    weights.qNorm.beta,
                                    weights.qNorm.alpha,
                                    weights.headDim,
                                    device),
        .key = dynamicTanhPerHead(pass,
                                  pair.key,
                                  weights.kNorm.gamma,
                                  weights.kNorm.beta,
                                  weights.kNorm.alpha,
                                  weights.headDim,
                                  device),
    };
}

QueryKeyPair rotateQueryAndKey(ComputePass& pass,
                               const QueryKeyPair& pair,
                               const BandedCodecBlock& block,
                               Device& device)
{
    const auto& weights = block.weights;
    return QueryKeyPair {
        .query = applyRoPE(pass,
                           pair.query,
                           weights.invFreq,
                           weights.heads,
                           weights.headDim,
                           block.band.segmentRows,
                           device),
        .key = applyRoPE(pass,
                         pair.key,
                         weights.invFreq,
                         weights.heads,
                         weights.headDim,
                         block.band.segmentRows,
                         device),
    };
}

Tensor applyAttentionWithResidual(ComputePass& pass,
                                  const Tensor& input,
                                  const BandedCodecBlock& block,
                                  Device& device)
{
    constexpr auto querySliceIndex = 0;
    constexpr auto keySliceIndex = 1;
    constexpr auto valueSliceIndex = 2;
    constexpr auto differentialQuerySliceIndex = 3;
    constexpr auto differentialKeySliceIndex = 4;

    const auto& weights = block.weights;
    auto dim = weights.heads * weights.headDim;
    auto rows = input.rows();

    auto normed = applyDynamicTanh(pass, input, weights.preNorm, device);
    auto qkv = linear(pass, normed, weights.qkvWeight, nullptr, device);

    auto primarySlice = QueryKeyViewPair {
        .query = qkv.columns(querySliceIndex * dim, dim),
        .key = qkv.columns(keySliceIndex * dim, dim),
    };
    auto valueTensor = qkv.columns(valueSliceIndex * dim, dim);
    auto differentialSlice = QueryKeyViewPair {
        .query = qkv.columns(differentialQuerySliceIndex * dim, dim),
        .key = qkv.columns(differentialKeySliceIndex * dim, dim),
    };

    auto primaryNormed = normalizeQueryAndKey(pass, primarySlice, weights, device);
    auto differentialNormed =
        normalizeQueryAndKey(pass, differentialSlice, weights, device);

    auto primaryRotated = rotateQueryAndKey(pass, primaryNormed, block, device);
    auto differentialRotated =
        rotateQueryAndKey(pass, differentialNormed, block, device);

    auto primaryOut = bandedAttention(pass,
                                      primaryRotated.query,
                                      primaryRotated.key,
                                      valueTensor,
                                      weights.heads,
                                      weights.headDim,
                                      block.band,
                                      device);
    auto differentialOut = bandedAttention(pass,
                                           differentialRotated.query,
                                           differentialRotated.key,
                                           valueTensor,
                                           weights.heads,
                                           weights.headDim,
                                           block.band,
                                           device);

    auto differential = subtract(pass, primaryOut, differentialOut, device);
    auto differentialFlat = reshape(std::move(differential), {rows, dim});
    auto projected =
        linear(pass, differentialFlat, weights.toOutWeight, nullptr, device);

    return add(pass, input, projected, device);
}

Tensor applyFeedForwardGate(ComputePass& pass,
                            const Tensor& normed,
                            const CodecBlockWeights& weights,
                            Device& device)
{
    if (weights.useSinusoidalGate)
    {
        return applySinGatedFeedForward(pass, normed, weights, device);
    }

    return swiGLU(pass,
                  normed,
                  weights.ff0Weight,
                  weights.ff0Bias,
                  weights.ff2Weight,
                  weights.ff2Bias,
                  device);
}

Tensor applyFeedForwardWithResidual(ComputePass& pass,
                                    const Tensor& afterAttention,
                                    const CodecBlockWeights& weights,
                                    Device& device)
{
    auto normed = applyDynamicTanh(pass, afterAttention, weights.ffNorm, device);
    auto gatedOutput = applyFeedForwardGate(pass, normed, weights, device);

    return add(pass, afterAttention, gatedOutput, device);
}
} // namespace

Tensor applyCodecTransformerBlock(ComputePass& pass,
                                  const Tensor& input,
                                  const BandedCodecBlock& block,
                                  Device& device)
{
    auto afterAttention = applyAttentionWithResidual(pass, input, block, device);

    return applyFeedForwardWithResidual(pass, afterAttention, block.weights, device);
}

void forEachTransformerBlockShaderGraph(const GPU::ShaderGraphVisitor& visit)
{
    visit(SinGateKernel {}.graph());
}
} // namespace eacp::SA3Codec
