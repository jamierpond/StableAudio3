#include "SoftNormBottleneck.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/KernelCache.h>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
class SoftNormEncodeKernel final : public ComputeProgram
{
public:
    SoftNormEncodeKernel() { compile(); }

    Tensor encode(ComputePass& pass,
                  const Tensor& source,
                  const SoftNormBottleneckWeights& weights,
                  Device& device)
    {
        auto result = Tensor::uninitializedF32(source.shape(), device);
        auto columns = (std::uint32_t) source.cols();
        input = source;
        scalingFactor = weights.scalingFactor;
        bias = weights.bias;
        output = result;
        columnCount = columns;
        runningStd = weights.runningStd;
        pass.dispatch(*this, source.cols(), source.rows());
        return result;
    }

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> scalingFactor;
    Uniform<InputBuffer> bias;
    Uniform<OutputBuffer> output;
    Uniform<UInt> columnCount;
    Uniform<Float> runningStd;

    EACP_SHADER(input, scalingFactor, bias, output, columnCount, runningStd)

private:
    void define() override
    {
        auto position = threadPosition();
        auto index = position.y * columnCount + position.x;

        auto value = (input[index] * scalingFactor[position.x] + bias[position.x])
                     / runningStd;

        write(output, index, value);
    }
};

class SoftNormDecodeKernel final : public ComputeProgram
{
public:
    SoftNormDecodeKernel() { compile(); }

    Tensor decode(ComputePass& pass,
                  const Tensor& source,
                  const SoftNormBottleneckWeights& weights,
                  Device& device)
    {
        auto result = Tensor::uninitializedF32(source.shape(), device);
        input = source;
        output = result;
        runningStd = weights.runningStd;
        pass.dispatch(*this, source.count());
        return result;
    }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<Float> runningStd;

    EACP_SHADER(input, output, runningStd)

private:
    void define() override
    {
        auto i = threadId();
        write(output, i, input[i] * runningStd);
    }
};
} // namespace

Tensor softNormBottleneckEncode(ComputePass& pass,
                                const Tensor& input,
                                const SoftNormBottleneckWeights& weights,
                                Device& device)
{
    return ML::sharedKernel<SoftNormEncodeKernel>(device).encode(
        pass, input, weights, device);
}

Tensor softNormBottleneckDecode(ComputePass& pass,
                                const Tensor& input,
                                const SoftNormBottleneckWeights& weights,
                                Device& device)
{
    return ML::sharedKernel<SoftNormDecodeKernel>(device).decode(
        pass, input, weights, device);
}

void forEachBottleneckShaderGraph(const GPU::ShaderGraphVisitor& visit)
{
    visit(SoftNormEncodeKernel {}.graph());
    visit(SoftNormDecodeKernel {}.graph());
}
} // namespace eacp::SA3Codec
