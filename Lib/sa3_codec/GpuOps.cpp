#include "GpuOps.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/KernelCache.h>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
class FoldWithNewTokensKernel final : public ComputeProgram
{
public:
    FoldWithNewTokensKernel() { compile(); }

    void dispatch(ComputePass& pass, const Tensor& destination)
    {
        auto columns = (std::uint32_t) destination.cols();
        columnCount = columns;
        pass.dispatch(*this, destination.cols(), destination.rows());
    }

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> newTokens;
    Uniform<OutputBuffer> output;
    Uniform<UInt> columnCount;
    Uniform<UInt> inputSegSize;
    Uniform<UInt> subChunkSize;
    Uniform<UInt> inputRowCount;

    EACP_SHADER(input,
                newTokens,
                output,
                columnCount,
                inputSegSize,
                subChunkSize,
                inputRowCount)

private:
    void define() override
    {
        auto position = threadPosition();
        auto outputRow = position.y;
        auto c = position.x;

        auto group = outputRow / subChunkSize;
        auto local = outputRow % subChunkSize;
        auto isReal = local < inputSegSize;

        auto inputRowRaw = group * inputSegSize + local;
        auto inputRowClamped = min(inputRowRaw, inputRowCount - 1u);

        auto realValue = input[inputRowClamped * columnCount + c];
        auto tokenValue = newTokens[c];

        write(output,
              outputRow * columnCount + c,
              select(isReal, realValue, tokenValue));
    }
};

class UnfoldLastSegmentKernel final : public ComputeProgram
{
public:
    UnfoldLastSegmentKernel() { compile(); }

    void dispatch(ComputePass& pass, const Tensor& destination)
    {
        auto columns = (std::uint32_t) destination.cols();
        columnCount = columns;
        pass.dispatch(*this, destination.cols(), destination.rows());
    }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<UInt> columnCount;
    Uniform<UInt> subChunkSize;
    Uniform<UInt> outputSegSize;
    Uniform<UInt> startLocal;

    EACP_SHADER(input, output, columnCount, subChunkSize, outputSegSize, startLocal)

private:
    void define() override
    {
        auto position = threadPosition();
        auto outputRow = position.y;
        auto c = position.x;

        auto group = outputRow / outputSegSize;
        auto local = outputRow % outputSegSize;
        auto inputRow = group * subChunkSize + startLocal + local;

        write(
            output, outputRow * columnCount + c, input[inputRow * columnCount + c]);
    }
};

class Conv1dUnfoldKernel final : public ComputeProgram
{
public:
    Conv1dUnfoldKernel() { compile(); }

    void
        dispatch(ComputePass& pass, const Tensor& source, const Conv1dWindow& window)
    {
        auto rows = (std::uint32_t) source.rows();
        auto channels = (std::uint32_t) window.inChannels;
        auto kernel = (std::uint32_t) window.kernelSize;
        rowCount = rows;
        channelCount = channels;
        kernelSize = kernel;
        pass.dispatch(*this, window.inChannels * window.kernelSize, source.rows());
    }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<UInt> channelCount;
    Uniform<UInt> kernelSize;
    Uniform<UInt> padding;
    Uniform<UInt> rowCount;

    EACP_SHADER(input, output, channelCount, kernelSize, padding, rowCount)

private:
    void define() override
    {
        auto position = threadPosition();
        auto row = position.y;
        auto col = position.x;

        auto channel = col / kernelSize;
        auto k = col % kernelSize;

        auto biased = row + k;
        auto inside = biased >= padding && biased < (rowCount + padding);
        auto clampedBiased = min(max(biased, padding), rowCount + padding - 1u);
        auto sourceRow = clampedBiased - padding;

        auto value = select(inside, input[sourceRow * channelCount + channel], 0.f);
        write(output, row * (channelCount * kernelSize) + col, value);
    }
};
} // namespace

Tensor foldWithNewTokens(ComputePass& pass,
                         const Tensor& input,
                         const TokenFold& fold,
                         Device& device)
{
    auto subChunkRows = fold.inputSegmentSize + fold.outputSegmentSize;
    auto groupCount = input.rows() / fold.inputSegmentSize;
    auto columns = input.cols();

    auto result =
        Tensor::uninitializedF32({groupCount * subChunkRows, columns}, device);

    auto inputSegmentRows = (std::uint32_t) fold.inputSegmentSize;
    auto subChunkRowCount = (std::uint32_t) subChunkRows;
    auto sourceRowCount = (std::uint32_t) input.rows();

    auto& kernel = ML::sharedKernel<FoldWithNewTokensKernel>(device);
    kernel.input = input;
    kernel.newTokens = fold.newTokens;
    kernel.output = result;
    kernel.inputSegSize = inputSegmentRows;
    kernel.subChunkSize = subChunkRowCount;
    kernel.inputRowCount = sourceRowCount;
    kernel.dispatch(pass, result);

    return result;
}

Tensor unfoldLastSegment(ComputePass& pass,
                         const Tensor& input,
                         const TrailingSegmentUnfold& unfold,
                         Device& device)
{
    auto groupCount = input.rows() / unfold.subChunkSize;
    auto columns = input.cols();

    auto result = Tensor::uninitializedF32(
        {groupCount * unfold.outputSegmentSize, columns}, device);

    auto subChunkRows = (std::uint32_t) unfold.subChunkSize;
    auto outputSegmentRows = (std::uint32_t) unfold.outputSegmentSize;
    auto trailingOffset =
        (std::uint32_t) (unfold.subChunkSize - unfold.outputSegmentSize);

    auto& kernel = ML::sharedKernel<UnfoldLastSegmentKernel>(device);
    kernel.input = input;
    kernel.output = result;
    kernel.subChunkSize = subChunkRows;
    kernel.outputSegSize = outputSegmentRows;
    kernel.startLocal = trailingOffset;
    kernel.dispatch(pass, result);

    return result;
}

Tensor conv1dUnfoldGpu(ComputePass& pass,
                       const Tensor& input,
                       const Conv1dWindow& window,
                       Device& device)
{
    constexpr auto symmetricPaddingDivisor = 2;
    auto rows = input.rows();
    auto unfoldedColumns = window.inChannels * window.kernelSize;
    auto result = Tensor::uninitializedF32({rows, unfoldedColumns}, device);
    auto paddingRows =
        (std::uint32_t) ((window.kernelSize - 1) / symmetricPaddingDivisor);

    auto& kernel = ML::sharedKernel<Conv1dUnfoldKernel>(device);
    kernel.input = input;
    kernel.output = result;
    kernel.padding = paddingRows;
    kernel.dispatch(pass, input, window);

    return result;
}

void forEachGpuOpsShaderGraph(const GPU::ShaderGraphVisitor& visit)
{
    visit(FoldWithNewTokensKernel {}.graph());
    visit(UnfoldLastSegmentKernel {}.graph());
    visit(Conv1dUnfoldKernel {}.graph());
}
} // namespace eacp::SA3Codec
