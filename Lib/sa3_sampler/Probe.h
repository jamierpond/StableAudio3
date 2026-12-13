#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <sa3_ml/Tensor/Tensor.h>

// Small reductions for watching a forward pass from a StepProbe: a few floats
// out of a tensor, written where the caller says, so the host reads those
// rather than the tensor.
namespace eacp::SA3Sampler
{
struct ProbeOutputSlice
{
    GPU::BufferRange buffer;
    int offset = 0;
};

struct ProbeInputRuns
{
    GPU::BufferRange buffer;
    int runs = 0;
    int length = 0;
};

class MeanSquareColumnsKernel final : public GPU::ComputeProgram
{
public:
    MeanSquareColumnsKernel();

    void reduceColumns(GPU::ComputePass& pass,
                       const ML::Tensor& source,
                       const ProbeOutputSlice& destination);

    GPU::Uniform<GPU::InputBuffer> input;
    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::UInt> rowCount;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> outputOffset;

    EACP_SHADER(input, output, rowCount, columnCount, outputOffset)

private:
    void define() override;
};

class MeanOfRunsKernel final : public GPU::ComputeProgram
{
public:
    MeanOfRunsKernel();

    void reduceRuns(GPU::ComputePass& pass,
                    const ProbeInputRuns& source,
                    const ProbeOutputSlice& destination);

    GPU::Uniform<GPU::InputBuffer> input;
    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::UInt> runLength;
    GPU::Uniform<GPU::UInt> outputOffset;

    EACP_SHADER(input, output, runLength, outputOffset)

private:
    void define() override;
};

// output.buffer[output.offset + c] = mean over rows of input[r][c]^2.
void meanSquareColumns(GPU::ComputePass& pass,
                       const ML::Tensor& input,
                       const ProbeOutputSlice& output,
                       GPU::Device& device = GPU::Device::shared());

// output.buffer[output.offset + r] = mean of input.buffer[r * length .. (r + 1) * length).
void meanOfRuns(GPU::ComputePass& pass,
                const ProbeInputRuns& input,
                const ProbeOutputSlice& output,
                GPU::Device& device = GPU::Device::shared());
} // namespace eacp::SA3Sampler
