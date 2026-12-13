#include "Probe.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/KernelCache.h>

namespace eacp::SA3Sampler
{
using namespace eacp::GPU;
using namespace eacp::ML;

MeanSquareColumnsKernel::MeanSquareColumnsKernel()
{
    compile();
}

void MeanSquareColumnsKernel::reduceColumns(ComputePass& pass,
                                            const Tensor& source,
                                            const ProbeOutputSlice& destination)
{
    auto rows = static_cast<std::uint32_t>(source.rows());
    auto columns = static_cast<std::uint32_t>(source.cols());
    auto offset = static_cast<std::uint32_t>(destination.offset);
    input = source;
    output = destination.buffer;
    rowCount = rows;
    columnCount = columns;
    outputOffset = offset;
    pass.dispatch(*this, source.cols());
}

void MeanSquareColumnsKernel::define()
{
    auto column = threadId();
    auto sum = var(0.f);
    auto row = var(0u);

    loop(row.get() < rowCount,
         [&]
         {
             auto value = input[row.get() * columnCount + column];
             sum = sum.get() + value * value;
             row = row.get() + 1u;
         });

    write(output, outputOffset + column, sum.get() / toFloat(rowCount));
}

MeanOfRunsKernel::MeanOfRunsKernel()
{
    compile();
}

void MeanOfRunsKernel::reduceRuns(ComputePass& pass,
                                  const ProbeInputRuns& source,
                                  const ProbeOutputSlice& destination)
{
    auto length = static_cast<std::uint32_t>(source.length);
    auto offset = static_cast<std::uint32_t>(destination.offset);
    input = source.buffer;
    output = destination.buffer;
    runLength = length;
    outputOffset = offset;
    pass.dispatch(*this, source.runs);
}

void MeanOfRunsKernel::define()
{
    auto run = threadId();
    auto start = run * runLength;
    auto sum = var(0.f);
    auto index = var(0u);

    loop(index.get() < runLength,
         [&]
         {
             sum = sum.get() + input[start + index.get()];
             index = index.get() + 1u;
         });

    write(output, outputOffset + run, sum.get() / toFloat(runLength));
}

void meanSquareColumns(ComputePass& pass,
                       const Tensor& input,
                       const ProbeOutputSlice& output,
                       Device& device)
{
    sharedKernel<MeanSquareColumnsKernel>(device).reduceColumns(pass, input, output);
}

void meanOfRuns(ComputePass& pass,
                const ProbeInputRuns& input,
                const ProbeOutputSlice& output,
                Device& device)
{
    sharedKernel<MeanOfRunsKernel>(device).reduceRuns(pass, input, output);
}
} // namespace eacp::SA3Sampler
