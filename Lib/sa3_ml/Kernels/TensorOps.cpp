#include "TensorOps.h"

#include "KernelCache.h"
#include <eacp/GPU/Frame/ComputePass.h>

#include <cassert>

namespace eacp::ML
{
using namespace eacp::GPU;

ElementwiseKernel::ElementwiseKernel(ElementwiseOp opToUse)
    : op(opToUse)
{
    compile();
}

void ElementwiseKernel::dispatch(ComputePass& pass, int count)
{
    pass.dispatch(*this, count);
}

void ElementwiseKernel::define()
{
    auto i = threadId();

    switch (op)
    {
        case ElementwiseOp::Add:
            write(output, i, a[i] + b[i]);
            break;

        case ElementwiseOp::Subtract:
            write(output, i, a[i] - b[i]);
            break;

        case ElementwiseOp::Multiply:
            write(output, i, a[i] * b[i]);
            break;
    }
}

ScaleAndAddKernel::ScaleAndAddKernel()
{
    compile();
}

void ScaleAndAddKernel::dispatch(ComputePass& pass, int count)
{
    pass.dispatch(*this, count);
}

void ScaleAndAddKernel::define()
{
    auto i = threadId();
    write(output, i, a[i] * scaleA + b[i] * scaleB);
}

FillKernel::FillKernel()
{
    compile();
}

void FillKernel::dispatch(ComputePass& pass, int count)
{
    pass.dispatch(*this, count);
}

void FillKernel::define()
{
    write(output, threadId(), value);
}

CopyRowsKernel::CopyRowsKernel()
{
    compile();
}

void CopyRowsKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    columnCount = (std::uint32_t) columns;
    pass.dispatch(*this, columns, rows);
}

void CopyRowsKernel::define()
{
    auto position = threadPosition();
    auto sourceIndex = (sourceRowStart + position.y) * columnCount + position.x;
    auto destinationIndex =
        (destinationRowStart + position.y) * columnCount + position.x;

    write(destination, destinationIndex, source[sourceIndex]);
}

SliceColumnsKernel::SliceColumnsKernel()
{
    compile();
}

void SliceColumnsKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    destinationColumnCount = (std::uint32_t) columns;
    pass.dispatch(*this, columns, rows);
}

void SliceColumnsKernel::define()
{
    auto position = threadPosition();
    auto sourceIndex = position.y * sourceColumnCount + columnStart + position.x;
    auto destinationIndex = position.y * destinationColumnCount + position.x;

    write(destination, destinationIndex, source[sourceIndex]);
}

PrependRowsPerSegmentKernel::PrependRowsPerSegmentKernel()
{
    compile();
}

void PrependRowsPerSegmentKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, rows);
}

void PrependRowsPerSegmentKernel::define()
{
    auto position = threadPosition();
    auto col = position.x;
    auto outputRow = position.y;
    auto segment = outputRow / outputSegmentRows;
    auto rowInSegment = outputRow % outputSegmentRows;
    auto destinationIndex = outputRow * columnCount + col;

    ifThen(
        rowInSegment < prefixRowCount,
        [&]
        {
            auto prefixIndex = rowInSegment * columnCount + col;
            write(destination, destinationIndex, prefix[prefixIndex]);
        },
        [&]
        {
            auto segmentRow =
                segment * segmentRowCount + (rowInSegment - prefixRowCount);
            auto sourceIndex = segmentRow * columnCount + col;
            write(destination, destinationIndex, segments[sourceIndex]);
        });
}

SliceRowsPerSegmentKernel::SliceRowsPerSegmentKernel()
{
    compile();
}

void SliceRowsPerSegmentKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, rows);
}

void SliceRowsPerSegmentKernel::define()
{
    auto position = threadPosition();
    auto col = position.x;
    auto outputRow = position.y;
    auto segment = outputRow / sliceRowCount;
    auto rowInSlice = outputRow % sliceRowCount;
    auto sourceRow = segment * segmentRowCount + sliceRowStart + rowInSlice;
    auto sourceIndex = sourceRow * columnCount + col;
    auto destinationIndex = outputRow * columnCount + col;

    write(destination, destinationIndex, source[sourceIndex]);
}

AddRowBroadcastKernel::AddRowBroadcastKernel()
{
    compile();
}

void AddRowBroadcastKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, rows);
}

void AddRowBroadcastKernel::define()
{
    auto position = threadPosition();
    auto index = position.y * columnCount + position.x;

    write(output, index, input[index] + rowValues[position.x]);
}

namespace
{
Tensor elementwise(ComputePass& pass,
                   ElementwiseOp op,
                   const Tensor& a,
                   const Tensor& b,
                   Device& device)
{
    auto result = Tensor::uninitializedF32(a.shape(), device);

    auto& kernel = sharedKernel<ElementwiseKernel>(device, op);
    kernel.a = a;
    kernel.b = b;
    kernel.output = result;
    kernel.dispatch(pass, a.count());

    return result;
}

void copyRows(ComputePass& pass,
              const Tensor& source,
              int sourceRow,
              const Tensor& destination,
              int destinationRow,
              int rowCount,
              Device& device)
{
    auto& kernel = sharedKernel<CopyRowsKernel>(device);
    kernel.source = source;
    kernel.destination = destination;
    kernel.sourceRowStart = (std::uint32_t) sourceRow;
    kernel.destinationRowStart = (std::uint32_t) destinationRow;
    kernel.dispatch(pass, rowCount, source.cols());
}
} // namespace

Tensor add(ComputePass& pass, const Tensor& a, const Tensor& b, Device& device)
{
    return elementwise(pass, ElementwiseOp::Add, a, b, device);
}

Tensor subtract(ComputePass& pass, const Tensor& a, const Tensor& b, Device& device)
{
    return elementwise(pass, ElementwiseOp::Subtract, a, b, device);
}

Tensor multiply(ComputePass& pass, const Tensor& a, const Tensor& b, Device& device)
{
    return elementwise(pass, ElementwiseOp::Multiply, a, b, device);
}

Tensor scaleAndAdd(ComputePass& pass,
                   const Tensor& a,
                   float scaleA,
                   const Tensor& b,
                   float scaleB,
                   Device& device)
{
    auto result = Tensor::uninitializedF32(a.shape(), device);

    auto& kernel = sharedKernel<ScaleAndAddKernel>(device);
    kernel.a = a;
    kernel.b = b;
    kernel.output = result;
    kernel.scaleA = scaleA;
    kernel.scaleB = scaleB;
    kernel.dispatch(pass, a.count());

    return result;
}

Tensor fill(ComputePass& pass, std::vector<int> shape, float value, Device& device)
{
    auto result = Tensor::uninitializedF32(std::move(shape), device);

    auto& kernel = sharedKernel<FillKernel>(device);
    kernel.output = result;
    kernel.value = value;
    kernel.dispatch(pass, result.count());

    return result;
}

Tensor zeros(ComputePass& pass, std::vector<int> shape, Device& device)
{
    return fill(pass, std::move(shape), 0.f, device);
}

Tensor reshape(Tensor tensor, std::vector<int> shape)
{
    return std::move(tensor).reshaped(std::move(shape));
}

Tensor sliceRows(ComputePass& pass,
                 const Tensor& input,
                 int firstRow,
                 int rowCount,
                 Device& device)
{
    auto result = Tensor::uninitializedF32({rowCount, input.cols()}, device);
    copyRows(pass, input, firstRow, result, 0, rowCount, device);
    return result;
}

Tensor sliceColumns(ComputePass& pass,
                    const Tensor& input,
                    int firstColumn,
                    int columnCount,
                    Device& device)
{
    auto result = Tensor::uninitializedF32({input.rows(), columnCount}, device);

    auto& kernel = sharedKernel<SliceColumnsKernel>(device);
    kernel.source = input;
    kernel.destination = result;
    kernel.sourceColumnCount = (std::uint32_t) input.cols();
    kernel.columnStart = (std::uint32_t) firstColumn;
    kernel.dispatch(pass, input.rows(), columnCount);

    return result;
}

Tensor concatRows(ComputePass& pass,
                  std::initializer_list<std::reference_wrapper<const Tensor>> parts,
                  Device& device)
{
    auto totalRows = 0;

    for (const Tensor& part: parts)
        totalRows += part.rows();

    const Tensor& first = *parts.begin();
    auto result = Tensor::uninitializedF32({totalRows, first.cols()}, device);
    auto row = 0;

    for (const Tensor& part: parts)
    {
        copyRowsInto(pass, result, row, part, device);
        row += part.rows();
    }

    return result;
}

void copyRowsInto(ComputePass& pass,
                  const Tensor& destination,
                  int firstRow,
                  const Tensor& source,
                  Device& device)
{
    copyRows(pass, source, 0, destination, firstRow, source.rows(), device);
}

Tensor padRowsWithZeros(ComputePass& pass,
                        const Tensor& input,
                        int rowMultiple,
                        Device& device)
{
    auto rows = input.rows();
    auto remainder = rows % rowMultiple;
    auto padRows = remainder == 0 ? 0 : rowMultiple - remainder;

    auto result = zeros(pass, {rows + padRows, input.cols()}, device);
    copyRowsInto(pass, result, 0, input, device);

    return result;
}

Tensor prependRowsPerSegment(ComputePass& pass,
                             const Tensor& segments,
                             const SegmentPrefix& prefix,
                             Device& device)
{
    auto cols = segments.cols();
    assert(prefix.segmentRows > 0);
    assert(segments.rows() % prefix.segmentRows == 0);
    assert(prefix.prefix.cols() == cols);

    auto segmentCount = segments.rows() / prefix.segmentRows;
    auto prefixRows = prefix.prefix.rows();
    auto outputRowsPerSegment = prefixRows + prefix.segmentRows;
    auto totalOutputRows = segmentCount * outputRowsPerSegment;
    auto result = Tensor::uninitializedF32({totalOutputRows, cols}, device);

    if (totalOutputRows == 0 || cols == 0)
    {
        return result;
    }

    auto prefixRowsValue = static_cast<std::uint32_t>(prefixRows);
    auto segmentRowsValue = static_cast<std::uint32_t>(prefix.segmentRows);
    auto outputRowsValue = static_cast<std::uint32_t>(outputRowsPerSegment);

    auto& kernel = sharedKernel<PrependRowsPerSegmentKernel>(device);
    kernel.prefix = prefix.prefix;
    kernel.segments = segments;
    kernel.destination = result;
    kernel.prefixRowCount = prefixRowsValue;
    kernel.segmentRowCount = segmentRowsValue;
    kernel.outputSegmentRows = outputRowsValue;
    kernel.dispatch(pass, totalOutputRows, cols);

    return result;
}

Tensor sliceRowsPerSegment(ComputePass& pass,
                           const Tensor& input,
                           SegmentRowSlice slice,
                           Device& device)
{
    auto cols = input.cols();
    assert(slice.segmentRows > 0);
    assert(input.rows() % slice.segmentRows == 0);
    assert(slice.start >= 0);
    assert(slice.length >= 0);
    assert(slice.start + slice.length <= slice.segmentRows);

    auto segmentCount = input.rows() / slice.segmentRows;
    auto totalOutputRows = segmentCount * slice.length;
    auto result = Tensor::uninitializedF32({totalOutputRows, cols}, device);

    if (totalOutputRows == 0 || cols == 0)
    {
        return result;
    }

    auto segmentRowsValue = static_cast<std::uint32_t>(slice.segmentRows);
    auto sliceStartValue = static_cast<std::uint32_t>(slice.start);
    auto sliceLengthValue = static_cast<std::uint32_t>(slice.length);

    auto& kernel = sharedKernel<SliceRowsPerSegmentKernel>(device);
    kernel.source = input;
    kernel.destination = result;
    kernel.segmentRowCount = segmentRowsValue;
    kernel.sliceRowStart = sliceStartValue;
    kernel.sliceRowCount = sliceLengthValue;
    kernel.dispatch(pass, totalOutputRows, cols);

    return result;
}

Tensor addRowBroadcast(ComputePass& pass,
                       const Tensor& input,
                       const Tensor& singleRow,
                       Device& device)
{
    auto rows = input.rows();
    auto cols = input.cols();
    assert(singleRow.count() == cols);

    auto result = Tensor::uninitializedF32({rows, cols}, device);

    if (rows == 0 || cols == 0)
    {
        return result;
    }

    auto& kernel = sharedKernel<AddRowBroadcastKernel>(device);
    kernel.input = input;
    kernel.rowValues = singleRow;
    kernel.output = result;
    kernel.dispatch(pass, rows, cols);

    return result;
}
} // namespace eacp::ML
