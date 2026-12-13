#include "Ops.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/KernelCache.h>
#include <sa3_ml/Kernels/TensorOps.h>

#include <algorithm>
#include <cmath>

namespace eacp::SA3DiT
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto twoPi = 6.283185307179586f;
constexpr auto fourierTrigComponentCount = 2;
constexpr auto fourierTrigComponentCountU = 2u;
constexpr auto minimumRankWithTrailingUnitDim = 3;

Float sigmoidOf(const Float& x)
{
    return 1.f / (1.f + exp(-x));
}

int resolveEffectiveSegmentRows(int requestedSegmentRows, int totalRows)
{
    if (requestedSegmentRows > 0)
    {
        return requestedSegmentRows;
    }

    return std::max(totalRows, 1);
}

struct AdaLNDispatchParameters
{
    BufferRange scale;
    BufferRange shift;
    int segmentRows = 0;
    int scaleRowStride = 0;
    int shiftRowStride = 0;
    int scaleColumnOffset = 0;
    int shiftColumnOffset = 0;
};

struct SigmoidGateDispatchParameters
{
    BufferRange gate;
    int segmentRows = 0;
    int gateRowStride = 0;
    int gateColumnOffset = 0;
};

Tensor dispatchAdaLNModulate(ComputePass& pass,
                             const Tensor& input,
                             const AdaLNDispatchParameters& parameters,
                             Device& device)
{
    auto result = Tensor::uninitializedF32(input.shape(), device);
    auto rows = input.rows();
    auto columns = input.cols();

    if (rows == 0 || columns == 0)
    {
        return result;
    }

    auto effectiveSegmentRows =
        resolveEffectiveSegmentRows(parameters.segmentRows, rows);
    auto segmentRowsValue = static_cast<std::uint32_t>(effectiveSegmentRows);
    auto scaleStrideValue = static_cast<std::uint32_t>(parameters.scaleRowStride);
    auto shiftStrideValue = static_cast<std::uint32_t>(parameters.shiftRowStride);
    auto scaleOffsetValue = static_cast<std::uint32_t>(parameters.scaleColumnOffset);
    auto shiftOffsetValue = static_cast<std::uint32_t>(parameters.shiftColumnOffset);

    auto& kernel = ML::sharedKernel<AdaLNModulateKernel>(device);
    kernel.input = input;
    kernel.scale = parameters.scale;
    kernel.shift = parameters.shift;
    kernel.output = result;
    kernel.segmentRows = segmentRowsValue;
    kernel.scaleRowStride = scaleStrideValue;
    kernel.shiftRowStride = shiftStrideValue;
    kernel.scaleColumnOffset = scaleOffsetValue;
    kernel.shiftColumnOffset = shiftOffsetValue;
    kernel.dispatch(pass, rows, columns);

    return result;
}

Tensor dispatchSigmoidGate(ComputePass& pass,
                           const Tensor& input,
                           const SigmoidGateDispatchParameters& parameters,
                           Device& device)
{
    auto result = Tensor::uninitializedF32(input.shape(), device);
    auto rows = input.rows();
    auto columns = input.cols();

    if (rows == 0 || columns == 0)
    {
        return result;
    }

    auto effectiveSegmentRows =
        resolveEffectiveSegmentRows(parameters.segmentRows, rows);
    auto segmentRowsValue = static_cast<std::uint32_t>(effectiveSegmentRows);
    auto gateStrideValue = static_cast<std::uint32_t>(parameters.gateRowStride);
    auto gateOffsetValue = static_cast<std::uint32_t>(parameters.gateColumnOffset);

    auto& kernel = ML::sharedKernel<SigmoidGateKernel>(device);
    kernel.input = input;
    kernel.gate = parameters.gate;
    kernel.output = result;
    kernel.segmentRows = segmentRowsValue;
    kernel.gateRowStride = gateStrideValue;
    kernel.gateColumnOffset = gateOffsetValue;
    kernel.dispatch(pass, rows, columns);

    return result;
}
} // namespace

AddBroadcastRowKernel::AddBroadcastRowKernel()
{
    compile();
}

void AddBroadcastRowKernel::dispatch(ComputePass& pass,
                                     int postPrefixRows,
                                     int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, postPrefixRows);
}

void AddBroadcastRowKernel::define()
{
    auto position = threadPosition();
    auto postPrefixRows = segmentRows - rowStart;
    auto segment = position.y / postPrefixRows;
    auto rowInSegment = rowStart + (position.y % postPrefixRows);
    auto row = segment * segmentRows + rowInSegment;
    auto index = row * columnCount + position.x;
    auto addendIndex = segment * addendRowStride + position.x;

    write(values, index, values[index] + addend[addendIndex]);
}

AdaLNModulateKernel::AdaLNModulateKernel()
{
    compile();
}

void AdaLNModulateKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, rows);
}

void AdaLNModulateKernel::define()
{
    auto position = threadPosition();
    auto index = position.y * columnCount + position.x;
    auto segment = position.y / segmentRows;
    auto scaleIndex = segment * scaleRowStride + scaleColumnOffset + position.x;
    auto shiftIndex = segment * shiftRowStride + shiftColumnOffset + position.x;

    write(
        output, index, input[index] * (1.f + scale[scaleIndex]) + shift[shiftIndex]);
}

SigmoidGateKernel::SigmoidGateKernel()
{
    compile();
}

void SigmoidGateKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    auto columnCountValue = static_cast<std::uint32_t>(columns);
    columnCount = columnCountValue;
    pass.dispatch(*this, columns, rows);
}

void SigmoidGateKernel::define()
{
    auto position = threadPosition();
    auto index = position.y * columnCount + position.x;
    auto segment = position.y / segmentRows;
    auto gateIndex = segment * gateRowStride + gateColumnOffset + position.x;

    write(output, index, input[index] * sigmoidOf(1.f - gate[gateIndex]));
}

ExpoFourierFeaturesKernel::ExpoFourierFeaturesKernel()
{
    compile();
}

void ExpoFourierFeaturesKernel::dispatch(ComputePass& pass,
                                         int halfDimToUse,
                                         int batchCount)
{
    auto halfDimValue = static_cast<std::uint32_t>(halfDimToUse);
    auto denominatorSteps = std::max(halfDimToUse - 1, 1);
    auto denominatorValue = static_cast<float>(denominatorSteps);

    halfDim = halfDimValue;
    rampDenominator = denominatorValue;
    pass.dispatch(*this, halfDimToUse, batchCount);
}

void ExpoFourierFeaturesKernel::define()
{
    auto position = threadPosition();
    auto col = position.x;
    auto row = position.y;
    auto ramp = toFloat(col) / rampDenominator;
    auto freq = exp(ramp * (logMaxFreq - logMinFreq) + logMinFreq);
    auto arg = values[row] * freq * twoPi;
    auto rowOffset = row * (halfDim * fourierTrigComponentCountU);

    write(output, rowOffset + col, cos(arg));
    write(output, rowOffset + halfDim + col, sin(arg));
}

Tensor expoFourierFeaturesBatch(ComputePass& pass,
                                const BatchFourierFeatureInput& input,
                                Device& device)
{
    auto batchCount = input.values.count();
    auto result = Tensor::uninitializedF32({batchCount, input.dim}, device);

    if (batchCount == 0 || input.dim == 0)
    {
        return result;
    }

    auto& kernel = ML::sharedKernel<ExpoFourierFeaturesKernel>(device);
    kernel.output = result;
    kernel.values = input.values;
    kernel.logMinFreq = std::log(input.frequencies.minFreq);
    kernel.logMaxFreq = std::log(input.frequencies.maxFreq);
    kernel.dispatch(pass, input.dim / fourierTrigComponentCount, batchCount);

    return result;
}

Tensor expoFourierFeatures(ComputePass& pass,
                           const FourierFeatureInput& input,
                           Device& device)
{
    auto singleValue = Tensor::fromHostF32(&input.value, {1}, device);
    return expoFourierFeaturesBatch(
        pass, {singleValue, input.dim, input.frequencies}, device);
}

Tensor addBroadcastRow(ComputePass& pass,
                       const Tensor& values,
                       const RowBroadcast& broadcast,
                       Device& device)
{
    auto result = Tensor::uninitializedF32(values.shape(), device);
    copyRowsInto(pass, result, 0, values, device);

    auto totalRows = values.rows();
    auto columns = values.cols();

    if (totalRows == 0 || columns == 0)
    {
        return result;
    }

    auto effectiveSegmentRows =
        resolveEffectiveSegmentRows(broadcast.segmentRows, totalRows);
    auto postPrefixPerSegment = effectiveSegmentRows - broadcast.rowStart;

    if (postPrefixPerSegment <= 0)
    {
        return result;
    }

    auto segmentCount = totalRows / effectiveSegmentRows;
    auto totalPostPrefixRows = segmentCount * postPrefixPerSegment;
    auto addendStride = broadcast.addend.count() > columns ? columns : 0;

    auto rowStartValue = static_cast<std::uint32_t>(broadcast.rowStart);
    auto segmentRowsValue = static_cast<std::uint32_t>(effectiveSegmentRows);
    auto addendStrideValue = static_cast<std::uint32_t>(addendStride);

    auto& addKernel = ML::sharedKernel<AddBroadcastRowKernel>(device);
    addKernel.values = result;
    addKernel.addend = broadcast.addend;
    addKernel.rowStart = rowStartValue;
    addKernel.segmentRows = segmentRowsValue;
    addKernel.addendRowStride = addendStrideValue;
    addKernel.dispatch(pass, totalPostPrefixRows, columns);

    return result;
}

Tensor adaLNModulate(ComputePass& pass,
                     const Tensor& input,
                     const ScaleAndShift& modulation,
                     Device& device)
{
    return dispatchAdaLNModulate(pass,
                                 input,
                                 {.scale = modulation.scale,
                                  .shift = modulation.shift,
                                  .segmentRows = input.rows()},
                                 device);
}

Tensor adaLNModulate(ComputePass& pass,
                     const Tensor& input,
                     const SegmentedScaleAndShift& modulation,
                     Device& device)
{
    return dispatchAdaLNModulate(
        pass,
        input,
        {.scale = modulation.scale.range(),
         .shift = modulation.shift.range(),
         .segmentRows = modulation.segmentRows,
         .scaleRowStride = modulation.scale.rowStride(),
         .shiftRowStride = modulation.shift.rowStride(),
         .scaleColumnOffset = modulation.scale.columnOffset(),
         .shiftColumnOffset = modulation.shift.columnOffset()},
        device);
}

Tensor sigmoidGate(ComputePass& pass,
                   const Tensor& input,
                   const BufferRange& gate,
                   Device& device)
{
    return dispatchSigmoidGate(
        pass, input, {.gate = gate, .segmentRows = input.rows()}, device);
}

Tensor sigmoidGate(ComputePass& pass,
                   const Tensor& input,
                   const SegmentedGate& modulation,
                   Device& device)
{
    return dispatchSigmoidGate(pass,
                               input,
                               {.gate = modulation.gate.range(),
                                .segmentRows = modulation.segmentRows,
                                .gateRowStride = modulation.gate.rowStride(),
                                .gateColumnOffset = modulation.gate.columnOffset()},
                               device);
}

Tensor squeezeTrailingUnitDim(Tensor input)
{
    auto shape = input.shape();

    if (static_cast<int>(shape.size()) >= minimumRankWithTrailingUnitDim
        && shape.back() == 1)
    {
        shape.pop_back();
        return reshape(std::move(input), shape);
    }

    return input;
}
} // namespace eacp::SA3DiT
