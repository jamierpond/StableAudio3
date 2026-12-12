#include "Ops.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <ML/Kernels/KernelCache.h>
#include <ML/Kernels/TensorOps.h>

#include <algorithm>
#include <cmath>

namespace eacp::SA3DiT
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
Float sigmoidOf(const Float& x)
{
    return 1.f / (1.f + exp(-x));
}

constexpr auto twoPi = 6.283185307179586f;

template <typename Kernel, typename ConfigureKernel>
Tensor dispatchRowColKernel(ComputePass& pass,
                            const Tensor& input,
                            Device& device,
                            ConfigureKernel&& configureKernel)
{
    auto result = Tensor::uninitializedF32(input.shape(), device);

    auto& kernel = ML::sharedKernel<Kernel>(device);
    kernel.input = input;
    kernel.output = result;
    configureKernel(kernel);
    kernel.dispatch(pass, input.rows(), input.cols());

    return result;
}
} // namespace

AddBroadcastRowKernel::AddBroadcastRowKernel()
{
    compile();
}

void AddBroadcastRowKernel::dispatch(ComputePass& pass,
                                     int rowStartToUse,
                                     int rowCount,
                                     int columns)
{
    columnCount = (std::uint32_t) columns;
    rowStart = (std::uint32_t) rowStartToUse;
    pass.dispatch(*this, columns, rowCount);
}

void AddBroadcastRowKernel::define()
{
    auto position = threadPosition();
    auto row = rowStart + position.y;
    auto index = row * columnCount + position.x;

    write(values, index, values[index] + addend[position.x]);
}

AdaLNModulateKernel::AdaLNModulateKernel()
{
    compile();
}

void AdaLNModulateKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    columnCount = (std::uint32_t) columns;
    pass.dispatch(*this, columns, rows);
}

void AdaLNModulateKernel::define()
{
    auto position = threadPosition();
    auto index = position.y * columnCount + position.x;

    write(
        output, index, input[index] * (1.f + scale[position.x]) + shift[position.x]);
}

SigmoidGateKernel::SigmoidGateKernel()
{
    compile();
}

void SigmoidGateKernel::dispatch(ComputePass& pass, int rows, int columns)
{
    columnCount = (std::uint32_t) columns;
    pass.dispatch(*this, columns, rows);
}

void SigmoidGateKernel::define()
{
    auto position = threadPosition();
    auto index = position.y * columnCount + position.x;

    write(output, index, input[index] * sigmoidOf(1.f - gate[position.x]));
}

ExpoFourierFeaturesKernel::ExpoFourierFeaturesKernel()
{
    compile();
}

void ExpoFourierFeaturesKernel::dispatch(ComputePass& pass, int halfDimToUse)
{
    halfDim = (std::uint32_t) halfDimToUse;
    rampDenominator = (float) std::max(halfDimToUse - 1, 1);
    pass.dispatch(*this, halfDimToUse);
}

void ExpoFourierFeaturesKernel::define()
{
    auto i = threadId();
    auto ramp = toFloat(i) / rampDenominator;
    auto freq = exp(ramp * (logMaxFreq - logMinFreq) + logMinFreq);
    auto arg = value * freq * twoPi;

    write(output, i, cos(arg));
    write(output, halfDim + i, sin(arg));
}

Tensor expoFourierFeatures(ComputePass& pass,
                           const FourierFeatureInput& input,
                           Device& device)
{
    auto result = Tensor::uninitializedF32({1, input.dim}, device);

    auto& kernel = ML::sharedKernel<ExpoFourierFeaturesKernel>(device);
    kernel.output = result;
    kernel.value = input.value;
    kernel.logMinFreq = std::log(input.frequencies.minFreq);
    kernel.logMaxFreq = std::log(input.frequencies.maxFreq);
    kernel.dispatch(pass, input.dim / 2);

    return result;
}

Tensor addBroadcastRow(ComputePass& pass,
                       const Tensor& values,
                       const RowBroadcast& broadcast,
                       Device& device)
{
    auto result = Tensor::uninitializedF32(values.shape(), device);

    copyRowsInto(pass, result, 0, values, device);

    auto& addKernel = ML::sharedKernel<AddBroadcastRowKernel>(device);
    addKernel.values = result;
    addKernel.addend = broadcast.addend;
    addKernel.dispatch(
        pass, broadcast.rowStart, values.rows() - broadcast.rowStart, values.cols());

    return result;
}

Tensor adaLNModulate(ComputePass& pass,
                     const Tensor& input,
                     const ScaleAndShift& modulation,
                     Device& device)
{
    return dispatchRowColKernel<AdaLNModulateKernel>(pass,
                                                     input,
                                                     device,
                                                     [&](AdaLNModulateKernel& kernel)
                                                     {
                                                         kernel.scale =
                                                             modulation.scale;
                                                         kernel.shift =
                                                             modulation.shift;
                                                     });
}

Tensor sigmoidGate(ComputePass& pass,
                   const Tensor& input,
                   const BufferRange& gate,
                   Device& device)
{
    return dispatchRowColKernel<SigmoidGateKernel>(
        pass, input, device, [&](SigmoidGateKernel& kernel) { kernel.gate = gate; });
}

Tensor squeezeTrailingUnitDim(Tensor input)
{
    auto shape = input.shape();

    if (shape.size() > 2 && shape.back() == 1)
    {
        shape.pop_back();
        return reshape(std::move(input), shape);
    }

    return input;
}
} // namespace eacp::SA3DiT
