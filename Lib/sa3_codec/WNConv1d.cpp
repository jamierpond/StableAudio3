#include "WNConv1d.h"

#include "GpuOps.h"

#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/Linear.h>

#include <cmath>

namespace eacp::SA3Codec
{
using namespace eacp::GPU;
using namespace eacp::ML;

std::vector<float> computeWeightNormFlat(const float* gain,
                                         const float* direction,
                                         int outChannels,
                                         int elementsPerOutput)
{
    auto flat = std::vector<float>((std::size_t) outChannels
                                   * (std::size_t) elementsPerOutput);

    for (auto out = 0; out < outChannels; ++out)
    {
        auto base = (std::size_t) out * (std::size_t) elementsPerOutput;

        auto sumOfSquares = 0.0;
        for (auto i = std::size_t {}; i < (std::size_t) elementsPerOutput; ++i)
        {
            auto value = (double) direction[base + i];
            sumOfSquares += value * value;
        }

        auto norm = (float) std::sqrt(sumOfSquares);
        auto scale = gain[out] / norm;

        for (auto i = std::size_t {}; i < (std::size_t) elementsPerOutput; ++i)
            flat[base + i] = direction[base + i] * scale;
    }

    return flat;
}

WNConv1dWeights loadWNConv1d(const SafetensorsFile& file,
                             const std::string& prefix,
                             const Conv1dShape& shape,
                             Device& device)
{
    auto gain = file.readF32(prefix + ".weight_g");
    auto direction = file.readF32(prefix + ".weight_v");

    auto elementsPerOutput = shape.inChannels * shape.kernelSize;
    auto flat = computeWeightNormFlat(
        gain.data(), direction.data(), shape.outChannels, elementsPerOutput);

    auto flatWeightTensor = Tensor::fromHostF32(
        flat.data(), {shape.outChannels, elementsPerOutput}, device);

    auto zeros = std::vector<float>((std::size_t) shape.outChannels, 0.f);
    auto biasTensor =
        shape.hasBias
            ? file.loadF32(prefix + ".bias", device)
            : Tensor::fromHostF32(zeros.data(), {shape.outChannels}, device);

    return WNConv1dWeights {.flatWeight = std::move(flatWeightTensor),
                            .bias = std::move(biasTensor),
                            .shape = shape};
}

Tensor applyWNConv1d(ComputePass& pass,
                     const Tensor& input,
                     const WNConv1dWeights& weights,
                     Device& device)
{
    auto unfolded = conv1dUnfoldGpu(pass,
                                    input,
                                    {.inChannels = weights.shape.inChannels,
                                     .kernelSize = weights.shape.kernelSize},
                                    device);

    if (weights.shape.hasBias)
    {
        return linear(pass, unfolded, weights.flatWeight, &weights.bias, device);
    }

    return linear(pass, unfolded, weights.flatWeight, nullptr, device);
}
} // namespace eacp::SA3Codec
