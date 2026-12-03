#include "Sampler.h"

#include <eacp/GPU/Buffer/BufferPool.h>
#include <eacp/GPU/Codegen/KernelCache.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <eacp/ML/Kernels/TensorOps.h>

#include <memory>
#include <random>

namespace eacp::SA3Sampler
{
using namespace eacp::GPU;
using namespace eacp::ML;

NoiseSource randomNoiseSource(std::uint64_t seed)
{
    auto engine = std::make_shared<std::mt19937_64>(seed);
    auto distribution = std::make_shared<std::normal_distribution<float>>(0.f, 1.f);

    return [engine, distribution](int count)
    {
        auto values = std::vector<float>((std::size_t) count);

        for (auto& value: values)
            value = (*distribution)(*engine);

        return values;
    };
}

namespace
{
Tensor uploadNoise(const NoiseSource& noiseSource,
                   int rows,
                   int columns,
                   Device& device)
{
    auto values = noiseSource(rows * columns);
    return Tensor::fromHostF32(values.data(), {rows, columns}, device);
}
} // namespace

Tensor pingpongSampleWithModel(const ModelForward& model,
                               int latentRows,
                               int latentColumns,
                               const SamplingSettings& settings,
                               Device& device)
{
#if defined(_WIN32)
    // Medium's step temporaries exceed the normal 2 GiB idle cache. Reusing
    // that working set avoids thousands of CreateCommittedResource calls per
    // step on D3D12. The scope restores the idle budget and remains capped at
    // a quarter of the device's memory budget on smaller cards.
    auto scratchBudget =
        BufferPool::of(device).keepUnusedUpTo(8ll * 1024 * 1024 * 1024);
#endif
    auto x = uploadNoise(settings.noiseSource, latentRows, latentColumns, device);

    for (auto i = 0; i < settings.steps; ++i)
    {
        auto tCurr = 1.f - (float) i / (float) settings.steps;
        auto tNext = 1.f - (float) (i + 1) / (float) settings.steps;

        auto noise =
            uploadNoise(settings.noiseSource, latentRows, latentColumns, device);
        settings.probe.beforeStep(i, tCurr);
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();

            auto velocity = model(pass, x, tCurr);
            auto denoised = scaleAndAdd(pass, x, 1.f, velocity, -tCurr, device);

            x = scaleAndAdd(pass, denoised, 1.f - tNext, noise, tNext, device);
            settings.probe.afterStep(pass, {denoised, x, i, tCurr, tNext});
        }

        commands.commit();
        settings.onStep(i + 1, settings.steps);
    }

    return x;
}

Tensor pingpongSample(const SA3DiT::Weights& weights,
                      const Tensor& crossAttnContext,
                      int latentLength,
                      float secondsTotal,
                      const SamplingSettings& settings,
                      Device& device)
{
    auto prompt = SA3DiT::preparePrompt(weights, crossAttnContext, device);

    auto model = [&](ComputePass& pass, const Tensor& x, float timestep)
    {
        return SA3DiT::forward(pass,
                               weights,
                               x,
                               timestep,
                               secondsTotal,
                               prompt,
                               device,
                               settings.probe.afterBlock);
    };

    return pingpongSampleWithModel(
        model, latentLength, SA3DiT::ioChannels, settings, device);
}
} // namespace eacp::SA3Sampler
