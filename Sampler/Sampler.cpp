#include "Sampler.h"

#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <ML/Kernels/TensorOps.h>
#include <ML/Tensor/StorageReuse.h>

#include <memory>
#include <random>

namespace eacp::SA3Sampler
{
using namespace eacp::GPU;
using namespace eacp::ML;

NoiseSource randomNoiseSource(std::uint64_t seed)
{
    constexpr auto standardNormalMean = 0.f;
    constexpr auto standardNormalStdDev = 1.f;

    auto engine = std::make_shared<std::mt19937_64>(seed);
    auto distribution = std::make_shared<std::normal_distribution<float>>(
        standardNormalMean, standardNormalStdDev);

    return [engine, distribution](int count)
    {
        auto elementCount = static_cast<std::size_t>(count);
        auto values = std::vector<float>(elementCount);

        for (auto& value: values)
            value = (*distribution)(*engine);

        return values;
    };
}

namespace
{
Tensor uploadNoise(const NoiseSource& noiseSource, LatentShape shape, Device& device)
{
    auto values = noiseSource(shape.rows * shape.columns);
    return Tensor::fromHostF32(values.data(), {shape.rows, shape.columns}, device);
}
} // namespace

Tensor pingpongSampleWithModel(const ModelForward& model,
                               LatentShape shape,
                               const SamplingSettings& settings,
                               Device& device)
{
    constexpr auto mediumScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
    auto storageReuse = StorageReuse {device, mediumScratchBudgetBytes};
    auto x = uploadNoise(settings.noiseSource, shape, device);

    for (auto i = 0; i < settings.steps; ++i)
    {
        auto currentStep = static_cast<float>(i);
        auto nextStep = static_cast<float>(i + 1);
        auto totalSteps = static_cast<float>(settings.steps);
        auto tCurr = 1.f - currentStep / totalSteps;
        auto tNext = 1.f - nextStep / totalSteps;

        auto noise = uploadNoise(settings.noiseSource, shape, device);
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
        StorageReuse::recycle(device);
        settings.onStep(i + 1, settings.steps);
    }

    return x;
}

Tensor pingpongSample(const SA3DiT::Weights& weights,
                      const SampleConditioning& conditioning,
                      const SamplingSettings& settings,
                      Device& device)
{
    auto prompt =
        SA3DiT::preparePrompt(weights, conditioning.crossAttnContext, device);

    auto model = [&](ComputePass& pass, const Tensor& x, float timestep)
    {
        return SA3DiT::forward(pass,
                               weights,
                               {x,
                                {timestep, conditioning.secondsTotal},
                                prompt,
                                settings.probe.afterBlock},
                               device);
    };

    auto shape = LatentShape {.rows = conditioning.latentLength,
                              .columns = SA3DiT::ioChannels};
    return pingpongSampleWithModel(model, shape, settings, device);
}
} // namespace eacp::SA3Sampler
