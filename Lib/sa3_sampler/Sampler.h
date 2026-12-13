#pragma once

#include <sa3_dit/SA3DiT.h>
#include <sa3_dit/Weights.h>

#include <eacp/Core/Utils/Containers.h>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace eacp::SA3Sampler
{
using NoiseSource = std::function<std::vector<float>(int count)>;

// Called after each step's commands have finished, with the steps done so far.
using StepCallback = std::function<void(int done, int steps)>;

// What one step made, while its pass is still recording: the model's estimate
// of the clean latent and the latent the next step starts from.
struct StepTensors
{
    const ML::Tensor& denoised;
    const ML::Tensor& latent;
    int step;
    float timestep;
    float nextTimestep;
};

// Ways to watch the sampler work without changing what it computes. beforeStep
// runs on the host before a step records; afterBlock and afterStep record into
// the step's own pass, so what they dispatch is done when onStep is called.
struct StepProbe
{
    std::function<void(int step, float timestep)> beforeStep = [](int, float) {};
    SA3DiT::BlockObserver afterBlock =
        [](GPU::ComputePass&, int, const ML::Tensor&) {};
    std::function<void(GPU::ComputePass&, const StepTensors&)> afterStep =
        [](GPU::ComputePass&, const StepTensors&) {};
};

using ModelForward =
    std::function<ML::Tensor(GPU::ComputePass&, const ML::Tensor&, float timestep)>;

NoiseSource randomNoiseSource(std::uint64_t seed);

struct LatentShape
{
    int rows = 0;
    int columns = 0;
};

struct SampleConditioning
{
    const ML::Tensor& crossAttnContext;
    int latentLength = 0;
    float secondsTotal = 0.f;
};

struct SamplingSettings
{
    int steps = 0;
    NoiseSource noiseSource;
    StepCallback onStep = [](int, int) {};
    StepProbe probe;
};

struct BatchSampleItem
{
    int latentLength = 0;
    float secondsTotal = 0.f;
    NoiseSource noiseSource;
};

struct BatchSampleConditioning
{
    const ML::Tensor& crossAttnContext;
    std::span<const BatchSampleItem> items;
    int promptRowsPerItem = 0;
};

struct BatchSamplingSettings
{
    int steps = 0;
    StepCallback onStep = [](int, int) {};
    StepProbe probe;
};

ML::Tensor pingpongSampleWithModel(const ModelForward& model,
                                   LatentShape shape,
                                   const SamplingSettings& settings,
                                   GPU::Device& device = GPU::Device::shared());

Vector<ML::Tensor> pingpongSampleBatch(const SA3DiT::Weights& weights,
                                       const BatchSampleConditioning& conditioning,
                                       const BatchSamplingSettings& settings,
                                       GPU::Device& device = GPU::Device::shared());

ML::Tensor pingpongSample(const SA3DiT::Weights& weights,
                          const SampleConditioning& conditioning,
                          const SamplingSettings& settings,
                          GPU::Device& device = GPU::Device::shared());

} // namespace eacp::SA3Sampler
