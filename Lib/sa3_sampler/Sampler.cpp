#include "Sampler.h"

#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/TensorOps.h>
#include <sa3_ml/Tensor/StorageReuse.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <random>
#include <utility>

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
        {
            value = (*distribution)(*engine);
        }

        return values;
    };
}

namespace
{
constexpr auto mediumScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
constexpr auto unitWeight = 1.f;
constexpr auto singleItemBatchSize = 1;

using NoiseTensorSupplier = std::function<Tensor()>;

struct PingpongExecution
{
    const ModelForward& model;
    const NoiseTensorSupplier& makeNoise;
    const BatchSamplingSettings& settings;
};

struct BatchSamplePlan
{
    int batchSize = 0;
    int maxLatentRows = 0;
    int columns = 0;
    int promptRowsPerItem = 0;
    Vector<int> validLengths;
    std::optional<Buffer> validLengthsBuffer;

    SA3DiT::BatchSequenceLayout makeLayout() const
    {
        auto validRange = validLengthsBuffer.has_value()
                              ? BufferRange::of(*validLengthsBuffer)
                              : BufferRange {};
        return SA3DiT::BatchSequenceLayout {
            .batchSize = batchSize,
            .maxLatentRows = maxLatentRows,
            .promptRowsPerItem = promptRowsPerItem,
            .validSequenceLengths = validRange,
        };
    }
};

Tensor uploadSingleNoise(const NoiseSource& noiseSource,
                         LatentShape shape,
                         Device& device)
{
    auto values = noiseSource(shape.rows * shape.columns);
    return Tensor::fromHostF32(values.data(), {shape.rows, shape.columns}, device);
}

BatchSamplePlan buildBatchSamplePlan(const SA3DiT::Weights& weights,
                                     const BatchSampleConditioning& conditioning,
                                     Device& device)
{
    auto plan = BatchSamplePlan {};
    plan.batchSize = static_cast<int>(conditioning.items.size());
    plan.columns = weights.config.ioChannels;
    plan.validLengths.reserve(plan.batchSize);

    for (const auto& item: conditioning.items)
    {
        auto clampedLength = std::max(item.latentLength, 0);
        plan.validLengths.add(clampedLength);
        plan.maxLatentRows = std::max(plan.maxLatentRows, clampedLength);
    }

    plan.promptRowsPerItem =
        conditioning.promptRowsPerItem > 0
            ? conditioning.promptRowsPerItem
            : conditioning.crossAttnContext.rows() / plan.batchSize;

    if (plan.batchSize > singleItemBatchSize)
    {
        auto lengthsSpan = std::span<const int> {plan.validLengths.data(),
                                                 plan.validLengths.getSize()};
        plan.validLengthsBuffer.emplace(SA3DiT::makeValidSequenceLengthsBuffer(
            weights.config, lengthsSpan, device));
    }

    return plan;
}

Tensor uploadPaddedBatchNoise(std::span<const BatchSampleItem> items,
                              const BatchSamplePlan& plan,
                              Device& device)
{
    auto totalRows = plan.batchSize * plan.maxLatentRows;
    auto totalElements = totalRows * plan.columns;
    auto hostValues = Vector<float> {};
    hostValues.assign(totalElements, 0.f);

    for (auto itemIndex = 0; itemIndex < plan.batchSize; ++itemIndex)
    {
        auto validRows = plan.validLengths[itemIndex];
        auto validCount = validRows * plan.columns;
        const auto& item = items[static_cast<std::size_t>(itemIndex)];
        // Draw only validCount floats so each clip's RNG matches solo sampling.
        auto itemNoise = item.noiseSource(validCount);
        auto destinationOffset = itemIndex * plan.maxLatentRows * plan.columns;

        for (auto element = 0; element < validCount; ++element)
        {
            auto sourceIndex = static_cast<std::size_t>(element);
            hostValues[destinationOffset + element] = itemNoise[sourceIndex];
        }
    }

    return Tensor::fromHostF32(hostValues.data(), {totalRows, plan.columns}, device);
}

Vector<SA3DiT::ConditioningInputs>
    makeStepConditioning(std::span<const BatchSampleItem> items, float timestep)
{
    auto itemCount = static_cast<int>(items.size());
    auto conditioning = Vector<SA3DiT::ConditioningInputs> {};
    conditioning.reserve(itemCount);

    for (const auto& item: items)
    {
        conditioning.add(SA3DiT::ConditioningInputs {
            .timestep = timestep,
            .secondsTotal = item.secondsTotal,
        });
    }

    return conditioning;
}

Tensor runPingpongLoop(const PingpongExecution& execution, Device& device)
{
    const auto& settings = execution.settings;
    auto x = execution.makeNoise();

    for (auto step = 0; step < settings.steps; ++step)
    {
        auto currentStep = static_cast<float>(step);
        auto nextStep = static_cast<float>(step + 1);
        auto totalSteps = static_cast<float>(settings.steps);
        auto tCurr = unitWeight - currentStep / totalSteps;
        auto tNext = unitWeight - nextStep / totalSteps;

        auto noise = execution.makeNoise();
        settings.probe.beforeStep(step, tCurr);
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            auto velocity = execution.model(pass, x, tCurr);
            auto denoised =
                scaleAndAdd(pass, x, unitWeight, velocity, -tCurr, device);

            x = scaleAndAdd(
                pass, denoised, unitWeight - tNext, noise, tNext, device);
            settings.probe.afterStep(pass, {denoised, x, step, tCurr, tNext});
        }

        commands.commit();
        StorageReuse::recycle(device);
        settings.onStep(step + 1, settings.steps);
    }

    return x;
}

Vector<Tensor> sliceValidBatchLatents(Tensor&& stackedLatents,
                                      const BatchSamplePlan& plan,
                                      Device& device)
{
    auto outputs = Vector<Tensor> {};
    outputs.reserve(plan.batchSize);

    if (plan.batchSize == singleItemBatchSize)
    {
        outputs.add(std::move(stackedLatents));
        return outputs;
    }

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();

        for (auto itemIndex = 0; itemIndex < plan.batchSize; ++itemIndex)
        {
            auto firstRow = itemIndex * plan.maxLatentRows;
            auto rowCount = plan.validLengths[itemIndex];
            outputs.add(sliceRows(pass, stackedLatents, firstRow, rowCount, device));
        }
    }

    commands.commit();
    stackedLatents = Tensor {};
    StorageReuse::recycle(device);
    return outputs;
}
} // namespace

Tensor pingpongSampleWithModel(const ModelForward& model,
                               LatentShape shape,
                               const SamplingSettings& settings,
                               Device& device)
{
    auto storageReuse = StorageReuse {device, mediumScratchBudgetBytes};
    auto makeNoise = [&]
    { return uploadSingleNoise(settings.noiseSource, shape, device); };
    auto batchSettings = BatchSamplingSettings {
        .steps = settings.steps,
        .onStep = settings.onStep,
        .probe = settings.probe,
    };

    return runPingpongLoop({model, makeNoise, batchSettings}, device);
}

Vector<Tensor> pingpongSampleBatch(const SA3DiT::Weights& weights,
                                   const BatchSampleConditioning& conditioning,
                                   const BatchSamplingSettings& settings,
                                   Device& device)
{
    if (conditioning.items.empty())
    {
        return {};
    }

    auto storageReuse = StorageReuse {device, mediumScratchBudgetBytes};
    auto plan = buildBatchSamplePlan(weights, conditioning, device);
    auto layout = plan.makeLayout();
    auto prompt =
        SA3DiT::preparePrompt(weights, conditioning.crossAttnContext, device);
    StorageReuse::recycle(device);

    auto makeNoise = [&]
    { return uploadPaddedBatchNoise(conditioning.items, plan, device); };

    auto model = [&](ComputePass& pass, const Tensor& x, float timestep)
    {
        auto stepConditioning = makeStepConditioning(conditioning.items, timestep);
        auto conditioningSpan = std::span<const SA3DiT::ConditioningInputs> {
            stepConditioning.data(), stepConditioning.getSize()};

        return SA3DiT::forwardBatch(pass,
                                    weights,
                                    {.latent = x,
                                     .conditioning = conditioningSpan,
                                     .prompt = prompt,
                                     .layout = layout,
                                     .afterBlock = settings.probe.afterBlock},
                                    device);
    };

    auto stackedLatents = runPingpongLoop({model, makeNoise, settings}, device);
    return sliceValidBatchLatents(std::move(stackedLatents), plan, device);
}

Tensor pingpongSample(const SA3DiT::Weights& weights,
                      const SampleConditioning& conditioning,
                      const SamplingSettings& settings,
                      Device& device)
{
    auto singleItem = BatchSampleItem {
        .latentLength = conditioning.latentLength,
        .secondsTotal = conditioning.secondsTotal,
        .noiseSource = settings.noiseSource,
    };
    auto itemsSpan =
        std::span<const BatchSampleItem> {&singleItem, singleItemBatchSize};
    auto batchConditioning = BatchSampleConditioning {
        .crossAttnContext = conditioning.crossAttnContext,
        .items = itemsSpan,
        .promptRowsPerItem = conditioning.crossAttnContext.rows(),
    };
    auto batchSettings = BatchSamplingSettings {
        .steps = settings.steps,
        .onStep = settings.onStep,
        .probe = settings.probe,
    };

    auto latents =
        pingpongSampleBatch(weights, batchConditioning, batchSettings, device);
    return std::move(latents.front());
}
} // namespace eacp::SA3Sampler
