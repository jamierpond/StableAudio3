#pragma once

#include "Ops.h"
#include "Weights.h"

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Tensor/Tensor.h>

#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace eacp::SA3DiT
{
struct PromptKeys
{
    ML::Tensor keys;
    std::optional<ML::Tensor> diffKeys;
    ML::Tensor keysAndValues;
    int valueColumn = 0;

    ML::TensorView values() const
    {
        return keysAndValues.columns(valueColumn, keys.cols());
    }
};

struct Prompt
{
    std::vector<PromptKeys> layers;
};

Prompt preparePrompt(GPU::ComputePass& pass,
                     const Weights& weights,
                     const ML::Tensor& crossAttnContext,
                     GPU::Device& device = GPU::Device::shared());

Prompt preparePrompt(const Weights& weights,
                     const ML::Tensor& crossAttnContext,
                     GPU::Device& device = GPU::Device::shared());

ML::Tensor timestepEmbeddingBatch(GPU::ComputePass& pass,
                                  const Weights& weights,
                                  std::span<const float> timesteps,
                                  GPU::Device& device = GPU::Device::shared());

ML::Tensor timestepEmbedding(GPU::ComputePass& pass,
                             const Weights& weights,
                             float timestep,
                             GPU::Device& device = GPU::Device::shared());

struct ConditioningInputs
{
    float timestep = 0.f;
    float secondsTotal = 0.f;
};

ML::Tensor globalConditioningBatch(GPU::ComputePass& pass,
                                   const Weights& weights,
                                   std::span<const ConditioningInputs> items,
                                   GPU::Device& device = GPU::Device::shared());

ML::Tensor globalConditioning(GPU::ComputePass& pass,
                              const Weights& weights,
                              const ConditioningInputs& inputs,
                              GPU::Device& device = GPU::Device::shared());

struct BatchSequenceLayout
{
    int batchSize = 1;
    int maxLatentRows = 0;
    int promptRowsPerItem = 0;
    GPU::BufferRange validSequenceLengths = {};
};

GPU::Buffer
    makeValidSequenceLengthsBuffer(const DiTConfig& config,
                                   std::span<const int> validLatentLengths,
                                   GPU::Device& device = GPU::Device::shared());

struct TransformerBlockLayer
{
    const DiTConfig& config;
    const LayerWeights& weights;
    const ML::Tensor& rotaryInvFreq;
};

struct ContextBlockInputs
{
    const ML::Tensor& hiddenStates;
    const ML::Tensor& globalCondBase;
    const ML::Tensor& crossAttnContext;
    bool applyLocalConditioning = false;
    BatchSequenceLayout layout = {};
};

struct PromptBlockInputs
{
    const ML::Tensor& hiddenStates;
    const ML::Tensor& globalCondBase;
    const PromptKeys& prompt;
    bool applyLocalConditioning = false;
    BatchSequenceLayout layout = {};
};

ML::Tensor transformerBlock(GPU::ComputePass& pass,
                            const TransformerBlockLayer& layer,
                            const ContextBlockInputs& inputs,
                            GPU::Device& device = GPU::Device::shared());

ML::Tensor transformerBlock(GPU::ComputePass& pass,
                            const TransformerBlockLayer& layer,
                            const PromptBlockInputs& inputs,
                            GPU::Device& device = GPU::Device::shared());

using BlockObserver =
    std::function<void(GPU::ComputePass& pass, int block, const ML::Tensor& hidden)>;

struct PromptForwardInputs
{
    const ML::Tensor& latent;
    ConditioningInputs conditioning = {};
    const Prompt& prompt;
    BlockObserver afterBlock = [](GPU::ComputePass&, int, const ML::Tensor&) {};
};

struct ContextForwardInputs
{
    const ML::Tensor& latent;
    ConditioningInputs conditioning = {};
    const ML::Tensor& crossAttnContext;
};

struct BatchPromptForwardInputs
{
    const ML::Tensor& latent;
    std::span<const ConditioningInputs> conditioning;
    const Prompt& prompt;
    BatchSequenceLayout layout = {};
    BlockObserver afterBlock = [](GPU::ComputePass&, int, const ML::Tensor&) {};
};

struct BatchContextForwardInputs
{
    const ML::Tensor& latent;
    std::span<const ConditioningInputs> conditioning;
    const ML::Tensor& crossAttnContext;
    std::span<const int> validLatentLengths = {};
};

ML::Tensor forwardBatch(GPU::ComputePass& pass,
                        const Weights& weights,
                        const BatchPromptForwardInputs& inputs,
                        GPU::Device& device = GPU::Device::shared());

ML::Tensor forwardBatch(GPU::ComputePass& pass,
                        const Weights& weights,
                        const BatchContextForwardInputs& inputs,
                        GPU::Device& device = GPU::Device::shared());

ML::Tensor forward(GPU::ComputePass& pass,
                   const Weights& weights,
                   const PromptForwardInputs& inputs,
                   GPU::Device& device = GPU::Device::shared());

ML::Tensor forward(GPU::ComputePass& pass,
                   const Weights& weights,
                   const ContextForwardInputs& inputs,
                   GPU::Device& device = GPU::Device::shared());
} // namespace eacp::SA3DiT
