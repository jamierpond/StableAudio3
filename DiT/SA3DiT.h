#pragma once

#include "Ops.h"
#include "Weights.h"

#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <ML/Tensor/Tensor.h>

#include <functional>
#include <optional>
#include <vector>

namespace eacp::SA3DiT
{
// What one layer's cross-attention reads from the prompt: its normed keys (and
// the differential second set) and its values. They depend on the prompt and
// the weights and on nothing a step changes, so they are made once per prompt.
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

// The prompt's keys and values for every layer, from the text encoder's
// embeddings. The second form records and submits a command buffer of its own.
Prompt preparePrompt(GPU::ComputePass& pass,
                     const Weights& weights,
                     const ML::Tensor& crossAttnContext,
                     GPU::Device& device = GPU::Device::shared());

Prompt preparePrompt(const Weights& weights,
                     const ML::Tensor& crossAttnContext,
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

ML::Tensor globalConditioning(GPU::ComputePass& pass,
                              const Weights& weights,
                              const ConditioningInputs& inputs,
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
};

struct PromptBlockInputs
{
    const ML::Tensor& hiddenStates;
    const ML::Tensor& globalCondBase;
    const PromptKeys& prompt;
    bool applyLocalConditioning = false;
};

ML::Tensor transformerBlock(GPU::ComputePass& pass,
                            const TransformerBlockLayer& layer,
                            const ContextBlockInputs& inputs,
                            GPU::Device& device = GPU::Device::shared());

ML::Tensor transformerBlock(GPU::ComputePass& pass,
                            const TransformerBlockLayer& layer,
                            const PromptBlockInputs& inputs,
                            GPU::Device& device = GPU::Device::shared());

// Called while forward() records, after each transformer block, with the
// block's index and its output. Whatever it records lands in the same pass,
// after that block and before the next; it changes nothing forward() computes.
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

ML::Tensor forward(GPU::ComputePass& pass,
                   const Weights& weights,
                   const PromptForwardInputs& inputs,
                   GPU::Device& device = GPU::Device::shared());

// forward() with the prompt prepared in the same pass: one step's worth of
// work more than the form above, for a caller that runs one step.
ML::Tensor forward(GPU::ComputePass& pass,
                   const Weights& weights,
                   const ContextForwardInputs& inputs,
                   GPU::Device& device = GPU::Device::shared());

// Every kernel a forward pass dispatches, for a caller to build ahead of the
// first step.
} // namespace eacp::SA3DiT
