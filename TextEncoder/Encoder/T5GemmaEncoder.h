#pragma once

#include <eacp/GPU/Frame/ComputePass.h>
#include <ML/Loader/SafetensorsFile.h>
#include <ML/Tensor/Tensor.h>

#include <optional>
#include <string>
#include <vector>

namespace eacp::SA3TextEncoder
{
struct TokenSequence
{
    const std::vector<int>& ids;
    int validLength = 0;
};

class T5GemmaEncoder
{
public:
    static constexpr int hiddenSize = 768;
    static constexpr int numLayers = 12;
    static constexpr int numHeads = 12;
    static constexpr int headDim = 64;

    static std::optional<T5GemmaEncoder>
        load(const std::string& safetensorsPath,
             GPU::Device& device = GPU::Device::shared());

    ML::Tensor encodeTokens(GPU::ComputePass& pass,
                            const std::vector<int>& tokenIds,
                            int validLength,
                            GPU::Device& device = GPU::Device::shared()) const;

    ML::Tensor
        encodeTokensThroughLayer(GPU::ComputePass& pass,
                                 const TokenSequence& tokens,
                                 int layerCount,
                                 GPU::Device& device = GPU::Device::shared()) const;

private:
    struct Layer
    {
        ML::Tensor preSelfAttnNormGamma;
        ML::Tensor postSelfAttnNormGamma;
        ML::Tensor preFeedforwardNormGamma;
        ML::Tensor postFeedforwardNormGamma;
        ML::Tensor qWeight;
        ML::Tensor kWeight;
        ML::Tensor vWeight;
        ML::Tensor oWeight;
        ML::Tensor gateWeight;
        ML::Tensor upWeight;
        ML::Tensor downWeight;
    };

    struct LayerPrefix
    {
        std::string value;
    };

    struct LoadedModel
    {
        ML::SafetensorsFile file;
        std::vector<Layer> layers;
        ML::Tensor finalNormGamma;
        ML::Tensor invFreq;
    };

    struct LayerAttentionInput
    {
        const ML::Tensor& hidden;
        const ML::Tensor& additiveMask;
    };

    struct LayerStackSlice
    {
        const ML::Tensor& additiveMask;
        int layerCount = 0;
    };

    explicit T5GemmaEncoder(LoadedModel loadedModel);

    static Layer loadLayerWeights(const ML::SafetensorsFile& file,
                                  const LayerPrefix& prefix,
                                  GPU::Device& device);

    ML::Tensor applyLayerSelfAttention(GPU::ComputePass& pass,
                                       const Layer& layer,
                                       const LayerAttentionInput& input,
                                       GPU::Device& device) const;

    ML::Tensor applyLayerFeedforward(GPU::ComputePass& pass,
                                     const Layer& layer,
                                     const ML::Tensor& hidden,
                                     GPU::Device& device) const;

    ML::Tensor runLayers(GPU::ComputePass& pass,
                         ML::Tensor hidden,
                         const LayerStackSlice& slice,
                         GPU::Device& device) const;

    LoadedModel model;
};
} // namespace eacp::SA3TextEncoder
