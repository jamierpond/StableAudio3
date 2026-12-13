#pragma once

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Loader/SafetensorsFile.h>
#include <sa3_ml/Tensor/Tensor.h>

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace eacp::SA3TextEncoder
{
struct TokenSequence
{
    const std::vector<int>& ids;
    int validLength = 0;
};

struct TokenBatch
{
    std::span<const int> flatIds;
    std::span<const int> validLengths;
    int sequenceLength = 0;
};

struct EncodedTokenBatch
{
    ML::Tensor hidden;
    std::optional<GPU::Buffer> validLengthsBuffer;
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

    EncodedTokenBatch
        encodeTokenBatch(GPU::ComputePass& pass,
                         const TokenBatch& batch,
                         GPU::Device& device = GPU::Device::shared()) const;

    EncodedTokenBatch encodeTokenBatchThroughLayer(
        GPU::ComputePass& pass,
        const TokenBatch& batch,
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
        Vector<Layer> layers;
        ML::Tensor finalNormGamma;
        ML::Tensor invFreq;
    };

    struct LayerAttentionInput
    {
        const ML::Tensor& hidden;
        GPU::BufferRange validLengths = {};
        int segmentRows = 0;
    };

    struct LayerStackSlice
    {
        GPU::BufferRange validLengths = {};
        int segmentRows = 0;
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
