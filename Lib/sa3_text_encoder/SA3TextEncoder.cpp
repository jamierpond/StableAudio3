#include "SA3TextEncoder.h"

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/KernelCache.h>

#include <cstdint>

namespace eacp::SA3TextEncoder
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
struct PadRowSelectGrid
{
    int totalRows = 0;
    int promptRows = 0;
    int dimension = 0;
};

class PadRowSelectKernel final : public ComputeProgram
{
public:
    PadRowSelectKernel() { compile(); }

    void dispatch(ComputePass& pass, const PadRowSelectGrid& grid)
    {
        auto dimensionValue = static_cast<std::uint32_t>(grid.dimension);
        auto promptRowCount = static_cast<std::uint32_t>(grid.promptRows);
        dimension = dimensionValue;
        promptRows = promptRowCount;
        pass.dispatch(*this, grid.totalRows * grid.dimension);
    }

    Uniform<InputBuffer> encoded;
    Uniform<InputBuffer> paddingEmbedding;
    Uniform<UIntInputBuffer> validLengths;
    Uniform<OutputBuffer> output;
    Uniform<UInt> dimension;
    Uniform<UInt> promptRows;

    EACP_SHADER(
        encoded, paddingEmbedding, validLengths, output, dimension, promptRows)

private:
    void define() override
    {
        auto i = threadId();
        auto col = i % dimension;
        auto row = i / dimension;
        auto segment = row / promptRows;
        auto localRow = row % promptRows;

        write(output,
              i,
              select(localRow < validLengths[segment],
                     encoded[i],
                     paddingEmbedding[col]));
    }
};

struct TokenizedPromptBatch
{
    Vector<int> flatIds;
    Vector<int> validLengths;
};

struct PaddedRowSelection
{
    const Tensor& encoded;
    const Tensor& paddingEmbedding;
    BufferRange validLengths = {};
    int totalRows = 0;
    int promptRows = 0;
};

TokenizedPromptBatch tokenizePromptBatch(const BpeTokenizer& tokenizer,
                                         std::span<const std::string> texts)
{
    auto promptCount = static_cast<int>(texts.size());
    auto batch = TokenizedPromptBatch {};
    batch.flatIds.reserve(promptCount * SA3TextEncoderModel::maxLength);
    batch.validLengths.reserve(promptCount);

    for (const auto& text: texts)
    {
        auto tokenized = tokenizer.encode(text, SA3TextEncoderModel::maxLength);

        for (auto tokenId: tokenized.ids)
        {
            batch.flatIds.add(tokenId);
        }

        batch.validLengths.add(tokenized.validLength);
    }

    return batch;
}

Tensor substitutePaddedRows(ComputePass& pass,
                            const PaddedRowSelection& selection,
                            Device& device)
{
    constexpr auto hiddenSize = T5GemmaEncoder::hiddenSize;
    auto output =
        Tensor::uninitializedF32({selection.totalRows, hiddenSize}, device);

    auto& kernel = ML::sharedKernel<PadRowSelectKernel>(device);
    kernel.encoded = selection.encoded;
    kernel.paddingEmbedding = selection.paddingEmbedding;
    kernel.validLengths = selection.validLengths;
    kernel.output = output;
    kernel.dispatch(pass,
                    {.totalRows = selection.totalRows,
                     .promptRows = selection.promptRows,
                     .dimension = hiddenSize});

    return output;
}
} // namespace

SA3TextEncoderModel::SA3TextEncoderModel(BpeTokenizer tokenizerToUse,
                                         T5GemmaEncoder encoderToUse,
                                         Tensor paddingEmbeddingToUse)
    : tokenizer(std::move(tokenizerToUse))
    , encoder(std::move(encoderToUse))
    , paddingEmbedding(std::move(paddingEmbeddingToUse))
{
}

std::optional<SA3TextEncoderModel>
    SA3TextEncoderModel::load(const std::string& tokenizerJsonPath,
                              const std::string& t5gemmaSafetensorsPath,
                              const std::string& conditionerSafetensorsPath,
                              Device& device)
{
    auto conditioner = SafetensorsFile::open(FilePath {conditionerSafetensorsPath});

    if (!conditioner.has_value())
    {
        return std::nullopt;
    }

    return load(BpeTokenizer::load(tokenizerJsonPath),
                t5gemmaSafetensorsPath,
                *conditioner,
                device);
}

std::optional<SA3TextEncoderModel>
    SA3TextEncoderModel::load(std::optional<BpeTokenizer> tokenizer,
                              const std::string& t5gemmaSafetensorsPath,
                              const SafetensorsFile& conditioner,
                              Device& device)
{
    if (!tokenizer.has_value())
    {
        return std::nullopt;
    }

    auto encoder = T5GemmaEncoder::load(t5gemmaSafetensorsPath, device);

    if (!encoder.has_value())
    {
        return std::nullopt;
    }

    auto paddingEmbedding = conditioner.loadF32(
        "conditioner.conditioners.prompt.padding_embedding", device);

    return SA3TextEncoderModel {
        std::move(*tokenizer), std::move(*encoder), std::move(paddingEmbedding)};
}

PromptBatchEncoding SA3TextEncoderModel::encodePrompts(
    ComputePass& pass, std::span<const std::string> texts, Device& device) const
{
    if (texts.empty())
    {
        return {};
    }

    auto tokenized = tokenizePromptBatch(tokenizer, texts);
    auto flatIdsSpan =
        std::span<const int> {tokenized.flatIds.data(), tokenized.flatIds.getSize()};
    auto validLengthsSpan = std::span<const int> {tokenized.validLengths.data(),
                                                  tokenized.validLengths.getSize()};
    auto encoded = encoder.encodeTokenBatch(pass,
                                            {.flatIds = flatIdsSpan,
                                             .validLengths = validLengthsSpan,
                                             .sequenceLength = maxLength},
                                            device);

    auto promptCount = static_cast<int>(texts.size());
    auto totalRows = promptCount * maxLength;
    auto embeddings = substitutePaddedRows(
        pass,
        {.encoded = encoded.hidden,
         .paddingEmbedding = paddingEmbedding,
         .validLengths = BufferRange::of(*encoded.validLengthsBuffer),
         .totalRows = totalRows,
         .promptRows = maxLength},
        device);

    return PromptBatchEncoding {.embeddings = std::move(embeddings),
                                .validLengths = std::move(tokenized.validLengths),
                                .validLengthsBuffer =
                                    std::move(encoded.validLengthsBuffer)};
}

PromptEncoding SA3TextEncoderModel::encodePrompt(ComputePass& pass,
                                                 const std::string& text,
                                                 Device& device) const
{
    constexpr auto singlePromptCount = 1;
    auto singlePrompt = std::span<const std::string> {&text, singlePromptCount};
    auto batch = encodePrompts(pass, singlePrompt, device);

    return PromptEncoding {.embeddings = std::move(batch.embeddings),
                           .validLength = batch.validLengths.front(),
                           .validLengthsBuffer =
                               std::move(batch.validLengthsBuffer)};
}

void forEachTextEncoderShaderGraph(const GPU::ShaderGraphVisitor& visit)
{
    visit(PadRowSelectKernel {}.graph());
}
} // namespace eacp::SA3TextEncoder
