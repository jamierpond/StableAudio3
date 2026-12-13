#include "GoldenIO.h"

#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Files.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_checkpoints/Checkpoints.h>
#include <sa3_text_encoder/Encoder/T5GemmaEncoder.h>
#include <sa3_text_encoder/SA3TextEncoder.h>

#include <NanoTest/NanoTest.h>
#include <Tests/SkipWithoutCheckpoint.h>

#include <algorithm>
#include <cmath>
#include <span>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;
using namespace eacp::SA3TextEncoder;

namespace
{
constexpr auto goldenFinalTolerance = 0.5f;
constexpr auto paddingRowTolerance = 1.0e-5f;
constexpr auto exactMatchTolerance = 0.f;
constexpr auto batchedGoldenSequenceCount = 2;
constexpr auto singleTokenValidLength = 1;
constexpr auto firstPaddedRowIndex = 1;

std::string getT5GemmaWeightsPath()
{
    return (eacp::SA3Checkpoints::directory(eacp::SA3Checkpoints::smallMusic)
            / "t5gemma-b-b-ul2/model.safetensors")
        .str();
}

std::string getTokenizerJsonPath()
{
    return (eacp::SA3Checkpoints::directory(eacp::SA3Checkpoints::smallMusic)
            / "t5gemma-b-b-ul2/tokenizer.json")
        .str();
}

std::string getConditionerWeightsPath()
{
    return (eacp::SA3Checkpoints::directory(eacp::SA3Checkpoints::smallMusic)
            / "model.safetensors")
        .str();
}

#ifndef SA3_TEXT_ENCODER_GOLDEN_DIR
#define SA3_TEXT_ENCODER_GOLDEN_DIR "."
#endif

bool shouldSkipFullModelTests()
{
    return SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                                 "t5gemma-b-b-ul2/tokenizer.json")
           || SA3Checkpoints::skipWithoutCheckpoint(
               SA3Checkpoints::smallMusic, "t5gemma-b-b-ul2/model.safetensors")
           || SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                                    "model.safetensors");
}

struct FullStackBatchComparison
{
    EncodedTokenBatch throughAllLayers;
    EncodedTokenBatch normalizedFinal;
    Vector<float> soloThroughAllLayers;
    Vector<float> soloNormalizedFinal;
};

void appendTensorFloats(Vector<float>& destination, const Tensor& tensor)
{
    auto values = tensor.toHostF32();

    for (auto value: values)
    {
        destination.add(value);
    }
}

FullStackBatchComparison
    runFullStackBatchAndSolo(const T5GemmaEncoder& encoder,
                             std::span<const Test::GoldenPrompt> prompts,
                             int count,
                             Device& device)
{
    auto packed = Test::packGoldenSequences({prompts, count});
    auto flatIdsSpan =
        std::span<const int> {packed.flatIds.data(), packed.flatIds.getSize()};
    auto validLengthsSpan = std::span<const int> {packed.validLengths.data(),
                                                  packed.validLengths.getSize()};
    auto batchInput = TokenBatch {.flatIds = flatIdsSpan,
                                  .validLengths = validLengthsSpan,
                                  .sequenceLength = packed.sequenceLength};

    auto throughLayers = std::optional<EncodedTokenBatch> {};
    auto finalNormalized = std::optional<EncodedTokenBatch> {};
    auto soloThroughTensors = Vector<Tensor> {};
    auto soloFinalTensors = Vector<Tensor> {};

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        throughLayers = encoder.encodeTokenBatchThroughLayer(
            pass, batchInput, T5GemmaEncoder::numLayers, device);
        finalNormalized = encoder.encodeTokenBatch(pass, batchInput, device);

        for (auto i = 0; i < count; ++i)
        {
            const auto& golden = prompts[static_cast<std::size_t>(i)];
            soloThroughTensors.add(encoder.encodeTokensThroughLayer(
                pass,
                {.ids = golden.input_ids, .validLength = golden.valid_length},
                T5GemmaEncoder::numLayers,
                device));
            soloFinalTensors.add(encoder.encodeTokens(
                pass, golden.input_ids, golden.valid_length, device));
        }
    }

    commands.commit();

    auto comparison =
        FullStackBatchComparison {.throughAllLayers = std::move(*throughLayers),
                                  .normalizedFinal = std::move(*finalNormalized),
                                  .soloThroughAllLayers = {},
                                  .soloNormalizedFinal = {}};

    for (auto i = 0; i < count; ++i)
    {
        appendTensorFloats(comparison.soloThroughAllLayers, soloThroughTensors[i]);
        appendTensorFloats(comparison.soloNormalizedFinal, soloFinalTensors[i]);
    }

    return comparison;
}

struct PromptBatchComparison
{
    PromptBatchEncoding batched;
    Vector<PromptEncoding> solos;
    Vector<float> concatenatedSolos;
};

PromptBatchComparison runPromptBatchAndSolo(const SA3TextEncoderModel& model,
                                            std::span<const std::string> prompts,
                                            Device& device)
{
    auto batched = std::optional<PromptBatchEncoding> {};
    auto solos = Vector<PromptEncoding> {};
    solos.reserve(static_cast<int>(prompts.size()));

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        batched = model.encodePrompts(pass, prompts, device);

        for (const auto& prompt: prompts)
        {
            solos.add(model.encodePrompt(pass, prompt, device));
        }
    }

    commands.commit();

    auto concatenated = Vector<float> {};

    for (const auto& solo: solos)
    {
        appendTensorFloats(concatenated, solo.embeddings);
    }

    return PromptBatchComparison {.batched = std::move(*batched),
                                  .solos = std::move(solos),
                                  .concatenatedSolos = std::move(concatenated)};
}
} // namespace

auto tFullEncoderMatchesGolden =
    test("SA3TextEncoder/Encoder/fullStackMatchesGoldenReference") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    if (SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                              "t5gemma-b-b-ul2/model.safetensors"))
    {
        return;
    }

    auto encoder = T5GemmaEncoder::load(getT5GemmaWeightsPath(), device);
    check(encoder.has_value());

    if (!encoder.has_value())
    {
        return;
    }

    auto goldenPath = std::string {SA3_TEXT_ENCODER_GOLDEN_DIR} + "/golden.json";
    auto goldenPrompts = Test::readGoldenPrompts(goldenPath);
    check(!goldenPrompts.empty());

    auto index = 0;

    for (const auto& golden: goldenPrompts)
    {
        const auto& ids = golden.input_ids;
        auto validLength = golden.valid_length;

        std::optional<Tensor> result;
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            result = encoder->encodeTokens(pass, ids, validLength, device);
        }

        commands.commit();

        auto actual = result->toHostF32();
        auto expected =
            Test::readBinaryFloats(std::string {SA3_TEXT_ENCODER_GOLDEN_DIR}
                                       + "/final_" + std::to_string(index) + ".bin",
                                   actual.size());

        auto worst = Test::calculateMaxAbsoluteDifference(actual, expected);
        check(worst < goldenFinalTolerance);

        ++index;
    }
};

auto tBatchedFullStackMatchesSolo =
    test("SA3TextEncoder/Encoder/batchedFullStackMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    if (SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                              "t5gemma-b-b-ul2/model.safetensors"))
    {
        return;
    }

    auto encoder = T5GemmaEncoder::load(getT5GemmaWeightsPath(), device);
    check(encoder.has_value());

    if (!encoder.has_value())
    {
        return;
    }

    auto goldenPath = std::string {SA3_TEXT_ENCODER_GOLDEN_DIR} + "/golden.json";
    auto goldenPrompts = Test::readGoldenPrompts(goldenPath);
    check(static_cast<int>(goldenPrompts.size()) >= batchedGoldenSequenceCount);

    auto comparison = runFullStackBatchAndSolo(
        *encoder, goldenPrompts, batchedGoldenSequenceCount, device);

    auto batchedThrough = comparison.throughAllLayers.hidden.toHostF32();
    auto soloThroughSpan =
        std::span<const float> {comparison.soloThroughAllLayers.data(),
                                comparison.soloThroughAllLayers.getSize()};
    check(batchedThrough.size() == soloThroughSpan.size());
    check(Test::calculateMaxAbsoluteDifference(batchedThrough, soloThroughSpan)
          == exactMatchTolerance);

    auto batchedFinal = comparison.normalizedFinal.hidden.toHostF32();
    auto soloFinalSpan =
        std::span<const float> {comparison.soloNormalizedFinal.data(),
                                comparison.soloNormalizedFinal.getSize()};
    check(batchedFinal.size() == soloFinalSpan.size());
    check(Test::calculateMaxAbsoluteDifference(batchedFinal, soloFinalSpan)
          == exactMatchTolerance);
};

auto tPaddingEmbeddingSubstitutesPaddedRows =
    test("SA3TextEncoder/Model/paddingEmbeddingSubstitutesPaddedRows") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    if (shouldSkipFullModelTests())
    {
        return;
    }

    auto model = SA3TextEncoderModel::load(getTokenizerJsonPath(),
                                           getT5GemmaWeightsPath(),
                                           getConditionerWeightsPath(),
                                           device);
    check(model.has_value());

    if (!model.has_value())
    {
        return;
    }

    std::optional<PromptEncoding> encoding;
    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        encoding = model->encodePrompt(pass, "hello", device);
    }

    commands.commit();

    check(encoding->validLength == singleTokenValidLength);

    constexpr auto hiddenWidth = T5GemmaEncoder::hiddenSize;
    auto hiddenWidthSize = static_cast<std::size_t>(hiddenWidth);
    auto host = encoding->embeddings.toHostF32();
    auto padding = Test::readBinaryFloats(std::string {SA3_TEXT_ENCODER_GOLDEN_DIR}
                                              + "/padding_embedding.bin",
                                          hiddenWidthSize);

    auto paddedRowOffset = firstPaddedRowIndex * hiddenWidthSize;
    auto paddedRow =
        std::span<const float> {host.data() + paddedRowOffset, hiddenWidthSize};
    auto worst = Test::calculateMaxAbsoluteDifference(paddedRow, padding);

    check(worst < paddingRowTolerance);
};

auto tBatchedEncodePromptsMatchesSolo =
    test("SA3TextEncoder/Model/batchedEncodePromptsMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    if (shouldSkipFullModelTests())
    {
        return;
    }

    auto model = SA3TextEncoderModel::load(getTokenizerJsonPath(),
                                           getT5GemmaWeightsPath(),
                                           getConditionerWeightsPath(),
                                           device);
    check(model.has_value());

    if (!model.has_value())
    {
        return;
    }

    {
        auto emptyCommands = device.makeCommandBuffer();
        auto emptyBatch = PromptBatchEncoding {};

        {
            auto pass = emptyCommands.beginCompute();
            emptyBatch = model->encodePrompts(pass, {}, device);
        }

        emptyCommands.commit();
        check(emptyBatch.validLengths.empty());
        check(emptyBatch.embeddings.rank() == 0);
        check(!emptyBatch.embeddings.range().isValid());
        check(!emptyBatch.validLengthsBuffer.has_value());
    }

    auto prompts = Vector<std::string> {
        "",
        "kick",
        "warm analog synth arpeggio with deep sub bass and crisp hi-hats at 124 bpm"};
    auto promptsSpan =
        std::span<const std::string> {prompts.data(), prompts.getSize()};
    auto comparison = runPromptBatchAndSolo(*model, promptsSpan, device);

    check(comparison.batched.validLengths.size() == prompts.size());

    for (auto i = 0; i < prompts.size(); ++i)
    {
        check(comparison.batched.validLengths[i] == comparison.solos[i].validLength);
    }

    constexpr auto expectedFloatsPerPrompt =
        SA3TextEncoderModel::maxLength * T5GemmaEncoder::hiddenSize;
    auto expectedTotalFloats =
        static_cast<std::size_t>(prompts.size() * expectedFloatsPerPrompt);

    auto batchedFloats = comparison.batched.embeddings.toHostF32();
    auto soloFloatsSpan = std::span<const float> {
        comparison.concatenatedSolos.data(), comparison.concatenatedSolos.getSize()};
    check(batchedFloats.size() == expectedTotalFloats);
    check(soloFloatsSpan.size() == expectedTotalFloats);
    check(Test::calculateMaxAbsoluteDifference(batchedFloats, soloFloatsSpan)
          == exactMatchTolerance);
};
