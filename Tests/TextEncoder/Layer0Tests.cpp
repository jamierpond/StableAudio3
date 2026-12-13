#include "GoldenIO.h"

#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Files.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_checkpoints/Checkpoints.h>
#include <sa3_text_encoder/Encoder/T5GemmaEncoder.h>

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
constexpr auto firstLayerCount = 1;
constexpr auto batchedPromptCount = 2;
constexpr auto goldenLayer0Tolerance = 0.25f;
constexpr auto exactMatchTolerance = 0.f;

std::string getT5GemmaWeightsPath()
{
    return (eacp::SA3Checkpoints::directory(eacp::SA3Checkpoints::smallMusic)
            / "t5gemma-b-b-ul2/model.safetensors")
        .str();
}

#ifndef SA3_TEXT_ENCODER_GOLDEN_DIR
#define SA3_TEXT_ENCODER_GOLDEN_DIR "."
#endif

Tensor runSoloLayer0Encoding(const T5GemmaEncoder& encoder,
                             const Test::GoldenPrompt& golden,
                             Device& device)
{
    auto result = std::optional<Tensor> {};
    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        result = encoder.encodeTokensThroughLayer(
            pass,
            {.ids = golden.input_ids, .validLength = golden.valid_length},
            firstLayerCount,
            device);
    }

    commands.commit();
    return std::move(*result);
}

EncodedTokenBatch
    runBatchedLayer0Encoding(const T5GemmaEncoder& encoder,
                             const Test::PackedGoldenTokenBatch& packed,
                             Device& device)
{
    auto result = std::optional<EncodedTokenBatch> {};
    auto commands = device.makeCommandBuffer();
    auto flatIdsSpan =
        std::span<const int> {packed.flatIds.data(), packed.flatIds.getSize()};
    auto validLengthsSpan = std::span<const int> {packed.validLengths.data(),
                                                  packed.validLengths.getSize()};

    {
        auto pass = commands.beginCompute();
        result = encoder.encodeTokenBatchThroughLayer(
            pass,
            {.flatIds = flatIdsSpan,
             .validLengths = validLengthsSpan,
             .sequenceLength = packed.sequenceLength},
            firstLayerCount,
            device);
    }

    commands.commit();
    return std::move(*result);
}

Vector<float> collectSoloLayer0Outputs(const T5GemmaEncoder& encoder,
                                       std::span<const Test::GoldenPrompt> prompts,
                                       int count,
                                       Device& device)
{
    auto combined = Vector<float> {};

    for (auto i = 0; i < count; ++i)
    {
        const auto& golden = prompts[static_cast<std::size_t>(i)];
        auto soloTensor = runSoloLayer0Encoding(encoder, golden, device);
        auto hostValues = soloTensor.toHostF32();

        for (auto value: hostValues)
        {
            combined.add(value);
        }
    }

    return combined;
}
} // namespace

auto tLayer0MatchesGolden =
    test("SA3TextEncoder/Encoder/layer0MatchesGoldenReference") = []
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
        auto result = runSoloLayer0Encoding(*encoder, golden, device);
        auto actual = result.toHostF32();
        auto expected =
            Test::readBinaryFloats(std::string {SA3_TEXT_ENCODER_GOLDEN_DIR}
                                       + "/layer0_" + std::to_string(index) + ".bin",
                                   actual.size());

        auto worst = Test::calculateMaxAbsoluteDifference(actual, expected);
        check(worst < goldenLayer0Tolerance);

        ++index;
    }
};

auto tBatchedLayer0MatchesSolo =
    test("SA3TextEncoder/Encoder/batchedLayer0MatchesSoloBitExact") = []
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
    check(static_cast<int>(goldenPrompts.size()) >= batchedPromptCount);

    auto packed = Test::packGoldenSequences({goldenPrompts, batchedPromptCount});
    auto batched = runBatchedLayer0Encoding(*encoder, packed, device);
    auto expected = collectSoloLayer0Outputs(
        *encoder, goldenPrompts, batchedPromptCount, device);

    auto actual = batched.hidden.toHostF32();
    auto expectedSpan = std::span<const float> {expected.data(), expected.getSize()};
    check(actual.size() == expectedSpan.size());
    check(Test::calculateMaxAbsoluteDifference(actual, expectedSpan)
          == exactMatchTolerance);
};
