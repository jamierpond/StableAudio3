#include "GoldenIO.h"

#include <sa3_text_encoder/Tokenizer/BpeTokenizer.h>
#include <sa3_checkpoints/Checkpoints.h>

#include <NanoTest/NanoTest.h>
#include <Tests/SkipWithoutCheckpoint.h>

using namespace nano;
using namespace eacp;
using namespace eacp::SA3TextEncoder;

namespace
{
std::string tokenizerJsonPath()
{
    return (eacp::SA3Checkpoints::directory(eacp::SA3Checkpoints::smallMusic)
            / "t5gemma-b-b-ul2/tokenizer.json")
        .str();
}

#ifndef SA3_TEXT_ENCODER_GOLDEN_DIR
#define SA3_TEXT_ENCODER_GOLDEN_DIR "."
#endif
} // namespace

auto tTokenizerMatchesRealTokenizerOnGoldenPrompts =
    test("SA3TextEncoder/Tokenizer/matchesRealTokenizerOnGoldenPrompts") = []
{
    if (SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                              "t5gemma-b-b-ul2/tokenizer.json"))
        return;

    auto tokenizer = BpeTokenizer::load(tokenizerJsonPath());
    check(tokenizer.has_value());

    if (!tokenizer.has_value())
        return;

    auto goldenPath = std::string {SA3_TEXT_ENCODER_GOLDEN_DIR} + "/golden.json";
    auto goldenPrompts = Test::readGoldenPrompts(goldenPath);
    check(!goldenPrompts.empty());

    for (const auto& golden: goldenPrompts)
    {
        const auto& expectedIds = golden.input_ids;
        auto result = tokenizer->encode(golden.prompt, (int) expectedIds.size());

        check(result.validLength == golden.valid_length);

        for (auto i = std::size_t {0}; i < expectedIds.size(); ++i)
            check(result.ids[i] == expectedIds[i]);
    }
};
