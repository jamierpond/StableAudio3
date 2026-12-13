#pragma once

#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Files.h>

#include <Miro/Reflect.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace eacp::SA3TextEncoder::Test
{
struct BinaryFloatReadSpec
{
    std::string path;
    std::size_t count = 0;
};

inline std::vector<float> readBinaryFloats(const BinaryFloatReadSpec& spec)
{
    auto file = std::ifstream {spec.path, std::ios::binary};
    auto values = std::vector<float>(spec.count);

    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(spec.count * sizeof(float)));

    return values;
}

inline std::vector<float> readBinaryFloats(const std::string& path,
                                           std::size_t count)
{
    return readBinaryFloats({.path = path, .count = count});
}

struct GoldenPrompt
{
    std::string prompt;
    std::vector<int> input_ids;
    int valid_length = 0;

    MIRO_REFLECT(prompt, input_ids, valid_length)
};

inline std::vector<GoldenPrompt> readGoldenPrompts(const std::string& path)
{
    return Miro::createFromJSONString<std::vector<GoldenPrompt>>(
        Files::readFile(FilePath {path}));
}

inline float calculateMaxAbsoluteDifference(std::span<const float> actual,
                                            std::span<const float> expected)
{
    auto worst = 0.f;

    for (auto i = std::size_t {0}; i < actual.size(); ++i)
    {
        worst = std::max(worst, std::abs(actual[i] - expected[i]));
    }

    return worst;
}

struct PackedGoldenTokenBatch
{
    Vector<int> flatIds;
    Vector<int> validLengths;
    int sequenceLength = 0;
};

struct GoldenBatchRequest
{
    std::span<const GoldenPrompt> prompts;
    int count = 0;
};

inline PackedGoldenTokenBatch packGoldenSequences(GoldenBatchRequest request)
{
    auto sequenceLength = static_cast<int>(request.prompts.front().input_ids.size());
    auto packed = PackedGoldenTokenBatch {};
    packed.sequenceLength = sequenceLength;
    packed.flatIds.reserve(request.count * sequenceLength);
    packed.validLengths.reserve(request.count);

    for (auto i = 0; i < request.count; ++i)
    {
        const auto& golden = request.prompts[static_cast<std::size_t>(i)];

        for (auto tokenId: golden.input_ids)
        {
            packed.flatIds.add(tokenId);
        }

        packed.validLengths.add(golden.valid_length);
    }

    return packed;
}
} // namespace eacp::SA3TextEncoder::Test
