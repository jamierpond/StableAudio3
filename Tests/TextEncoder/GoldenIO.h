#pragma once

#include <eacp/Core/Utils/Files.h>

#include <Miro/Reflect.h>

#include <fstream>
#include <string>
#include <vector>

namespace eacp::SA3TextEncoder::Test
{
inline std::vector<float> readBinaryFloats(const std::string& path,
                                           std::size_t count)
{
    auto file = std::ifstream {path, std::ios::binary};
    auto values = std::vector<float>(count);

    file.read(reinterpret_cast<char*>(values.data()),
              (std::streamsize) (count * sizeof(float)));

    return values;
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
} // namespace eacp::SA3TextEncoder::Test
