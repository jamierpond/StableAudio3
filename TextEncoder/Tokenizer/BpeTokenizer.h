#pragma once

#include <Tamber/Tokenizer/GenericRuntimeTokenizer.h>

#include <optional>
#include <string>
#include <vector>

namespace eacp::SA3TextEncoder
{
struct TokenizeResult
{
    std::vector<int> ids;
    int validLength = 0;
};

class BpeTokenizer
{
public:
    static std::optional<BpeTokenizer> load(const std::string& tokenizerJsonPath);

    TokenizeResult encode(const std::string& text, int maxLength) const;

private:
    using RuntimeTables = Tamber::GenericRuntimeTokenizer::RuntimeTables;

    BpeTokenizer(RuntimeTables tablesToUse, int padTokenIdToUse);

    RuntimeTables tables;
    int padTokenId;
};
} // namespace eacp::SA3TextEncoder
