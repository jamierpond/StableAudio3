#include "BpeTokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace eacp::SA3TextEncoder
{
namespace
{
constexpr auto padToken = "<pad>";
constexpr auto padTokenIdWhenVocabularyHasNone = 0;

int findPadTokenId(const Tamber::GenericRuntimeTokenizer::RuntimeTables& tables)
{
    auto padTokenId = Tamber::Vocab::findToken(padToken, tables.vocab());

    if (!padTokenId.has_value())
        return padTokenIdWhenVocabularyHasNone;

    return static_cast<int>(*padTokenId);
}
} // namespace

BpeTokenizer::BpeTokenizer(RuntimeTables tablesToUse, int padTokenIdToUse)
    : tables(std::move(tablesToUse))
    , padTokenId(padTokenIdToUse)
{
}

std::optional<BpeTokenizer> BpeTokenizer::load(const std::string& tokenizerJsonPath)
{
    try
    {
        auto tables =
            RuntimeTables::fromHuggingFaceTokenizerJsonFile(tokenizerJsonPath);
        auto padTokenId = findPadTokenId(tables);
        return BpeTokenizer {std::move(tables), padTokenId};
    }
    catch (const std::runtime_error&)
    {
        return std::nullopt;
    }
}

TokenizeResult BpeTokenizer::encode(const std::string& text, int maxLength) const
{
    auto tokenIds = Tamber::GenericRuntimeTokenizer::encode(text, tables);
    auto tokenCount = static_cast<int>(tokenIds.size());
    auto validLength = std::min(tokenCount, maxLength);

    auto result = TokenizeResult {};
    result.ids.assign(static_cast<std::size_t>(maxLength), padTokenId);
    result.validLength = validLength;

    for (auto i = std::size_t {0}; i < static_cast<std::size_t>(validLength); ++i)
        result.ids[i] = static_cast<int>(tokenIds[i]);

    return result;
}
} // namespace eacp::SA3TextEncoder
