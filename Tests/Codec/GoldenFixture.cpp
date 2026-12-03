#include "GoldenFixture.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace eacp::SA3Codec::Test
{
std::string goldenDataPath(const std::string& fileName)
{
    return std::string {SA3_CODEC_GOLDEN_DIR} + "/" + fileName;
}

std::vector<float> loadGoldenFloats(const std::string& name, int expectedCount)
{
    auto path = goldenDataPath(name + ".bin");
    auto stream = std::ifstream {path, std::ios::binary};

    if (!stream)
        throw std::runtime_error("could not open golden fixture: " + path);

    auto values = std::vector<float>((std::size_t) expectedCount);
    stream.read(reinterpret_cast<char*>(values.data()),
                (std::streamsize) (values.size() * sizeof(float)));

    if (!stream)
        throw std::runtime_error("golden fixture shorter than expected: " + path);

    return values;
}

float maxAbsDifference(const std::vector<float>& a, const std::vector<float>& b)
{
    auto worst = 0.f;

    for (auto i = std::size_t {}; i < a.size(); ++i)
    {
        auto difference = std::abs(a[i] - b[i]);

        if (std::isnan(difference))
            return std::numeric_limits<float>::infinity();

        worst = std::max(worst, difference);
    }

    return worst;
}
} // namespace eacp::SA3Codec::Test
