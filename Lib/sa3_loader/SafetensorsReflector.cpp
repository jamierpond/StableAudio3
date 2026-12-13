#include "SafetensorsReflector.h"

#include <algorithm>
#include <stdexcept>

namespace eacp::SA3Loader
{
namespace
{
std::string appendSegment(const std::string& path, std::string_view segment)
{
    if (path.empty())
        return std::string {segment};

    return path + "." + std::string {segment};
}

std::string getChildPrefix(const std::string& path)
{
    if (path.empty())
        return {};

    return path + ".";
}

bool hasTensorsBelow(const ML::SafetensorsFile& file, const std::string& path)
{
    auto prefix = getChildPrefix(path);
    const auto& tensors = file.tensors();
    auto first = tensors.lower_bound(prefix);
    return first != tensors.end() && first->first.starts_with(prefix);
}

bool hasTensorAtOrBelow(const ML::SafetensorsFile& file, const std::string& path)
{
    return file.find(path) != nullptr || hasTensorsBelow(file, path);
}

[[noreturn]] void throwBecauseSavingIsUnsupported()
{
    throw std::logic_error(
        "SafetensorsReflector only loads: saving to a safetensors checkpoint is "
        "not supported");
}

SafetensorsReflector& getSafetensorsReflector(Miro::Reflector& reflector)
{
    auto safetensorsReflector = dynamic_cast<SafetensorsReflector*>(&reflector);

    if (safetensorsReflector == nullptr)
        throw std::invalid_argument(
            "An ML::Tensor field can only be loaded by a SafetensorsReflector");

    return *safetensorsReflector;
}
} // namespace

SafetensorsReflector::SafetensorsReflector(const ML::SafetensorsFile& fileToUse,
                                           GPU::Device& deviceToUse,
                                           std::string tensorPathToUse,
                                           Miro::Options optionsToUse)
    : Reflector(std::move(optionsToUse))
    , file(fileToUse)
    , device(deviceToUse)
    , tensorPath(std::move(tensorPathToUse))
{
    if (isSaving())
        throwBecauseSavingIsUnsupported();

    if (shape() == Miro::Shape::Array && hasTensorAtPath())
        hostValuesOfTensorArray = file.readF32(tensorPath);
}

SafetensorsReflector::~SafetensorsReflector() = default;

void SafetensorsReflector::visit(Miro::PrimitiveRef ref)
{
    auto target = std::get_if<double*>(&ref.data);

    if (target == nullptr)
        throw std::invalid_argument("A safetensors checkpoint holds only "
                                    "floating-point values, and "
                                    + tensorPath + " was reflected as another type");

    if (elementValue.has_value())
        **target = *elementValue;
    else
        **target = file.loadScalar(tensorPath);
}

void SafetensorsReflector::writeNull()
{
    throwBecauseSavingIsUnsupported();
}

Miro::ValueKind SafetensorsReflector::kind() const
{
    if (elementValue.has_value())
        return Miro::ValueKind::Number;

    auto hasTensor = hasTensorAtPath();

    if (!hasTensor && !hasTensorsBelowPath())
        return Miro::ValueKind::Absent;

    if (shape() == Miro::Shape::Array)
        return Miro::ValueKind::Array;

    if (hasTensor)
        return Miro::ValueKind::Number;

    return Miro::ValueKind::Object;
}

Miro::Reflector& SafetensorsReflector::atKey(std::string_view key,
                                             Miro::Options childOptions)
{
    return spawnChild(appendSegment(tensorPath, key), childOptions, std::nullopt);
}

Miro::Reflector& SafetensorsReflector::atIndex(std::size_t index,
                                               Miro::Options childOptions)
{
    auto childPath = appendSegment(tensorPath, std::to_string(index));

    if (index < hostValuesOfTensorArray.size())
        return spawnChild(
            std::move(childPath), childOptions, hostValuesOfTensorArray[index]);

    return spawnChild(std::move(childPath), childOptions, std::nullopt);
}

std::size_t SafetensorsReflector::arraySize() const
{
    if (hasTensorAtPath())
        return hostValuesOfTensorArray.size();

    auto count = std::size_t {};

    while (
        hasTensorAtOrBelow(file, appendSegment(tensorPath, std::to_string(count))))
        ++count;

    return count;
}

Miro::Vector<std::string> SafetensorsReflector::mapKeys() const
{
    auto keys = Miro::Vector<std::string> {};
    auto prefix = getChildPrefix(tensorPath);
    const auto& tensors = file.tensors();

    for (auto it = tensors.lower_bound(prefix);
         it != tensors.end() && it->first.starts_with(prefix);
         ++it)
    {
        auto rest = std::string_view {it->first}.substr(prefix.size());
        auto segment = std::string {rest.substr(0, rest.find('.'))};

        if (std::find(keys.begin(), keys.end(), segment) == keys.end())
            keys.add(std::move(segment));
    }

    return keys;
}

ML::Tensor SafetensorsReflector::loadTensor() const
{
    return file.loadF32(tensorPath, device);
}

bool SafetensorsReflector::hasTensorAtPath() const
{
    return file.find(tensorPath) != nullptr;
}

bool SafetensorsReflector::hasTensorsBelowPath() const
{
    return hasTensorsBelow(file, tensorPath);
}

Miro::Reflector&
    SafetensorsReflector::spawnChild(std::string childPath,
                                     Miro::Options childOptions,
                                     std::optional<float> childElementValue)
{
    currentChild.reset();
    currentChild =
        new SafetensorsReflector(file, device, std::move(childPath), childOptions);
    currentChild->elementValue = childElementValue;
    return *currentChild;
}

} // namespace eacp::SA3Loader

namespace eacp::ML
{
void reflectValue(Miro::Reflector& reflector, Tensor& tensor)
{
    tensor = SA3Loader::getSafetensorsReflector(reflector).loadTensor();
}

} // namespace eacp::ML
