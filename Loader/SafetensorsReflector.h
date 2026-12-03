#pragma once

#include <eacp/ML/Loader/SafetensorsFile.h>
#include <eacp/ML/Tensor/Tensor.h>

#include <Miro/Reflect.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace eacp::SA3Loader
{
// A Miro reflector that loads a weights struct from a safetensors checkpoint.
//
// A checkpoint is a flat map of dotted tensor names, the way PyTorch names a
// module's parameters. ref["key"] appends ".key" to the name and ref[i]
// appends ".i", so a std::vector of layer structs reads layers.0, layers.1 and
// on for as many consecutive indices as the file has, and a key with dots in it
// ("self_attn.to_qkv.weight") reaches that tensor directly. An ML::Tensor field
// is loaded with SafetensorsFile::loadF32 on the device, a float with
// loadScalar, and a std::vector<float> with the tensor's values on the host.
// A field whose tensor is missing fails the same way those calls do.
//
// Loading only: nothing writes a checkpoint, so a SafetensorsReflector made in
// Miro::Mode::Save throws std::logic_error on construction.
class SafetensorsReflector final : public Miro::Reflector
{
public:
    SafetensorsReflector(const ML::SafetensorsFile& fileToUse,
                         GPU::Device& deviceToUse,
                         std::string tensorPathToUse,
                         Miro::Options optionsToUse);
    ~SafetensorsReflector() override;

    void visit(Miro::PrimitiveRef ref) override;
    void writeNull() override;
    Miro::ValueKind kind() const override;

    Reflector& atKey(std::string_view key, Miro::Options childOptions) override;
    Reflector& atIndex(std::size_t index, Miro::Options childOptions) override;

    std::size_t arraySize() const override;
    Miro::Vector<std::string> mapKeys() const override;

    ML::Tensor loadTensor() const;

private:
    bool hasTensorAtPath() const;
    bool hasTensorsBelowPath() const;
    Reflector& spawnChild(std::string childPath,
                          Miro::Options childOptions,
                          std::optional<float> childElementValue);

    const ML::SafetensorsFile& file;
    GPU::Device& device;
    std::string tensorPath;
    std::optional<float> elementValue;
    std::vector<float> hostValuesOfTensorArray;
    Miro::OwningPointer<SafetensorsReflector> currentChild;
};

template <typename T>
void fromSafetensors(T& value,
                     const ML::SafetensorsFile& file,
                     GPU::Device& device = GPU::Device::shared(),
                     std::string prefix = {})
{
    using Miro::Detail::reflectValue;

    auto reflector =
        SafetensorsReflector {file,
                              device,
                              std::move(prefix),
                              Miro::Detail::topLevelOptions<T>(Miro::Mode::Load)};

    reflectValue(reflector, value);
}

template <typename T>
T createFromSafetensors(const ML::SafetensorsFile& file,
                        GPU::Device& device = GPU::Device::shared(),
                        std::string prefix = {})
{
    auto value = T {};
    fromSafetensors(value, file, device, std::move(prefix));
    return value;
}
} // namespace eacp::SA3Loader

namespace eacp::ML
{
void reflectValue(Miro::Reflector& reflector, Tensor& tensor);
} // namespace eacp::ML
