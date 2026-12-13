#include <NanoTest/NanoTest.h>

#include <eacp/GPU/Device/Device.h>
#include <sa3_loader/SafetensorsReflector.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nano;
using namespace eacp;
using namespace eacp::ML;
using namespace eacp::SA3Loader;

namespace
{
struct TensorToWrite
{
    std::string name;
    std::vector<int> shape;
    std::vector<float> values;
};

struct HeaderEntryToWrite
{
    std::string dtype = "F32";
    std::vector<int> shape;
    std::vector<std::int64_t> data_offsets;

    MIRO_REFLECT(dtype, shape, data_offsets)
};

std::filesystem::path writeCheckpoint(const std::string& name,
                                      const std::vector<TensorToWrite>& tensors)
{
    auto header = std::map<std::string, HeaderEntryToWrite> {};
    auto offset = std::int64_t {};

    for (const auto& tensor: tensors)
    {
        auto byteCount =
            static_cast<std::int64_t>(tensor.values.size() * sizeof(float));
        header[tensor.name] = {.shape = tensor.shape,
                               .data_offsets = {offset, offset + byteCount}};
        offset += byteCount;
    }

    auto headerText = Miro::toJSONString(header);
    auto headerLength = static_cast<std::uint64_t>(headerText.size());

    auto path = std::filesystem::temp_directory_path()
                / ("eacp-ml-safetensors-reflector-" + name + ".safetensors");
    auto file = std::ofstream {path, std::ios::binary};

    file.write(reinterpret_cast<const char*>(&headerLength), sizeof(headerLength));
    file.write(headerText.data(), static_cast<std::streamsize>(headerText.size()));

    for (const auto& tensor: tensors)
        file.write(
            reinterpret_cast<const char*>(tensor.values.data()),
            static_cast<std::streamsize>(tensor.values.size() * sizeof(float)));

    return path;
}

struct HostLayerWeights
{
    std::vector<float> bias;
    float scale = 0.f;

    MIRO_REFLECT(bias, scale)
};

struct HostModelWeights
{
    float temperature = 0.f;
    std::vector<HostLayerWeights> layers;
    std::optional<HostLayerWeights> missingLayer;
    std::map<std::string, float> gains;

    void reflect(Miro::Reflector& ref)
    {
        ref["temperature"](temperature);
        ref["layers"](layers);
        ref["missing"](missingLayer);
        ref["gains"](gains);
    }
};

std::vector<TensorToWrite> getHostCheckpointTensors()
{
    return {{"model.temperature", {1}, {0.25f}},
            {"model.layers.0.bias", {3}, {1.f, 2.f, 3.f}},
            {"model.layers.0.scale", {1}, {10.f}},
            {"model.layers.1.bias", {2}, {4.f, 5.f}},
            {"model.layers.1.scale", {1}, {20.f}},
            {"model.layers.3.scale", {1}, {99.f}},
            {"model.gains.left", {1}, {0.5f}},
            {"model.gains.right", {1}, {1.5f}}};
}

struct NormWeights
{
    Tensor gamma;
    float alpha = 0.f;

    MIRO_REFLECT(gamma, alpha)
};

struct BlockWeights
{
    NormWeights preNorm;
    Tensor qkvWeight;

    void reflect(Miro::Reflector& ref)
    {
        ref["pre_norm"](preNorm);
        ref["self_attn.to_qkv.weight"](qkvWeight);
    }
};

struct DeviceModelWeights
{
    std::vector<BlockWeights> blocks;

    void reflect(Miro::Reflector& ref) { ref["transformers"](blocks); }
};
} // namespace

auto tSafetensorsReflectorLoadsHostValuesByPath =
    test("SA3Loader/loadsScalarsVectorsAndLayersByPath") = []
{
    auto path = writeCheckpoint("host", getHostCheckpointTensors());
    auto file = SafetensorsFile::open(path.string());
    check(file.has_value());

    auto weights = createFromSafetensors<HostModelWeights>(
        *file, GPU::Device::shared(), "model");

    check(weights.temperature == 0.25f);
    check(weights.layers.size() == 2);
    check(weights.layers[0].bias == std::vector<float> {1.f, 2.f, 3.f});
    check(weights.layers[0].scale == 10.f);
    check(weights.layers[1].bias == std::vector<float> {4.f, 5.f});
    check(weights.layers[1].scale == 20.f);
    check(!weights.missingLayer.has_value());
    check(weights.gains.size() == 2);
    check(weights.gains["left"] == 0.5f);
    check(weights.gains["right"] == 1.5f);

    std::filesystem::remove(path);
};

auto tSafetensorsReflectorLoadsNestedTensors =
    test("SA3Loader/loadsNestedTensorsByDottedNames") = []
{
    auto& device = GPU::Device::shared();

    if (!device.isValid())
        return;

    auto path =
        writeCheckpoint("device",
                        {{"model.transformers.0.pre_norm.gamma", {2}, {1.f, 2.f}},
                         {"model.transformers.0.pre_norm.alpha", {1}, {4.f}},
                         {"model.transformers.0.self_attn.to_qkv.weight",
                          {2, 2},
                          {1.f, 2.f, 3.f, 4.f}},
                         {"model.transformers.1.pre_norm.gamma", {2}, {5.f, 6.f}},
                         {"model.transformers.1.pre_norm.alpha", {1}, {8.f}},
                         {"model.transformers.1.self_attn.to_qkv.weight",
                          {2, 2},
                          {5.f, 6.f, 7.f, 8.f}}});
    auto file = SafetensorsFile::open(path.string());
    check(file.has_value());

    auto weights = createFromSafetensors<DeviceModelWeights>(*file, device, "model");

    check(weights.blocks.size() == 2);
    check(weights.blocks[0].preNorm.gamma.toHostF32()
          == std::vector<float> {1.f, 2.f});
    check(weights.blocks[0].preNorm.alpha == 4.f);
    check(weights.blocks[0].qkvWeight.shape() == std::vector<int> {2, 2});
    check(weights.blocks[0].qkvWeight.toHostF32()
          == std::vector<float> {1.f, 2.f, 3.f, 4.f});
    check(weights.blocks[1].preNorm.gamma.toHostF32()
          == std::vector<float> {5.f, 6.f});
    check(weights.blocks[1].preNorm.alpha == 8.f);
    check(weights.blocks[1].qkvWeight.toHostF32()
          == std::vector<float> {5.f, 6.f, 7.f, 8.f});

    std::filesystem::remove(path);
};

auto tSafetensorsReflectorRefusesToSave = test("SA3Loader/refusesToSave") = []
{
    auto path = writeCheckpoint("save", getHostCheckpointTensors());
    auto file = SafetensorsFile::open(path.string());
    check(file.has_value());

    auto threw = false;

    try
    {
        auto saving = SafetensorsReflector {
            *file, GPU::Device::shared(), "model", {.mode = Miro::Mode::Save}};
    }
    catch (const std::logic_error&)
    {
        threw = true;
    }

    check(threw);

    std::filesystem::remove(path);
};
