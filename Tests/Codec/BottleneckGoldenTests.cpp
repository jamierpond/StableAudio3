#include "GoldenFixture.h"

#include <eacp/Core/Utils/FilePath.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Loader/SafetensorsFile.h>
#include <sa3_codec/SA3Codec.h>
#include <sa3_codec/SoftNormBottleneck.h>

#include <NanoTest/NanoTest.h>
#include <Tests/SkipWithoutCheckpoint.h>

#include <optional>
#include <sa3_checkpoints/Checkpoints.h>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;
using namespace eacp::SA3Codec;
using namespace eacp::SA3Codec::Test;

namespace
{
constexpr auto latentFrames = 8;
constexpr auto latentDim = 256;

Tensor runBottleneck(Device& device,
                     const std::vector<float>& input,
                     const SoftNormBottleneckWeights& weights,
                     bool encode)
{
    auto inputTensor =
        Tensor::fromHostF32(input.data(), {latentFrames, latentDim}, device);
    auto result = std::optional<Tensor> {};

    auto commands = device.makeCommandBuffer();
    {
        auto pass = commands.beginCompute();
        result = encode
                     ? softNormBottleneckEncode(pass, inputTensor, weights, device)
                     : softNormBottleneckDecode(pass, inputTensor, weights, device);
    }
    commands.commit();

    return std::move(*result);
}
} // namespace

auto tSoftNormBottleneckEncodeMatchesPython =
    test("SA3Codec/softNormBottleneckEncodeMatchesPythonReference") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
        return;

    if (SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                              "model.safetensors"))
        return;

    auto file = SafetensorsFile::open(
        SA3Checkpoints::directory(SA3Checkpoints::smallMusic) / "model.safetensors");
    check(file.has_value());

    if (!file.has_value())
        return;

    auto codec = SameCodec::loadFromSafetensors(
        *file, CodecConfig::sameS(), "pretransform.model", device);

    auto encoderProjected =
        loadGoldenFloats("encoder_projected", latentFrames * latentDim);
    auto latent =
        runBottleneck(device, encoderProjected, codec.decoder.bottleneck, true);

    auto expected = loadGoldenFloats("latent", latentFrames * latentDim);

    check(maxAbsDifference(latent.toHostF32(), expected) < 1.0e-4f);
};

auto tSoftNormBottleneckDecodeMatchesPython =
    test("SA3Codec/softNormBottleneckDecodeMatchesPythonReference") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
        return;

    if (SA3Checkpoints::skipWithoutCheckpoint(SA3Checkpoints::smallMusic,
                                              "model.safetensors"))
        return;

    auto file = SafetensorsFile::open(
        SA3Checkpoints::directory(SA3Checkpoints::smallMusic) / "model.safetensors");
    check(file.has_value());

    if (!file.has_value())
        return;

    auto codec = SameCodec::loadFromSafetensors(
        *file, CodecConfig::sameS(), "pretransform.model", device);

    auto latentGolden = loadGoldenFloats("latent", latentFrames * latentDim);
    auto decoded =
        runBottleneck(device, latentGolden, codec.decoder.bottleneck, false);

    auto expected = loadGoldenFloats("bottleneck_decoded", latentFrames * latentDim);

    auto toleranceAboveNonReproducibleInferenceNoiseRegularization = 1.0e-3f;
    check(maxAbsDifference(decoded.toHostF32(), expected)
          < toleranceAboveNonReproducibleInferenceNoiseRegularization);
};
