#include <eacp/Core/Utils/Files.h>
#include <eacp/GPU/Device/Device.h>
#include <sa3_ml/Loader/SafetensorsFile.h>
#include <ea_data_structures/Structures/Vector.h>
#include <sa3_codec/SA3Codec.h>
#include <sa3_codec/WavFile.h>
#include <sa3_checkpoints/Checkpoints.h>

#include <Miro/Reflect.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto codecSampleRate = 44100;
constexpr auto codecDownsamplingRatio = 4096;
constexpr auto stereoChannelCount = 2;
constexpr auto expectedLatentRank = 2;
constexpr auto defaultInterpolationMix = 0.5;
constexpr auto fullInterpolationWeight = 1.0;
constexpr auto shortestDecimalBufferSize = std::size_t {32};

const auto& codecRepo = SA3Checkpoints::sameL;

struct LatentFile
{
    std::string codec;
    std::string revision;
    int sampleRate = 0;
    int channels = 0;
    int sampleCount = 0;
    EA::Vector<int> shape;
    EA::Vector<EA::Vector<double>> latent;

    MIRO_REFLECT_MEMBERS(codec,
                         "codec",
                         revision,
                         "revision",
                         sampleRate,
                         "sampleRate",
                         channels,
                         "channels",
                         sampleCount,
                         "sampleCount",
                         shape,
                         "shape",
                         latent,
                         "latent");
};

struct Options
{
    std::string command;
    std::string input;
    std::string other;
    double interpolationMix = defaultInterpolationMix;
    std::string output;
};

using FlagSetter = void (*)(Options& options, const std::string& value);

struct Flag
{
    std::string_view name;
    FlagSetter applyValue;
};

constexpr auto flags = std::to_array<Flag>({
    {"-o",
     [](Options& options, const std::string& value) { options.output = value; }},
    {"--output",
     [](Options& options, const std::string& value) { options.output = value; }},
    {"-t",
     [](Options& options, const std::string& value)
     { options.interpolationMix = std::atof(value.c_str()); }},
    {"--t",
     [](Options& options, const std::string& value)
     { options.interpolationMix = std::atof(value.c_str()); }},
});

constexpr auto knownCommands =
    std::to_array<std::string_view>({"encode", "decode", "interp"});

void printUsage()
{
    std::fprintf(stderr,
                 "Usage:\n"
                 "  sa3-codec encode <in.wav> -o <out.json>\n"
                 "  sa3-codec decode <in.json> -o <out.wav>\n"
                 "  sa3-codec interp <a.json> <b.json> [-t 0.5] -o <out.json>\n");
}

std::optional<Flag> findFlag(std::string_view name)
{
    for (const auto& flag: flags)
    {
        if (flag.name == name)
            return flag;
    }

    return std::nullopt;
}

void appendPositionalArgument(Options& options, std::string_view argument)
{
    if (options.command.empty())
        options.command = std::string {argument};
    else if (options.input.empty())
        options.input = std::string {argument};
    else if (options.other.empty())
        options.other = std::string {argument};
}

Options parseCommandLineOptions(int argc, char** argv)
{
    auto options = Options {};

    for (auto index = 1; index < argc; ++index)
    {
        const auto flag = findFlag(argv[index]);

        if (!flag)
        {
            appendPositionalArgument(options, argv[index]);
            continue;
        }

        if (index + 1 < argc)
            flag->applyValue(options, argv[++index]);
    }

    return options;
}

bool isKnownCommand(const Options& options)
{
    return std::ranges::find(knownCommands, options.command) != knownCommands.end();
}

bool hasValidCommandLineOptions(const Options& options)
{
    if (!isKnownCommand(options))
        return false;

    if (options.input.empty() || options.output.empty())
        return false;

    if (options.command == "interp")
        return !options.other.empty();

    return true;
}

// Nine digits print the shortest decimal that reads back as the same float.
double roundFloatToShortestDecimal(float value)
{
    char text[shortestDecimalBufferSize];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return std::strtod(text, nullptr);
}

SafetensorsFile openCodecCheckpoint()
{
    const auto path = SA3Checkpoints::fetch(codecRepo, "model.safetensors");
    auto file = SafetensorsFile::open(path);

    if (!file.has_value())
        throw std::runtime_error("Could not open " + path.str());

    return std::move(*file);
}

void writeLatentFile(const FilePath& path, const LatentFile& latentFile)
{
    const auto jsonText = Miro::toJSONString(latentFile);
    const auto bytePointer = reinterpret_cast<const std::uint8_t*>(jsonText.data());
    const auto byteCount = static_cast<int>(jsonText.size());
    Files::writeFile(path, Span<const std::uint8_t> {bytePointer, byteCount});
}

bool hasExpectedLatentShape(const LatentFile& latentFile)
{
    const auto latentChannels = SA3Codec::CodecConfig::sameL().channels;

    if (latentFile.shape.size() != expectedLatentRank)
        return false;

    if (latentFile.shape[0] == 0 || latentFile.shape[1] != latentChannels)
        return false;

    return latentFile.shape[0] == latentFile.latent.size();
}

bool hasExpectedFrameWidths(const LatentFile& latentFile)
{
    const auto latentChannels = SA3Codec::CodecConfig::sameL().channels;

    for (const auto& frame: latentFile.latent)
    {
        if (frame.size() != latentChannels)
            return false;
    }

    return true;
}

void validateLatentFile(const LatentFile& latentFile, const FilePath& path)
{
    if (latentFile.codec != codecRepo.id)
    {
        throw std::runtime_error(path.str() + " is for codec '" + latentFile.codec
                                 + "', not " + codecRepo.id);
    }

    if (latentFile.sampleRate != codecSampleRate
        || latentFile.channels != stereoChannelCount)
    {
        throw std::runtime_error(path.str() + " is not 44100 Hz stereo");
    }

    const auto latentChannels = SA3Codec::CodecConfig::sameL().channels;

    if (!hasExpectedLatentShape(latentFile))
    {
        throw std::runtime_error(path.str() + " has a bad shape; expected {frames, "
                                 + std::to_string(latentChannels) + "}");
    }

    if (!hasExpectedFrameWidths(latentFile))
    {
        throw std::runtime_error(path.str() + " has a latent frame that is not "
                                 + std::to_string(latentChannels) + " wide");
    }
}

LatentFile readLatentFile(const FilePath& path)
{
    auto result = LatentFile {};

    // Miro::fromJSON swallows parse errors; Json::parse throws on malformed JSON.
    Miro::fromJSON(result, Miro::Json::parse(Files::readFile(path)));
    validateLatentFile(result, path);
    return result;
}

SA3Codec::WavFileContents readAndValidateCodecWavInput(const Options& options)
{
    auto wav = SA3Codec::readWavFile(options.input);

    if (wav.sampleRate != codecSampleRate)
    {
        throw std::runtime_error(
            options.input + " is " + std::to_string(wav.sampleRate)
            + " Hz; the codec takes " + std::to_string(codecSampleRate)
            + " Hz. Resample it first.");
    }

    if (wav.waveform.left.empty())
        throw std::runtime_error(options.input + " has no samples");

    return wav;
}

void padWaveformToWholeLatentFrames(SA3Codec::StereoWaveform& waveform)
{
    const auto sampleCount = static_cast<int>(waveform.left.size());
    const auto frameCount =
        (sampleCount + codecDownsamplingRatio - 1) / codecDownsamplingRatio;
    const auto paddedSampleCount =
        static_cast<std::size_t>(frameCount * codecDownsamplingRatio);
    waveform.left.resize(paddedSampleCount, 0.f);
    waveform.right.resize(paddedSampleCount, 0.f);
}

EA::Vector<EA::Vector<double>> formatLatentTensorRows(const Tensor& latent)
{
    const auto hostValues = latent.toHostF32();
    const auto rowCount = latent.rows();
    const auto columnCount = latent.cols();

    auto rows = EA::Vector<EA::Vector<double>> {};
    rows.resize(rowCount);

    for (auto row = 0; row < rowCount; ++row)
    {
        rows[row].reserve(columnCount);

        for (auto column = 0; column < columnCount; ++column)
        {
            const auto flatIndex =
                static_cast<std::size_t>(row * columnCount + column);
            rows[row].add(roundFloatToShortestDecimal(hostValues[flatIndex]));
        }
    }

    return rows;
}

void runEncodeCommand(const Options& options, Device& device)
{
    auto wav = readAndValidateCodecWavInput(options);
    const auto sampleCount = static_cast<int>(wav.waveform.left.size());
    padWaveformToWholeLatentFrames(wav.waveform);

    auto checkpoint = openCodecCheckpoint();
    const auto codec = SA3Codec::SameCodec::loadFromSafetensors(
        checkpoint, SA3Codec::CodecConfig::sameL(), "", device);
    const auto latent = codec.encode(wav.waveform, device);

    auto latentFile = LatentFile {};
    latentFile.codec = codecRepo.id;
    latentFile.revision = codecRepo.revision;
    latentFile.sampleRate = codecSampleRate;
    latentFile.channels = stereoChannelCount;
    latentFile.sampleCount = sampleCount;
    latentFile.shape = {latent.rows(), latent.cols()};
    latentFile.latent = formatLatentTensorRows(latent);

    writeLatentFile(FilePath {options.output}, latentFile);

    std::printf("Encoded %d samples (%d channels) to %d x %d latents in %s\n",
                sampleCount,
                wav.channels,
                latent.rows(),
                latent.cols(),
                options.output.c_str());
}

Tensor uploadLatentToDevice(const LatentFile& latentFile, Device& device)
{
    const auto rowCount = latentFile.shape[0];
    const auto columnCount = latentFile.shape[1];

    auto flatValues = EA::Vector<float> {};
    flatValues.reserve(rowCount * columnCount);

    for (const auto& frame: latentFile.latent)
    {
        for (const auto value: frame)
        {
            const auto floatValue = static_cast<float>(value);
            flatValues.add(floatValue);
        }
    }

    return Tensor::fromHostF32(flatValues.data(), {rowCount, columnCount}, device);
}

void runDecodeCommand(const Options& options, Device& device)
{
    const auto latentFile = readLatentFile(FilePath {options.input});
    const auto rowCount = latentFile.shape[0];
    const auto columnCount = latentFile.shape[1];

    auto checkpoint = openCodecCheckpoint();
    const auto decoder = SA3Codec::SameDecoder::loadFromSafetensors(
        checkpoint, SA3Codec::CodecConfig::sameL(), "", device);
    const auto latent = uploadLatentToDevice(latentFile, device);
    const auto waveform = decoder.decode(latent, latentFile.sampleCount, device);

    if (!SA3Codec::writeWavFile(options.output, waveform, codecSampleRate))
        throw std::runtime_error("Could not write " + options.output);

    const auto decodedSampleCount = static_cast<int>(waveform.left.size());
    std::printf("Decoded %d x %d latents to %d samples in %s\n",
                rowCount,
                columnCount,
                decodedSampleCount,
                options.output.c_str());
}

LatentFile blendLatentFiles(const LatentFile& first,
                            const LatentFile& second,
                            const Options& options)
{
    auto result = first;
    const auto frameCount = std::min(first.shape[0], second.shape[0]);
    const auto columnCount = result.shape[1];
    const auto firstWeight = fullInterpolationWeight - options.interpolationMix;

    result.shape[0] = frameCount;
    result.sampleCount = std::min(first.sampleCount, second.sampleCount);
    result.latent.resize(frameCount);

    for (auto frame = 0; frame < frameCount; ++frame)
    {
        for (auto column = 0; column < columnCount; ++column)
        {
            const auto blended =
                firstWeight * result.latent[frame][column]
                + options.interpolationMix * second.latent[frame][column];
            const auto blendedFloat = static_cast<float>(blended);
            result.latent[frame][column] = roundFloatToShortestDecimal(blendedFloat);
        }
    }

    return result;
}

void runInterpolateCommand(const Options& options)
{
    const auto first = readLatentFile(FilePath {options.input});
    const auto second = readLatentFile(FilePath {options.other});
    const auto mixed = blendLatentFiles(first, second, options);

    writeLatentFile(FilePath {options.output}, mixed);

    std::printf("Mixed %d frames at t = %g into %s\n",
                mixed.shape[0],
                options.interpolationMix,
                options.output.c_str());
}

void runSelectedCommand(const Options& options, Device& device)
{
    if (options.command == "interp")
        runInterpolateCommand(options);
    else if (options.command == "encode")
        runEncodeCommand(options, device);
    else
        runDecodeCommand(options, device);
}
} // namespace

int main(int argc, char** argv)
{
    const auto options = parseCommandLineOptions(argc, argv);

    if (!hasValidCommandLineOptions(options))
    {
        printUsage();
        return 1;
    }

    auto& device = Device::shared();

    if (!device.isValid())
    {
        std::fprintf(stderr, "No GPU device available.\n");
        return 1;
    }

    try
    {
        runSelectedCommand(options, device);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }

    return 0;
}
