#include <eacp/Core/Utils/Files.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/ML/Loader/SafetensorsFile.h>
#include <Codec/SA3Codec.h>
#include <Codec/WavFile.h>
#include <Checkpoints.h>

#include <Miro/Reflect.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
// The standalone SAME-L checkpoint: 44.1 kHz stereo in, one 256-wide latent
// frame per 4096 samples out.
constexpr auto sampleRate = 44100;
constexpr auto downsamplingRatio = 4096;

const auto& codecRepo = SA3Checkpoints::sameL;

struct LatentFile
{
    std::string codec;
    std::string revision;
    int sampleRate = 0;
    int channels = 0;
    // The input's length; decoding trims the padded tail back to it.
    int sampleCount = 0;
    // {frames, latent channels}; latent[frame] holds one frame.
    std::vector<int> shape;
    std::vector<std::vector<double>> latent;

    MIRO_REFLECT(codec, revision, sampleRate, channels, sampleCount, shape, latent)
};

struct Options
{
    std::string command;
    std::string input;
    // interp's second latent file, and how far towards it to go.
    std::string other;
    double t = 0.5;
    std::string output;
};

void printUsage()
{
    std::fprintf(stderr,
                 "Usage:\n"
                 "  sa3-codec encode <in.wav> -o <out.json>\n"
                 "  sa3-codec decode <in.json> -o <out.wav>\n"
                 "  sa3-codec interp <a.json> <b.json> [-t 0.5] -o <out.json>\n");
}

Options parseOptions(int argc, char** argv)
{
    auto options = Options {};

    for (auto i = 1; i < argc; ++i)
    {
        auto arg = std::string {argv[i]};
        auto hasValue = i + 1 < argc;

        if ((arg == "-o" || arg == "--output") && hasValue)
            options.output = argv[++i];
        else if ((arg == "-t" || arg == "--t") && hasValue)
            options.t = std::atof(argv[++i]);
        else if (options.command.empty())
            options.command = arg;
        else if (options.input.empty())
            options.input = arg;
        else if (options.other.empty())
            options.other = arg;
    }

    return options;
}

// The shortest decimal that reads back as the same float, rather than the
// seventeen digits a double of it prints as.
double shortFloat(float value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return std::strtod(text, nullptr);
}

SafetensorsFile openCheckpoint()
{
    auto path = SA3Checkpoints::fetch(codecRepo, "model.safetensors");
    auto file = SafetensorsFile::open(path);

    if (!file.has_value())
        throw std::runtime_error("Could not open " + path.str());

    return std::move(*file);
}

void writeText(const std::string& path, const std::string& text)
{
    Files::writeFile(
        FilePath {path},
        Span<const std::uint8_t> {reinterpret_cast<const std::uint8_t*>(text.data()),
                                  (int) text.size()});
}

void encode(const Options& options, Device& device)
{
    auto wav = SA3Codec::readWavFile(options.input);

    if (wav.sampleRate != sampleRate)
        throw std::runtime_error(
            options.input + " is " + std::to_string(wav.sampleRate)
            + " Hz; the codec takes " + std::to_string(sampleRate)
            + " Hz. Resample it first.");

    auto sampleCount = (int) wav.waveform.left.size();

    if (sampleCount == 0)
        throw std::runtime_error(options.input + " has no samples");

    // Zero-padded to whole latent frames.
    auto frames = (sampleCount + downsamplingRatio - 1) / downsamplingRatio;
    wav.waveform.left.resize((std::size_t) (frames * downsamplingRatio), 0.f);
    wav.waveform.right.resize((std::size_t) (frames * downsamplingRatio), 0.f);

    auto file = openCheckpoint();
    auto codec = SA3Codec::SameCodec::loadFromSafetensors(
        file, SA3Codec::CodecConfig::sameL(), "", device);

    auto latent = codec.encode(wav.waveform, device);
    auto values = latent.toHostF32();
    auto rows = latent.rows();
    auto cols = latent.cols();

    auto result = LatentFile {};
    result.codec = codecRepo.id;
    result.revision = codecRepo.revision;
    result.sampleRate = sampleRate;
    result.channels = 2;
    result.sampleCount = sampleCount;
    result.shape = {rows, cols};
    result.latent.resize((std::size_t) rows);

    for (auto row = 0; row < rows; ++row)
        for (auto col = 0; col < cols; ++col)
            result.latent[(std::size_t) row].push_back(
                shortFloat(values[(std::size_t) (row * cols + col)]));

    writeText(options.output, Miro::toJSONString(result));

    std::printf("Encoded %d samples (%d channels) to %d x %d latents in %s\n",
                sampleCount,
                wav.channels,
                rows,
                cols,
                options.output.c_str());
}

LatentFile readLatentFile(const std::string& path)
{
    auto result = LatentFile {};

    // fromJSON never throws; Json::parse does, on malformed text.
    Miro::fromJSON(result, Miro::Json::parse(Files::readFile(FilePath {path})));

    auto latentChannels = SA3Codec::CodecConfig::sameL().channels;

    if (result.codec != codecRepo.id)
        throw std::runtime_error(path + " is for codec '" + result.codec + "', not "
                                 + codecRepo.id);

    if (result.sampleRate != sampleRate || result.channels != 2)
        throw std::runtime_error(path + " is not 44100 Hz stereo");

    if (result.shape.size() != 2 || result.shape[1] != latentChannels
        || result.shape[0] != (int) result.latent.size() || result.shape[0] == 0)
        throw std::runtime_error(path + " has a bad shape; expected {frames, "
                                 + std::to_string(latentChannels) + "}");

    for (const auto& frame: result.latent)
        if ((int) frame.size() != latentChannels)
            throw std::runtime_error(path + " has a latent frame that is not "
                                     + std::to_string(latentChannels) + " wide");

    return result;
}

void decode(const Options& options, Device& device)
{
    auto latentFile = readLatentFile(options.input);
    auto rows = latentFile.shape[0];
    auto cols = latentFile.shape[1];

    auto values = std::vector<float> {};
    values.reserve((std::size_t) (rows * cols));

    for (const auto& frame: latentFile.latent)
        for (auto value: frame)
            values.push_back((float) value);

    auto file = openCheckpoint();
    auto decoder = SA3Codec::SameDecoder::loadFromSafetensors(
        file, SA3Codec::CodecConfig::sameL(), "", device);

    auto latent = Tensor::fromHostF32(values.data(), {rows, cols}, device);
    auto waveform = decoder.decode(latent, latentFile.sampleCount, device);

    if (!SA3Codec::writeWavFile(options.output, waveform, sampleRate))
        throw std::runtime_error("Could not write " + options.output);

    std::printf("Decoded %d x %d latents to %d samples in %s\n",
                rows,
                cols,
                (int) waveform.left.size(),
                options.output.c_str());
}
// Frame by frame, (1 - t) * a + t * b, over the shorter of the two.
void interpolate(const Options& options)
{
    auto a = readLatentFile(options.input);
    auto b = readLatentFile(options.other);

    auto result = a;
    auto frames = std::min(a.shape[0], b.shape[0]);
    result.shape[0] = frames;
    result.sampleCount = std::min(a.sampleCount, b.sampleCount);
    result.latent.resize((std::size_t) frames);

    for (auto frame = 0; frame < frames; ++frame)
        for (auto col = 0; col < result.shape[1]; ++col)
        {
            auto index = (std::size_t) col;
            auto& value = result.latent[(std::size_t) frame][index];
            value = shortFloat(
                (float) ((1.0 - options.t) * value
                         + options.t * b.latent[(std::size_t) frame][index]));
        }

    writeText(options.output, Miro::toJSONString(result));

    std::printf("Mixed %d frames at t = %g into %s\n",
                frames,
                options.t,
                options.output.c_str());
}
} // namespace

int main(int argc, char** argv)
{
    auto options = parseOptions(argc, argv);

    auto isInterp = options.command == "interp";

    if ((options.command != "encode" && options.command != "decode" && !isInterp)
        || options.input.empty() || options.output.empty()
        || (isInterp && options.other.empty()))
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
        if (isInterp)
            interpolate(options);
        else if (options.command == "encode")
            encode(options, device);
        else
            decode(options, device);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }

    return 0;
}
