#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <eacp/GPU/Timing/FrameTimings.h>
#include <Codec/WavFile.h>
#include <ML/Tensor/StorageReuse.h>
#include <Pipeline/Pipeline.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>

using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
struct Options
{
    std::string prompt = "lofi house loop";
    float seconds = 8.f;
    std::string output = "stable-audio-3-output.wav";
    std::optional<float> secondsTotal;
    std::uint64_t seed = 42;
    int samplerSteps = 8;
    std::string model = "small";
    bool profile = false;
    int repeat = 0;
    bool fetchOnly = false;
};

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double> {Clock::now() - start}.count();
}

struct ArgumentSpan
{
    int count = 0;
    char** values = nullptr;
};

struct RawFlagArgument
{
    std::string_view text;
};

std::uint64_t parseSeed(RawFlagArgument argument)
{
    if (argument.text != "random")
    {
        constexpr auto decimalBase = 10;
        auto owned = std::string {argument.text};
        return static_cast<std::uint64_t>(std::stoull(owned, nullptr, decimalBase));
    }

    constexpr auto randomSeedModulo = 1000000000u;
    auto seed = std::random_device {}() % randomSeedModulo;
    std::printf("Seed: %u\n", seed);
    return seed;
}

using FlagSetter = void (*)(Options& options, RawFlagArgument value);

struct Flag
{
    std::string_view name;
    bool takesValue;
    FlagSetter set;
};

constexpr auto flags = std::to_array<Flag>({
    {"--prompt",
     true,
     [](Options& options, RawFlagArgument value)
     { options.prompt = std::string {value.text}; }},
    {"--seconds",
     true,
     [](Options& options, RawFlagArgument value)
     { options.seconds = std::stof(std::string {value.text}); }},
    {"--output",
     true,
     [](Options& options, RawFlagArgument value)
     { options.output = std::string {value.text}; }},
    {"--secondsTotal",
     true,
     [](Options& options, RawFlagArgument value)
     { options.secondsTotal = std::stof(std::string {value.text}); }},
    {"--seed",
     true,
     [](Options& options, RawFlagArgument value)
     { options.seed = parseSeed(value); }},
    {"--samplerSteps",
     true,
     [](Options& options, RawFlagArgument value)
     { options.samplerSteps = std::stoi(std::string {value.text}); }},
    {"--model",
     true,
     [](Options& options, RawFlagArgument value)
     { options.model = std::string {value.text}; }},
    {"--profile",
     false,
     [](Options& options, RawFlagArgument) { options.profile = true; }},
    {"--repeat",
     true,
     [](Options& options, RawFlagArgument value)
     { options.repeat = std::stoi(std::string {value.text}); }},
    {"--fetch-only",
     false,
     [](Options& options, RawFlagArgument) { options.fetchOnly = true; }},
});

std::optional<Flag> findFlag(RawFlagArgument argument)
{
    for (const auto& flag: flags)
    {
        if (flag.name == argument.text)
            return flag;
    }

    return std::nullopt;
}

Options parseOptions(ArgumentSpan arguments)
{
    auto options = Options {};

    for (auto i = 1; i < arguments.count; ++i)
    {
        auto flag = findFlag({arguments.values[i]});
        auto hasValue = i + 1 < arguments.count;

        if (!flag)
            continue;

        if (!flag->takesValue)
        {
            flag->set(options, {});
        }
        else if (hasValue)
        {
            flag->set(options, {arguments.values[++i]});
        }
    }

    return options;
}

bool hasKnownModelName(const Options& options)
{
    return options.model == "small" || options.model == "medium";
}

const SA3Checkpoints::Repo& getCheckpointRepoForModel(const Options& options)
{
    if (options.model == "medium")
        return SA3Checkpoints::medium;

    return SA3Checkpoints::smallMusic;
}

std::optional<SA3Pipeline::CheckpointFiles>
    fetchCheckpointsOrPrintError(const SA3Checkpoints::Repo& repo)
{
    try
    {
        return SA3Pipeline::fetchCheckpoints(repo);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return std::nullopt;
    }
}

std::unique_ptr<SA3Pipeline::Model>
    loadModelOnDevice(const SA3Pipeline::CheckpointFiles& files,
                      const Options& options,
                      Device& device)
{
    if (!device.isValid())
    {
        std::fprintf(stderr, "No GPU device available.\n");
        return nullptr;
    }

    return SA3Pipeline::load(files, options.model, device);
}

SA3Pipeline::Request makeRequest(const Options& options)
{
    auto request = SA3Pipeline::Request {};
    request.prompt = options.prompt;
    request.seconds = options.seconds;
    request.conditioningSeconds = options.secondsTotal;
    request.seed = options.seed;
    request.samplerSteps = options.samplerSteps;
    request.releaseAsItGoes = options.repeat == 0;
    return request;
}

struct StepProfileInputs
{
    const SA3DiT::Weights& weights;
    const Tensor& crossAttnContext;
    int latentLength;
    float secondsTotal;
    std::uint64_t seed;
};

// One more DiT step, on the noise the sampler would start from, timed on the
// GPU - after sampling, so the audio is what it would have been without the
// flag.
FrameTimings timeOneDiTStep(const StepProfileInputs& inputs, Device& device)
{
    auto noise = SA3Sampler::randomNoiseSource(inputs.seed)(inputs.latentLength
                                                            * SA3DiT::ioChannels);
    auto latent = Tensor::fromHostF32(
        noise.data(), {inputs.latentLength, SA3DiT::ioChannels}, device);

    auto commands = device.makeCommandBuffer();

    {
        constexpr auto initialTimestep = 1.f;
        auto pass = commands.beginCompute("DiT step");
        auto velocity = SA3DiT::forward(pass,
                                        inputs.weights,
                                        {latent,
                                         {initialTimestep, inputs.secondsTotal},
                                         inputs.crossAttnContext},
                                        device);
    }

    commands.commit();

    return commands.timings();
}

void printStepTimings(const FrameTimings& timings)
{
    if (timings.passes.empty() && timings.milliseconds <= 0.0)
    {
        std::printf("This device cannot time passes.\n");
        return;
    }

    std::printf("\nOne DiT step (%.2f ms end to end):\n", timings.milliseconds);

    for (const auto& pass: timings.passes)
    {
        std::printf("  %-32s %8.2f ms\n", pass.label.c_str(), pass.milliseconds);
    }

    std::printf("\n");
}

bool writeOutputAndPrintTime(const Options& options,
                             const SA3Codec::StereoWaveform& waveform)
{
    auto start = Clock::now();

    if (!SA3Codec::writeWavFile(options.output, waveform, SA3Pipeline::sampleRate))
    {
        std::fprintf(stderr, "Could not write %s\n", options.output.c_str());
        return false;
    }

    std::printf("WAV write took %.2fs\n", secondsSince(start));
    return true;
}

// Generating again in the same process, which is what a server, a
// plugin or a UI does and what a one-shot run cannot show: the first
// time through pays for every pipeline the driver compiles and every
// buffer the pool has not got yet, and none of that is what the work
// costs once it is running. It is also the like-for-like against a
// PyTorch number taken from a second generate() in a loaded process.
void generateAgainForEachRepeat(SA3Pipeline::Model& model,
                                const Options& options,
                                const SA3Pipeline::Request& request,
                                Device& device)
{
    constexpr auto repeatScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
    auto storageReuse = StorageReuse {device, repeatScratchBudgetBytes};

    auto sampleDurationSeconds = static_cast<double>(options.seconds);
    auto sampleCount = static_cast<int>(
        std::lround(sampleDurationSeconds * SA3Pipeline::sampleRate));
    auto latentLength = SA3Pipeline::latentLengthFor(sampleCount);

    for (auto again = 0; again < options.repeat; ++again)
    {
        auto repeatStart = Clock::now();
        auto repeatCommands = device.makeCommandBuffer();
        auto repeatEncoding = std::optional<SA3TextEncoder::PromptEncoding> {};

        {
            auto pass = repeatCommands.beginCompute();
            repeatEncoding =
                model.textEncoder->encodePrompt(pass, options.prompt, device);
        }

        repeatCommands.commit();
        StorageReuse::recycle(device);

        auto repeatLatent = SA3Sampler::pingpongSample(
            *model.weights,
            {.crossAttnContext = repeatEncoding->embeddings,
             .latentLength = latentLength,
             .secondsTotal = request.secondsTotal()},
            {.steps = options.samplerSteps,
             .noiseSource = SA3Sampler::randomNoiseSource(options.seed)},
            device);

        auto repeatWaveform =
            model.decoder->decode(repeatLatent, sampleCount, device);
        std::printf("Generating again took %.3fs\n", secondsSince(repeatStart));
    }
}

void printLoadCounts(const SA3Pipeline::Model& model)
{
    auto counts = model.file->loadCounts();
    std::printf("Checkpoint tensors: %d in place, %d copied, %d converted\n",
                counts.inPlace,
                counts.copied,
                counts.converted);
}
} // namespace

int main(int argc, char** argv)
{
    auto options = parseOptions({argc, argv});
    auto totalStart = Clock::now();

    if (!hasKnownModelName(options))
    {
        std::fprintf(stderr, "--model must be small or medium.\n");
        return 1;
    }

    auto files = fetchCheckpointsOrPrintError(getCheckpointRepoForModel(options));

    if (!files)
        return 1;

    if (options.fetchOnly)
        return 0;

    auto& device = Device::shared();
    auto model = loadModelOnDevice(*files, options, device);

    if (model == nullptr)
        return 1;

    auto request = makeRequest(options);

    if (options.profile)
    {
        request.afterSampling = [&](const SA3DiT::Weights& weights,
                                    const Tensor& crossAttnContext,
                                    int latentLength)
        {
            auto timings = timeOneDiTStep({weights,
                                           crossAttnContext,
                                           latentLength,
                                           request.secondsTotal(),
                                           options.seed},
                                          device);
            printStepTimings(timings);
        };
    }

    auto waveform = SA3Pipeline::generate(*model, request, device);

    if (!writeOutputAndPrintTime(options, waveform))
        return 1;

    generateAgainForEachRepeat(*model, options, request, device);
    std::printf("Wrote %s\n", options.output.c_str());
    std::printf("Total took %.2fs\n", secondsSince(totalStart));

    if (options.profile)
        printLoadCounts(*model);

    return 0;
}
