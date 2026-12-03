#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <eacp/GPU/Timing/CallCost.h>
#include <eacp/GPU/Timing/FrameTimings.h>
#include <Codec/WavFile.h>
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

std::uint64_t parseSeed(const std::string& text)
{
    if (text != "random")
        return (std::uint64_t) std::stoull(text);

    auto seed = std::random_device {}() % 1000000000u;
    std::printf("Seed: %u\n", seed);
    return seed;
}

using FlagSetter = void (*)(Options& options, const std::string& value);

struct Flag
{
    std::string_view name;
    bool takesValue;
    FlagSetter set;
};

constexpr auto flags = std::to_array<Flag>({
    {"--prompt",
     true,
     [](Options& options, const std::string& value) { options.prompt = value; }},
    {"--seconds",
     true,
     [](Options& options, const std::string& value)
     { options.seconds = std::stof(value); }},
    {"--output",
     true,
     [](Options& options, const std::string& value) { options.output = value; }},
    {"--secondsTotal",
     true,
     [](Options& options, const std::string& value)
     { options.secondsTotal = std::stof(value); }},
    {"--seed",
     true,
     [](Options& options, const std::string& value)
     { options.seed = parseSeed(value); }},
    {"--samplerSteps",
     true,
     [](Options& options, const std::string& value)
     { options.samplerSteps = std::atoi(value.c_str()); }},
    {"--model",
     true,
     [](Options& options, const std::string& value) { options.model = value; }},
    {"--profile",
     false,
     [](Options& options, const std::string&) { options.profile = true; }},
    {"--repeat",
     true,
     [](Options& options, const std::string& value)
     { options.repeat = std::atoi(value.c_str()); }},
    {"--fetch-only",
     false,
     [](Options& options, const std::string&) { options.fetchOnly = true; }},
});

std::optional<Flag> findFlag(std::string_view name)
{
    for (const auto& flag: flags)
        if (flag.name == name)
            return flag;

    return std::nullopt;
}

Options parseOptions(int argc, char** argv)
{
    auto options = Options {};

    for (auto i = 1; i < argc; ++i)
    {
        auto flag = findFlag(argv[i]);
        auto hasValue = i + 1 < argc;

        if (!flag)
            continue;

        if (!flag->takesValue)
            flag->set(options, {});
        else if (hasValue)
            flag->set(options, argv[++i]);
    }

    return options;
}

bool isKnownModelName(const std::string& modelName)
{
    return modelName == "small" || modelName == "medium";
}

const SA3Checkpoints::Repo& getCheckpointRepoForModel(const std::string& modelName)
{
    if (modelName == "medium")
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
                      const std::string& modelName,
                      Device& device)
{
    if (!device.isValid())
    {
        std::fprintf(stderr, "No GPU device available.\n");
        return nullptr;
    }

    return SA3Pipeline::load(files, modelName, device);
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

// One more DiT step, on the noise the sampler would start from, with every
// kernel it dispatches timed on its own - after sampling, so the audio is what
// it would have been without the flag.
FrameTimings timeOneDiTStep(const StepProfileInputs& inputs, Device& device)
{
    auto noise = SA3Sampler::randomNoiseSource(inputs.seed)(inputs.latentLength
                                                            * SA3DiT::ioChannels);
    auto latent = Tensor::fromHostF32(
        noise.data(), {inputs.latentLength, SA3DiT::ioChannels}, device);

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute(
            {}, DispatchOrder::Serial, TimingScope::EachDispatch);
        auto velocity = SA3DiT::forward(pass,
                                        inputs.weights,
                                        latent,
                                        1.f,
                                        inputs.secondsTotal,
                                        inputs.crossAttnContext,
                                        device);
    }

    commands.commit();

    return commands.timings();
}

void printStepTimings(const FrameTimings& timings)
{
    if (timings.passes.empty())
    {
        std::printf("This device cannot time dispatches.\n");
        return;
    }

    auto kernelTotal = 0.0;

    for (const auto& pass: timings.passes)
        kernelTotal += pass.milliseconds;

    std::printf("\nOne DiT step, %d dispatches, %.1f ms in kernels (%.1f ms end to "
                "end, timed one encoder per dispatch):\n",
                (int) timings.passes.size(),
                kernelTotal,
                timings.milliseconds);

    for (const auto& total: timings.totalsByLabel())
    {
        std::printf("  %-32s %8.2f ms  %5.1f%%  %5d dispatches\n",
                    total.label.c_str(),
                    total.milliseconds,
                    100.0 * total.milliseconds / kernelTotal,
                    total.count);
    }

    std::printf("\n");
}

bool writeOutputAndPrintTime(const std::string& output,
                             const SA3Codec::StereoWaveform& waveform)
{
    auto start = Clock::now();

    if (!SA3Codec::writeWavFile(output, waveform, SA3Pipeline::sampleRate))
    {
        std::fprintf(stderr, "Could not write %s\n", output.c_str());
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
                                float secondsTotal,
                                Device& device)
{
    auto sampleCount =
        (int) std::lround((double) options.seconds * SA3Pipeline::sampleRate);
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

        auto repeatLatent = SA3Sampler::pingpongSample(
            *model.weights,
            repeatEncoding->embeddings,
            latentLength,
            secondsTotal,
            {.steps = options.samplerSteps,
             .noiseSource = SA3Sampler::randomNoiseSource(options.seed)},
            device);

        auto repeatWaveform =
            model.decoder->decode(repeatLatent, sampleCount, device);
        std::printf("Generating again took %.3fs\n", secondsSince(repeatStart));
    }
}

void printLoadCountsAndCallCosts(const SA3Pipeline::Model& model)
{
    auto counts = model.file->loadCounts();
    std::printf("Checkpoint tensors: %d in place, %d copied, %d converted\n",
                counts.inPlace,
                counts.copied,
                counts.converted);

    for (const auto& cost: GPU::callCosts())
    {
        std::printf(
            "%s: %d calls, %.2fs\n", cost.label.c_str(), cost.calls, cost.seconds);
    }
}
} // namespace

int main(int argc, char** argv)
{
    auto options = parseOptions(argc, argv);
    auto totalStart = Clock::now();

    if (!isKnownModelName(options.model))
    {
        std::fprintf(stderr, "--model must be small or medium.\n");
        return 1;
    }

    auto files =
        fetchCheckpointsOrPrintError(getCheckpointRepoForModel(options.model));

    if (!files)
        return 1;

    if (options.fetchOnly)
        return 0;

    auto& device = Device::shared();
    auto model = loadModelOnDevice(*files, options.model, device);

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

    if (!writeOutputAndPrintTime(options.output, waveform))
        return 1;

    generateAgainForEachRepeat(*model, options, request.secondsTotal(), device);
    std::printf("Wrote %s\n", options.output.c_str());
    std::printf("Total took %.2fs\n", secondsSince(totalStart));

    if (options.profile)
        printLoadCountsAndCallCosts(*model);

    return 0;
}
