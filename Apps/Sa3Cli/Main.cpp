#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <eacp/GPU/Timing/FrameTimings.h>
#include <sa3_codec/WavFile.h>
#include <sa3_ml/Tensor/StorageReuse.h>
#include <sa3_pipeline/Pipeline.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto defaultPrompt = std::string_view {"lofi house loop"};
constexpr auto defaultOutputPath = std::string_view {"stable-audio-3-output.wav"};
constexpr auto defaultSeconds = 8.f;
constexpr auto defaultSeed = std::uint64_t {42};
constexpr auto defaultSamplerSteps = 8;
constexpr auto singleClipCount = 1;
constexpr auto repeatScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;

struct Options
{
    Vector<std::string> prompts;
    Vector<float> secondsList;
    Vector<std::string> outputs;
    std::optional<std::string> outputDirectory;
    Vector<float> secondsTotals;
    Vector<std::uint64_t> seeds;
    std::optional<int> batchCount;
    int samplerSteps = defaultSamplerSteps;
    std::string model = "small";
    std::optional<std::string> checkpointDirectory;
    bool profile = false;
    int repeat = 0;
    bool fetchOnly = false;
};

struct BatchItemIndex
{
    int index = 0;
    int batchSize = singleClipCount;
};

struct BatchGenerationPlan
{
    Vector<SA3Pipeline::Request> requests;
    Vector<std::string> outputPaths;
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
     { options.prompts.add(std::string {value.text}); }},
    {"--seconds",
     true,
     [](Options& options, RawFlagArgument value)
     { options.secondsList.add(std::stof(std::string {value.text})); }},
    {"--output",
     true,
     [](Options& options, RawFlagArgument value)
     { options.outputs.add(std::string {value.text}); }},
    {"--output-dir",
     true,
     [](Options& options, RawFlagArgument value)
     { options.outputDirectory = std::string {value.text}; }},
    {"--secondsTotal",
     true,
     [](Options& options, RawFlagArgument value)
     { options.secondsTotals.add(std::stof(std::string {value.text})); }},
    {"--seed",
     true,
     [](Options& options, RawFlagArgument value)
     { options.seeds.add(parseSeed(value)); }},
    {"--batch",
     true,
     [](Options& options, RawFlagArgument value)
     { options.batchCount = std::stoi(std::string {value.text}); }},
    {"--samplerSteps",
     true,
     [](Options& options, RawFlagArgument value)
     { options.samplerSteps = std::stoi(std::string {value.text}); }},
    {"--model",
     true,
     [](Options& options, RawFlagArgument value)
     { options.model = std::string {value.text}; }},
    {"--checkpoint-dir",
     true,
     [](Options& options, RawFlagArgument value)
     { options.checkpointDirectory = std::string {value.text}; }},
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
        {
            return flag;
        }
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
        {
            continue;
        }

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

bool isPresentAndEmpty(const std::optional<std::string>& value)
{
    return value.has_value() && value->empty();
}

bool hasValidConfiguration(const Options& options)
{
    auto knownModel = options.model == "small" || options.model == "medium";

    if (!knownModel)
    {
        std::fprintf(stderr, "--model must be small or medium.\n");
        return false;
    }

    if (options.batchCount.has_value() && *options.batchCount <= 0)
    {
        std::fprintf(stderr, "--batch must be positive.\n");
        return false;
    }

    if (isPresentAndEmpty(options.outputDirectory))
    {
        std::fprintf(stderr, "--output-dir must not be empty.\n");
        return false;
    }

    if (isPresentAndEmpty(options.checkpointDirectory))
    {
        std::fprintf(stderr, "--checkpoint-dir must not be empty.\n");
        return false;
    }

    return true;
}

const SA3Checkpoints::Repo& getCheckpointRepoForModel(const Options& options)
{
    if (options.model == "medium")
    {
        return SA3Checkpoints::medium;
    }

    return SA3Checkpoints::smallMusic;
}

std::optional<SA3Pipeline::CheckpointFiles>
    resolveCheckpointsOrPrintError(const Options& options)
{
    try
    {
        if (options.checkpointDirectory.has_value())
        {
            return SA3Pipeline::resolveCheckpointsFromDirectory(
                FilePath {*options.checkpointDirectory});
        }

        return SA3Pipeline::fetchCheckpoints(getCheckpointRepoForModel(options));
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

template <typename Value>
Value resolveItemValue(const Vector<Value>& values,
                       BatchItemIndex item,
                       const Value& fallback)
{
    if (values.empty())
    {
        return fallback;
    }

    if (item.batchSize == singleClipCount || item.index >= values.size())
    {
        return values.back();
    }

    return values[item.index];
}

std::optional<float> resolveConditioningSeconds(const Options& options,
                                                BatchItemIndex item)
{
    if (options.secondsTotals.empty())
    {
        return std::nullopt;
    }

    return resolveItemValue(options.secondsTotals, item, 0.f);
}

std::uint64_t resolveItemSeed(const Options& options, BatchItemIndex item)
{
    if (item.batchSize == singleClipCount)
    {
        return options.seeds.empty() ? defaultSeed : options.seeds.back();
    }

    if (item.index < options.seeds.size())
    {
        return options.seeds[item.index];
    }

    auto baseSeed = options.seeds.empty() ? defaultSeed : options.seeds.back();
    auto baseIndex = options.seeds.empty() ? 0 : options.seeds.size() - 1;
    return SA3Pipeline::deriveBatchSeed(
        {.baseSeed = baseSeed, .itemOffset = item.index - baseIndex});
}

std::string appendIndexBeforeExtension(std::string_view basePath,
                                       BatchItemIndex item)
{
    auto lastSlash = basePath.find_last_of("/\\");
    auto lastDot = basePath.find_last_of('.');
    auto hasExtension =
        lastDot != std::string_view::npos
        && (lastSlash == std::string_view::npos || lastDot > lastSlash);
    auto suffix = "-" + std::to_string(item.index);

    if (!hasExtension)
    {
        return std::string {basePath} + suffix;
    }

    auto stem = std::string {basePath.substr(0, lastDot)};
    auto extension = std::string {basePath.substr(lastDot)};
    return stem + suffix + extension;
}

std::filesystem::path resolveItemOutputPath(const Options& options,
                                            BatchItemIndex item)
{
    auto fallback = std::string {defaultOutputPath};

    if (item.batchSize == singleClipCount)
    {
        return options.outputs.empty() ? fallback : options.outputs.back();
    }

    if (options.outputs.size() >= item.batchSize)
    {
        return options.outputs[item.index];
    }

    if (item.index + 1 < options.outputs.size())
    {
        return options.outputs[item.index];
    }

    auto basePath = options.outputs.empty() ? fallback : options.outputs.back();
    return appendIndexBeforeExtension(basePath, item);
}

std::string resolveOutputPath(const Options& options, BatchItemIndex item)
{
    auto itemPath = resolveItemOutputPath(options, item);

    if (!options.outputDirectory.has_value() || !itemPath.is_relative())
    {
        return itemPath.string();
    }

    auto directoryPath = std::filesystem::path {*options.outputDirectory};
    return (directoryPath / itemPath).string();
}

BatchGenerationPlan buildGenerationPlan(const Options& options)
{
    auto explicitBatch = options.batchCount.value_or(singleClipCount);
    auto batchSize =
        std::max({singleClipCount, options.prompts.size(), explicitBatch});
    auto releaseAsItGoes =
        options.repeat == 0 && !(options.profile && batchSize > singleClipCount);

    auto plan = BatchGenerationPlan {};
    plan.requests.reserve(batchSize);
    plan.outputPaths.reserve(batchSize);

    for (auto index = 0; index < batchSize; ++index)
    {
        auto item = BatchItemIndex {.index = index, .batchSize = batchSize};
        auto request = SA3Pipeline::Request {};
        request.prompt =
            resolveItemValue(options.prompts, item, std::string {defaultPrompt});
        request.seconds =
            resolveItemValue(options.secondsList, item, defaultSeconds);
        request.conditioningSeconds = resolveConditioningSeconds(options, item);
        request.seed = resolveItemSeed(options, item);
        request.samplerSteps = options.samplerSteps;
        request.releaseAsItGoes = releaseAsItGoes;

        plan.requests.add(std::move(request));
        plan.outputPaths.add(resolveOutputPath(options, item));
    }

    return plan;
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

void profileFirstBatchClip(const SA3Pipeline::Model& model,
                           const SA3Pipeline::Request& request,
                           Device& device)
{
    auto commands = device.makeCommandBuffer();
    auto encoding = std::optional<SA3TextEncoder::PromptEncoding> {};

    {
        auto pass = commands.beginCompute();
        encoding = model.textEncoder->encodePrompt(pass, request.prompt, device);
    }

    commands.commit();

    auto sampleDuration = static_cast<double>(request.seconds);
    auto sampleCount =
        static_cast<int>(std::lround(sampleDuration * SA3Pipeline::sampleRate));
    auto latentLength = SA3Pipeline::latentLengthFor(sampleCount);

    auto timings = timeOneDiTStep({*model.weights,
                                   encoding->embeddings,
                                   latentLength,
                                   request.secondsTotal(),
                                   request.seed},
                                  device);
    printStepTimings(timings);
}

bool ensureParentDirectoryExists(const std::filesystem::path& outputPath)
{
    auto parentPath = outputPath.parent_path();

    if (parentPath.empty())
    {
        return true;
    }

    auto errorCode = std::error_code {};
    std::filesystem::create_directories(parentPath, errorCode);

    if (errorCode)
    {
        auto parentString = parentPath.string();
        auto message = errorCode.message();
        std::fprintf(stderr,
                     "Could not create directory %s: %s\n",
                     parentString.c_str(),
                     message.c_str());
        return false;
    }

    return true;
}

bool ensureOutputParentDirectoriesExist(const BatchGenerationPlan& plan)
{
    for (const auto& path: plan.outputPaths)
    {
        if (!ensureParentDirectoryExists(std::filesystem::path {path}))
        {
            return false;
        }
    }

    return true;
}

bool writeWaveformsAndPrintTime(const BatchGenerationPlan& plan,
                                const Vector<SA3Codec::StereoWaveform>& waveforms)
{
    auto start = Clock::now();

    if (!ensureOutputParentDirectoriesExist(plan))
    {
        return false;
    }

    for (auto index = 0; index < plan.outputPaths.size(); ++index)
    {
        const auto& path = plan.outputPaths[index];

        if (!SA3Codec::writeWavFile(path, waveforms[index], SA3Pipeline::sampleRate))
        {
            std::fprintf(stderr, "Could not write %s\n", path.c_str());
            return false;
        }
    }

    std::printf("WAV write took %.2fs\n", secondsSince(start));
    return true;
}

void runSingleWarmIteration(SA3Pipeline::Model& model,
                            std::span<const SA3Pipeline::Request> requests,
                            Device& device)
{
    auto itemCount = static_cast<int>(requests.size());
    auto prompts = Vector<std::string> {};
    auto sampleCounts = Vector<int> {};
    auto sampleItems = Vector<SA3Sampler::BatchSampleItem> {};
    prompts.reserve(itemCount);
    sampleCounts.reserve(itemCount);
    sampleItems.reserve(itemCount);

    for (const auto& request: requests)
    {
        auto sampleDuration = static_cast<double>(request.seconds);
        auto sampleCount =
            static_cast<int>(std::lround(sampleDuration * SA3Pipeline::sampleRate));
        prompts.add(request.prompt);
        sampleCounts.add(sampleCount);
        sampleItems.add(SA3Sampler::BatchSampleItem {
            .latentLength = SA3Pipeline::latentLengthFor(sampleCount),
            .secondsTotal = request.secondsTotal(),
            .noiseSource = SA3Sampler::randomNoiseSource(request.seed),
        });
    }

    auto repeatStart = Clock::now();
    auto encodeStart = repeatStart;
    auto repeatCommands = device.makeCommandBuffer();
    auto repeatEncoding = std::optional<SA3TextEncoder::PromptBatchEncoding> {};

    {
        auto pass = repeatCommands.beginCompute();
        auto promptsSpan =
            std::span<const std::string> {prompts.data(), prompts.getSize()};
        repeatEncoding = model.textEncoder->encodePrompts(pass, promptsSpan, device);
    }

    repeatCommands.commit();
    StorageReuse::recycle(device);
    auto encodeSeconds = secondsSince(encodeStart);

    auto sampleStart = Clock::now();
    auto itemsSpan = std::span<const SA3Sampler::BatchSampleItem> {
        sampleItems.data(), sampleItems.getSize()};
    auto repeatLatents = SA3Sampler::pingpongSampleBatch(
        *model.weights,
        {.crossAttnContext = repeatEncoding->embeddings,
         .items = itemsSpan,
         .promptRowsPerItem = SA3TextEncoder::SA3TextEncoderModel::maxLength},
        {.steps = requests.front().samplerSteps},
        device);
    auto sampleSeconds = secondsSince(sampleStart);

    repeatEncoding.reset();
    StorageReuse::recycle(device);

    auto decodeStart = Clock::now();

    for (auto index = 0; index < itemCount; ++index)
    {
        auto waveform =
            model.decoder->decode(repeatLatents[index], sampleCounts[index], device);
        repeatLatents[index] = Tensor {};
        StorageReuse::recycle(device);
    }

    auto decodeSeconds = secondsSince(decodeStart);
    std::printf(
        "Generating again took %.3fs (encode %.3fs, sample %.3fs, decode %.3fs)\n",
        secondsSince(repeatStart),
        encodeSeconds,
        sampleSeconds,
        decodeSeconds);
}

// Generating again in the same process, which is what a server, a
// plugin or a UI does and what a one-shot run cannot show: the first
// time through pays for every pipeline the driver compiles and every
// buffer the pool has not got yet, and none of that is what the work
// costs once it is running. It is also the like-for-like against a
// PyTorch number taken from a second generate() in a loaded process.
void generateAgainForEachRepeat(SA3Pipeline::Model& model,
                                const Options& options,
                                const BatchGenerationPlan& plan,
                                Device& device)
{
    if (options.repeat <= 0)
    {
        return;
    }

    auto storageReuse = StorageReuse {device, repeatScratchBudgetBytes};
    auto requestsSpan = std::span<const SA3Pipeline::Request> {
        plan.requests.data(), plan.requests.getSize()};

    for (auto again = 0; again < options.repeat; ++again)
    {
        runSingleWarmIteration(model, requestsSpan, device);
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

Vector<SA3Codec::StereoWaveform> executeGenerationPlan(SA3Pipeline::Model& model,
                                                       const Options& options,
                                                       BatchGenerationPlan& plan,
                                                       Device& device)
{
    if (options.profile && plan.requests.size() == singleClipCount)
    {
        auto& singleRequest = plan.requests.front();
        singleRequest.afterSampling = [&](const SA3DiT::Weights& weights,
                                          const Tensor& crossAttnContext,
                                          int latentLength)
        {
            auto timings = timeOneDiTStep({weights,
                                           crossAttnContext,
                                           latentLength,
                                           singleRequest.secondsTotal(),
                                           singleRequest.seed},
                                          device);
            printStepTimings(timings);
        };
    }

    auto requestsSpan = std::span<const SA3Pipeline::Request> {
        plan.requests.data(), plan.requests.getSize()};
    auto waveforms = SA3Pipeline::generateBatch(model, requestsSpan, device);

    if (options.profile && plan.requests.size() > singleClipCount)
    {
        profileFirstBatchClip(model, plan.requests.front(), device);
    }

    return waveforms;
}
void printWrittenOutputs(const BatchGenerationPlan& plan)
{
    if (plan.outputPaths.size() == singleClipCount)
    {
        std::printf("Wrote %s\n", plan.outputPaths.front().c_str());
        return;
    }

    for (auto index = 0; index < plan.outputPaths.size(); ++index)
    {
        auto seed = static_cast<unsigned long long>(plan.requests[index].seed);
        std::printf("Wrote %s (seed %llu)\n", plan.outputPaths[index].c_str(), seed);
    }
}
} // namespace

int main(int argc, char** argv)
{
    auto options = parseOptions({argc, argv});
    auto totalStart = Clock::now();

    if (!hasValidConfiguration(options))
    {
        return 1;
    }

    auto files = resolveCheckpointsOrPrintError(options);

    if (!files)
    {
        return 1;
    }

    if (options.fetchOnly)
    {
        return 0;
    }

    auto& device = Device::shared();
    auto model = loadModelOnDevice(*files, options, device);

    if (model == nullptr)
    {
        return 1;
    }

    auto plan = buildGenerationPlan(options);
    auto waveforms = executeGenerationPlan(*model, options, plan, device);

    if (!writeWaveformsAndPrintTime(plan, waveforms))
    {
        return 1;
    }

    generateAgainForEachRepeat(*model, options, plan, device);
    printWrittenOutputs(plan);

    std::printf("Total took %.2fs\n", secondsSince(totalStart));

    if (options.profile)
    {
        printLoadCounts(*model);
    }

    return 0;
}
