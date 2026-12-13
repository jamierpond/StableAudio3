#include "Pipeline.h"

#include <eacp/Core/Utils/Files.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Tensor/StorageReuse.h>
#include <sa3_text_encoder/Tokenizer/BpeTokenizer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace eacp::SA3Pipeline
{
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto generationScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
constexpr auto singleClipCount = 1;
constexpr auto modelCheckpointRelativePath = std::string_view {"model.safetensors"};
constexpr auto tokenizerCheckpointRelativePath =
    std::string_view {"t5gemma-b-b-ul2/tokenizer.json"};
constexpr auto textEncoderCheckpointRelativePath =
    std::string_view {"t5gemma-b-b-ul2/model.safetensors"};
constexpr auto splitMix64Gamma = std::uint64_t {0x9e3779b97f4a7c15ull};
constexpr auto splitMix64MultiplierFirst = std::uint64_t {0xbf58476d1ce4e5b9ull};
constexpr auto splitMix64MultiplierSecond = std::uint64_t {0x94d049bb133111ebull};
constexpr auto splitMix64ShiftFirst = 30u;
constexpr auto splitMix64ShiftSecond = 27u;
constexpr auto splitMix64ShiftThird = 31u;

// SplitMix64 bijection: turns (baseSeed, offset) into uncorrelated 64-bit seeds.
std::uint64_t mixSplitMix64(std::uint64_t state)
{
    state = (state ^ (state >> splitMix64ShiftFirst)) * splitMix64MultiplierFirst;
    state = (state ^ (state >> splitMix64ShiftSecond)) * splitMix64MultiplierSecond;
    return state ^ (state >> splitMix64ShiftThird);
}

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double> {Clock::now() - start}.count();
}

struct IndexedRequest
{
    std::size_t originalIndex = 0;
    const Request* request = nullptr;
};

struct RequestStepGroup
{
    int samplerSteps = 0;
    Vector<IndexedRequest> entries;
    bool releaseModelParts = false;
};

struct BatchExecutionContext
{
    Model& model;
    Device& device;
    const ClipDecodedCallback& onClipDecoded;
};

struct PreparedSampleGroup
{
    Vector<int> sampleCounts;
    Vector<int> latentLengths;
    Vector<SA3Sampler::BatchSampleItem> items;
    int maxLatentLength = 0;
};

struct SampledGroupLatents
{
    Vector<Tensor> latents;
    Vector<int> sampleCounts;
};

bool allRequestsReleaseAsTheyGo(std::span<const Request> requests)
{
    for (const auto& request: requests)
    {
        if (!request.releaseAsItGoes)
        {
            return false;
        }
    }

    return !requests.empty();
}

RequestStepGroup& findOrCreateStepGroup(Vector<RequestStepGroup>& groups,
                                        int samplerSteps)
{
    for (auto& group: groups)
    {
        if (group.samplerSteps == samplerSteps)
        {
            return group;
        }
    }

    return groups.create(RequestStepGroup {.samplerSteps = samplerSteps});
}

Vector<RequestStepGroup>
    partitionRequestsBySamplerSteps(std::span<const Request> requests)
{
    auto groups = Vector<RequestStepGroup> {};

    for (auto index = std::size_t {0}; index < requests.size(); ++index)
    {
        const auto& request = requests[index];
        auto& group = findOrCreateStepGroup(groups, request.samplerSteps);
        group.entries.add(IndexedRequest {
            .originalIndex = index,
            .request = &request,
        });
    }

    if (allRequestsReleaseAsTheyGo(requests))
    {
        groups.back().releaseModelParts = true;
    }

    return groups;
}

std::optional<SA3TextEncoder::PromptBatchEncoding>
    encodeGroupPrompts(BatchExecutionContext& context, const RequestStepGroup& group)
{
    auto itemCount = group.entries.size();
    auto prompts = Vector<std::string> {};
    prompts.reserve(itemCount);

    for (const auto& entry: group.entries)
    {
        prompts.add(entry.request->prompt);
    }

    if (itemCount == singleClipCount)
    {
        std::printf("Encoding prompt: \"%s\"\n", prompts.front().c_str());
    }
    else
    {
        std::printf("Encoding %d prompts...\n", itemCount);
    }

    auto start = Clock::now();
    auto promptCommands = context.device.makeCommandBuffer();
    auto promptBatch = std::optional<SA3TextEncoder::PromptBatchEncoding> {};

    {
        auto pass = promptCommands.beginCompute();
        auto promptsSpan =
            std::span<const std::string> {prompts.data(), prompts.getSize()};
        promptBatch = context.model.textEncoder->encodePrompts(
            pass, promptsSpan, context.device);
    }

    promptCommands.commit();
    StorageReuse::recycle(context.device);

    if (group.releaseModelParts)
    {
        context.model.textEncoder.reset();
    }

    std::printf("Prompt encoding took %.2fs\n", secondsSince(start));

    for (const auto& entry: group.entries)
    {
        entry.request->afterEncoding();
    }

    return promptBatch;
}

PreparedSampleGroup prepareSampleGroup(const RequestStepGroup& group)
{
    auto itemCount = group.entries.size();
    auto prepared = PreparedSampleGroup {};
    prepared.sampleCounts.reserve(itemCount);
    prepared.latentLengths.reserve(itemCount);
    prepared.items.reserve(itemCount);

    for (const auto& entry: group.entries)
    {
        const auto& request = *entry.request;
        auto sampleDuration = static_cast<double>(request.seconds);
        auto sampleCount =
            static_cast<int>(std::lround(sampleDuration * sampleRate));
        auto latentLength = latentLengthFor(sampleCount);

        prepared.sampleCounts.add(sampleCount);
        prepared.latentLengths.add(latentLength);
        prepared.maxLatentLength = std::max(prepared.maxLatentLength, latentLength);
        prepared.items.add(SA3Sampler::BatchSampleItem {
            .latentLength = latentLength,
            .secondsTotal = request.secondsTotal(),
            .noiseSource = SA3Sampler::randomNoiseSource(request.seed),
        });
    }

    return prepared;
}

void printSamplingHeader(const RequestStepGroup& group,
                         const PreparedSampleGroup& prepared)
{
    if (group.entries.size() == singleClipCount)
    {
        const auto& request = *group.entries.front().request;
        std::printf("Sampling %d steps over %d latent frames (%.2fs)...\n",
                    group.samplerSteps,
                    prepared.latentLengths.front(),
                    request.seconds);

        if (request.conditioningSeconds.has_value())
        {
            std::printf("Conditioned on %.2fs\n", request.secondsTotal());
        }

        return;
    }

    std::printf("Sampling %d clips (%d steps, up to %d latent frames)...\n",
                group.entries.size(),
                group.samplerSteps,
                prepared.maxLatentLength);
}

SA3Sampler::BatchSamplingSettings
    makeGroupSamplingSettings(const RequestStepGroup& group)
{
    auto onStep = [&group](int done, int total)
    {
        for (const auto& entry: group.entries)
        {
            entry.request->onStep(done, total);
        }
    };

    auto probe = group.entries.size() == singleClipCount
                     ? group.entries.front().request->probe
                     : SA3Sampler::StepProbe {};

    return SA3Sampler::BatchSamplingSettings {
        .steps = group.samplerSteps,
        .onStep = std::move(onStep),
        .probe = std::move(probe),
    };
}

SampledGroupLatents sampleGroupLatents(
    BatchExecutionContext& context,
    const RequestStepGroup& group,
    std::optional<SA3TextEncoder::PromptBatchEncoding>& promptBatch)
{
    auto prepared = prepareSampleGroup(group);
    printSamplingHeader(group, prepared);

    auto start = Clock::now();
    auto itemsSpan = std::span<const SA3Sampler::BatchSampleItem> {
        prepared.items.data(), prepared.items.getSize()};
    auto samplingSettings = makeGroupSamplingSettings(group);

    auto latents = SA3Sampler::pingpongSampleBatch(
        *context.model.weights,
        {.crossAttnContext = promptBatch->embeddings,
         .items = itemsSpan,
         .promptRowsPerItem = SA3TextEncoder::SA3TextEncoderModel::maxLength},
        samplingSettings,
        context.device);

    std::printf("Sampling took %.2fs\n", secondsSince(start));

    if (group.entries.size() == singleClipCount)
    {
        group.entries.front().request->afterSampling(*context.model.weights,
                                                     promptBatch->embeddings,
                                                     prepared.latentLengths.front());
    }

    if (group.releaseModelParts)
    {
        context.model.weights.reset();
        promptBatch.reset();
    }

    return SampledGroupLatents {
        .latents = std::move(latents),
        .sampleCounts = std::move(prepared.sampleCounts),
    };
}

void decodeGroupClips(BatchExecutionContext& context,
                      const RequestStepGroup& group,
                      SampledGroupLatents& sampled)
{
    auto itemCount = group.entries.size();

    if (itemCount == singleClipCount)
    {
        std::printf("Decoding audio...\n");
    }
    else
    {
        std::printf("Decoding %d clips...\n", itemCount);
    }

    auto start = Clock::now();

    for (auto index = 0; index < itemCount; ++index)
    {
        auto waveform = context.model.decoder->decode(
            sampled.latents[index], sampled.sampleCounts[index], context.device);
        sampled.latents[index] = Tensor {};
        StorageReuse::recycle(context.device);
        context.onClipDecoded(group.entries[index].originalIndex,
                              std::move(waveform));
    }

    std::printf("Decoding took %.2fs\n", secondsSince(start));
}

FilePath requireCheckpointFile(const FilePath& directory,
                               std::string_view relativePath)
{
    const auto path = directory / relativePath;

    if (!Files::isFile(path))
    {
        throw std::runtime_error {"Missing checkpoint file: " + path.str()};
    }

    return path;
}

void executeStepGroup(BatchExecutionContext& context, const RequestStepGroup& group)
{
    auto promptBatch = encodeGroupPrompts(context, group);
    auto sampled = sampleGroupLatents(context, group, promptBatch);
    promptBatch.reset();
    StorageReuse::recycle(context.device);
    decodeGroupClips(context, group, sampled);
}
} // namespace

CheckpointFiles fetchCheckpoints(const SA3Checkpoints::Repo& repo)
{
    auto files = CheckpointFiles {};

    files.model =
        SA3Checkpoints::fetch(repo, std::string {modelCheckpointRelativePath});
    files.tokenizer =
        SA3Checkpoints::fetch(repo, std::string {tokenizerCheckpointRelativePath});
    files.textEncoder =
        SA3Checkpoints::fetch(repo, std::string {textEncoderCheckpointRelativePath});

    return files;
}

CheckpointFiles resolveCheckpointsFromDirectory(const FilePath& directory)
{
    return CheckpointFiles {
        .model = requireCheckpointFile(directory, modelCheckpointRelativePath),
        .tokenizer =
            requireCheckpointFile(directory, tokenizerCheckpointRelativePath),
        .textEncoder =
            requireCheckpointFile(directory, textEncoderCheckpointRelativePath),
    };
}

std::unique_ptr<Model> load(const CheckpointFiles& files,
                            const std::string& modelName,
                            Device& device,
                            const LoadedPart& onLoaded)
{
    auto isMedium = modelName == "medium";
    auto model = std::make_unique<Model>();

    auto ditConfig =
        isMedium ? SA3DiT::DiTConfig::medium() : SA3DiT::DiTConfig::smallMusic();
    auto codecConfig =
        isMedium ? SA3Codec::CodecConfig::sameL() : SA3Codec::CodecConfig::sameS();

    auto start = Clock::now();

    // Started before the weights rather than after them. Parsing the 33 MB
    // vocabulary is the largest single piece of the text encoder's load and
    // touches no device, so it runs on a thread of its own while the DiT
    // weights come off the disk and onto the GPU, and is waited for below.
    auto tokenizer =
        std::async(std::launch::async,
                   [path = files.tokenizer.str()]
                   { return SA3TextEncoder::BpeTokenizer::load(path); });

    model->file = SafetensorsFile::open(files.model);

    if (!model->file.has_value())
    {
        std::fprintf(
            stderr, "Could not open checkpoint at %s\n", files.model.str().c_str());
        return nullptr;
    }

    auto& file = model->file;

    std::printf("Loading DiT weights (%s)...\n", modelName.c_str());
    start = Clock::now();
    model->weights = SA3DiT::loadWeights(*file, ditConfig, device);
    std::printf("DiT weights took %.2fs\n", secondsSince(start));
    onLoaded("DiT");

    std::printf("Loading SAME decoder...\n");
    start = Clock::now();
    model->decoder = SA3Codec::SameDecoder::loadFromSafetensors(
        *file, codecConfig, "pretransform.model", device);
    std::printf("Decoder took %.2fs\n", secondsSince(start));
    onLoaded("decoder");

    std::printf("Loading T5Gemma text encoder...\n");
    start = Clock::now();
    model->textEncoder = SA3TextEncoder::SA3TextEncoderModel::load(
        tokenizer.get(), files.textEncoder.str(), *file, device);

    if (!model->textEncoder.has_value())
    {
        std::fprintf(stderr, "Could not load the text encoder.\n");
        return nullptr;
    }

    std::printf("Text encoder took %.2fs\n", secondsSince(start));
    onLoaded("text encoder");

    return model;
}

void generateBatch(Model& model,
                   std::span<const Request> requests,
                   Device& device,
                   const ClipDecodedCallback& onClipDecoded)
{
    if (requests.empty())
    {
        return;
    }

    auto storageReuse = StorageReuse {device, generationScratchBudgetBytes};
    auto context = BatchExecutionContext {model, device, onClipDecoded};
    auto groups = partitionRequestsBySamplerSteps(requests);

    for (const auto& group: groups)
    {
        executeStepGroup(context, group);
    }
}

Vector<SA3Codec::StereoWaveform>
    generateBatch(Model& model, std::span<const Request> requests, Device& device)
{
    auto outputs = Vector<SA3Codec::StereoWaveform> {};
    outputs.resize(static_cast<int>(requests.size()));

    generateBatch(model,
                  requests,
                  device,
                  [&](std::size_t index, SA3Codec::StereoWaveform waveform)
                  { outputs[static_cast<int>(index)] = std::move(waveform); });

    return outputs;
}

SA3Codec::StereoWaveform
    generate(Model& model, const Request& request, Device& device)
{
    auto singleRequest = std::span<const Request> {&request, singleClipCount};
    auto waveforms = generateBatch(model, singleRequest, device);
    return std::move(waveforms.front());
}

std::uint64_t deriveBatchSeed(BatchSeedOrigin origin)
{
    if (origin.itemOffset <= 0)
    {
        return origin.baseSeed;
    }

    auto offset = static_cast<std::uint64_t>(origin.itemOffset);
    return mixSplitMix64(origin.baseSeed + offset * splitMix64Gamma);
}

int latentLengthFor(int sampleCount)
{
    return (sampleCount + downsamplingRatio - 1) / downsamplingRatio;
}
} // namespace eacp::SA3Pipeline
