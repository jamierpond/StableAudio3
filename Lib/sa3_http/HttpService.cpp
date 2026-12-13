#include "HttpService.h"
#include "WavPack.h"

#include <eacp/GPU/Device/Device.h>
#include <eacp/Network/HTTPServer/ResponseBuilders.h>
#include <sa3_ml/Tensor/StorageReuse.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>

namespace eacp::SA3Http
{
namespace
{
constexpr auto httpStatusOk = 200;
constexpr auto httpStatusBadRequest = 400;
constexpr auto httpStatusInternalServerError = 500;
constexpr auto httpStatusServiceUnavailable = 503;

constexpr auto minimumHttpThreadPoolSize = 32;
constexpr auto threadPoolPerBatchMultiplier = 2;
constexpr auto minimumClipCount = 1;
constexpr auto minimumSamplerSteps = 1;
constexpr auto upperSeedWordBitShift = 32u;
constexpr auto serverScratchBudgetBytes = 8ll * 1024 * 1024 * 1024;
constexpr auto healthBodyText = std::string_view {"ok\n"};

struct ClipExpansionSlot
{
    int clipIndex = 0;
    std::uint64_t fallbackBaseSeed = 0;
};

struct ParsedGeneratePlan
{
    std::optional<EA::Vector<SA3Pipeline::Request>> requests;
    std::string errorMessage;
};

struct BatchCollectionOutcome
{
    std::optional<EA::Vector<SA3Codec::StereoWaveform>> waveforms;
    int errorStatusCode = 0;
    std::string errorMessage;
};

struct WorkerOwnedPipelineState
{
    GPU::Device device;
    std::optional<ML::StorageReuse> scratchPool;
    OwningPointer<SA3Pipeline::Model> model;
};

int resolveHttpThreadPoolSize(const HttpServiceConfig& config)
{
    if (config.httpThreadPoolSize > 0)
    {
        return config.httpThreadPoolSize;
    }

    return std::max(minimumHttpThreadPoolSize,
                    config.batcher.maxBatchSize * threadPoolPerBatchMultiplier);
}

HTTP::ServerOptions buildHttpServerOptions(const HttpServiceConfig& config)
{
    return HTTP::ServerOptions {
        .threading = HTTP::ServerThreadingMode::ThreadPool,
        .threadPoolSize = resolveHttpThreadPoolSize(config),
        .bindTo = config.bindTo,
    };
}

HTTP::Response buildErrorResponse(int statusCode, const std::string& message)
{
    return HTTP::makePlainTextResponse(statusCode, message);
}

HTTP::Response buildHealthResponse()
{
    return HTTP::makePlainTextResponse(httpStatusOk, std::string {healthBodyText});
}

bool hasAllNonEmptyStrings(const EA::Vector<std::string>& strings)
{
    for (const auto& entry: strings)
    {
        if (entry.empty())
        {
            return false;
        }
    }

    return true;
}

bool hasPromptText(const GenerateRequestBody& body)
{
    if (!body.prompts.empty())
    {
        return hasAllNonEmptyStrings(body.prompts);
    }

    return !body.prompt.empty();
}

bool isValidPositiveDuration(float durationSeconds)
{
    return std::isfinite(durationSeconds) && durationSeconds > 0.0f;
}

bool isValidClipDuration(float durationSeconds)
{
    return isValidPositiveDuration(durationSeconds)
           && durationSeconds <= maxClipDurationSeconds;
}

int calculateResolvedClipCount(const GenerateRequestBody& body)
{
    const auto explicitBatch = body.batch.value_or(minimumClipCount);
    return std::max({minimumClipCount, body.prompts.size(), explicitBatch});
}

std::string validateBatchCountFields(const GenerateRequestBody& body,
                                     const HttpServiceConfig& config)
{
    if (body.batch.has_value())
    {
        if (*body.batch < minimumClipCount)
        {
            return "batch must be at least 1";
        }

        if (*body.batch > config.maxClipsPerRequest)
        {
            return "batch exceeds maxClipsPerRequest";
        }
    }

    if (calculateResolvedClipCount(body) > config.maxClipsPerRequest)
    {
        return "Requested clip count exceeds maxClipsPerRequest";
    }

    return {};
}

std::string validateGenerateRequestBody(const GenerateRequestBody& body,
                                        const HttpServiceConfig& config)
{
    if (!hasPromptText(body))
    {
        return "Request must provide a non-empty prompt or prompts array";
    }

    if (const auto batchError = validateBatchCountFields(body, config);
        !batchError.empty())
    {
        return batchError;
    }

    const auto durationSeconds = body.seconds.value_or(defaultClipDurationSeconds);

    if (!isValidClipDuration(durationSeconds))
    {
        return "seconds must be finite, positive, and at most 60";
    }

    const auto hasInvalidTotal = body.secondsTotal.has_value()
                                 && !isValidPositiveDuration(*body.secondsTotal);

    if (hasInvalidTotal)
    {
        return "secondsTotal must be finite and positive";
    }

    const auto samplerSteps = body.samplerSteps.value_or(config.defaultSamplerSteps);

    if (samplerSteps < minimumSamplerSteps)
    {
        return "samplerSteps must be at least 1";
    }

    return {};
}

std::uint64_t drawRandomSeed64()
{
    auto randomDevice = std::random_device {};
    const auto highWord = static_cast<std::uint64_t>(randomDevice());
    const auto lowWord = static_cast<std::uint64_t>(randomDevice());
    return (highWord << upperSeedWordBitShift) | lowWord;
}

std::string resolvePromptForClip(const GenerateRequestBody& body,
                                 ClipExpansionSlot slot)
{
    if (body.prompts.empty())
    {
        return body.prompt;
    }

    if (slot.clipIndex < body.prompts.size())
    {
        return body.prompts[slot.clipIndex];
    }

    return body.prompts.back();
}

std::uint64_t resolveSeedForClip(const GenerateRequestBody& body,
                                 ClipExpansionSlot slot)
{
    if (!body.seeds.empty())
    {
        if (slot.clipIndex < body.seeds.size())
        {
            return body.seeds[slot.clipIndex];
        }

        const auto lastExplicitIndex = body.seeds.size() - 1;
        return SA3Pipeline::deriveBatchSeed(
            {.baseSeed = body.seeds.back(),
             .itemOffset = slot.clipIndex - lastExplicitIndex});
    }

    return SA3Pipeline::deriveBatchSeed(
        {.baseSeed = slot.fallbackBaseSeed, .itemOffset = slot.clipIndex});
}

EA::Vector<SA3Pipeline::Request>
    expandGenerateRequests(const GenerateRequestBody& body,
                           const HttpServiceConfig& config)
{
    const auto clipCount = calculateResolvedClipCount(body);
    const auto durationSeconds = body.seconds.value_or(defaultClipDurationSeconds);
    const auto samplerSteps = body.samplerSteps.value_or(config.defaultSamplerSteps);
    const auto fallbackBaseSeed =
        body.seeds.empty() ? body.seed.value_or(drawRandomSeed64()) : 0ull;

    auto requests = EA::Vector<SA3Pipeline::Request> {};
    requests.reserve(clipCount);

    for (auto clipIndex = 0; clipIndex < clipCount; ++clipIndex)
    {
        const auto slot = ClipExpansionSlot {
            .clipIndex = clipIndex,
            .fallbackBaseSeed = fallbackBaseSeed,
        };
        auto request = SA3Pipeline::Request {};
        request.prompt = resolvePromptForClip(body, slot);
        request.seconds = durationSeconds;
        request.conditioningSeconds = body.secondsTotal;
        request.seed = resolveSeedForClip(body, slot);
        request.samplerSteps = samplerSteps;
        requests.add(std::move(request));
    }

    return requests;
}

ParsedGeneratePlan parseGenerateRequest(const HTTP::Request& httpRequest,
                                        const HttpServiceConfig& config)
{
    if (httpRequest.body.empty())
    {
        return {.requests = std::nullopt,
                .errorMessage = "Request body must not be empty"};
    }

    auto parsedJson = Miro::JSON {};

    try
    {
        parsedJson = Miro::Json::parse(httpRequest.body);
    }
    catch (const std::exception& error)
    {
        return {.requests = std::nullopt, .errorMessage = error.what()};
    }

    if (!parsedJson.isObject())
    {
        return {.requests = std::nullopt,
                .errorMessage = "Request body must be a JSON object"};
    }

    auto requestBody = GenerateRequestBody {};
    Miro::fromJSON(requestBody, parsedJson);

    if (const auto validationError =
            validateGenerateRequestBody(requestBody, config);
        !validationError.empty())
    {
        return {.requests = std::nullopt, .errorMessage = validationError};
    }

    return {.requests = expandGenerateRequests(requestBody, config),
            .errorMessage = {}};
}

void cancelTicketsFromIndex(EA::Vector<SA3Pipeline::BatchTicket>& tickets,
                            int startIndex)
{
    for (auto index = startIndex; index < tickets.size(); ++index)
    {
        tickets[index].cancel();
    }
}

BatchCollectionOutcome
    waitForSubmittedTickets(EA::Vector<SA3Pipeline::BatchTicket>& tickets)
{
    auto waveforms = EA::Vector<SA3Codec::StereoWaveform> {};
    waveforms.reserve(tickets.size());

    for (auto index = 0; index < tickets.size(); ++index)
    {
        try
        {
            waveforms.add(tickets[index].wait());
        }
        catch (const SA3Pipeline::BatcherStoppedError& error)
        {
            cancelTicketsFromIndex(tickets, index + 1);
            return {.waveforms = std::nullopt,
                    .errorStatusCode = httpStatusServiceUnavailable,
                    .errorMessage = error.what()};
        }
        catch (const std::exception& error)
        {
            cancelTicketsFromIndex(tickets, index + 1);
            return {.waveforms = std::nullopt,
                    .errorStatusCode = httpStatusInternalServerError,
                    .errorMessage = error.what()};
        }
    }

    return {
        .waveforms = std::move(waveforms), .errorStatusCode = 0, .errorMessage = {}};
}

BatchCollectionOutcome
    submitAndCollectWaveforms(SA3Pipeline::Batcher& batcher,
                              std::span<const SA3Pipeline::Request> requests)
{
    auto tickets = EA::Vector<SA3Pipeline::BatchTicket> {};
    tickets.reserve(static_cast<int>(requests.size()));

    try
    {
        for (const auto& request: requests)
        {
            tickets.add(batcher.submit(request));
        }
    }
    catch (const SA3Pipeline::QueueFullError& error)
    {
        cancelTicketsFromIndex(tickets, 0);
        return {.waveforms = std::nullopt,
                .errorStatusCode = httpStatusServiceUnavailable,
                .errorMessage = error.what()};
    }
    catch (const SA3Pipeline::BatcherStoppedError& error)
    {
        cancelTicketsFromIndex(tickets, 0);
        return {.waveforms = std::nullopt,
                .errorStatusCode = httpStatusServiceUnavailable,
                .errorMessage = error.what()};
    }

    return waitForSubmittedTickets(tickets);
}

HTTP::Response
    buildWavPackSuccessResponse(std::span<const SA3Pipeline::Request> requests,
                                std::span<const SA3Codec::StereoWaveform> waveforms)
{
    auto packedClips = EA::Vector<PackedWavClip> {};
    packedClips.reserve(static_cast<int>(waveforms.size()));

    for (auto index = std::size_t {0}; index < waveforms.size(); ++index)
    {
        packedClips.add(encodeWaveformToPackedClip(
            waveforms[index], SA3Pipeline::sampleRate, requests[index].seed));
    }

    const auto clipsSpan =
        std::span<const PackedWavClip> {packedClips.data(), packedClips.getSize()};
    const auto gzipped = packWavArrayGzip(clipsSpan);

    auto response = HTTP::Response {};
    response.statusCode = httpStatusOk;
    response.setContent(std::string {reinterpret_cast<const char*>(gzipped.data()),
                                     gzipped.getSize()},
                        std::string {wavPackGzipContentType});
    response.setHeader("X-Clip-Count", std::to_string(packedClips.size()));
    response.setHeader("X-Base-Seed", std::to_string(requests.front().seed));
    return response;
}

SA3Pipeline::BatchRunnerFactory
    makeExternalModelRunnerFactory(SA3Pipeline::Model& model, GPU::Device& device)
{
    return [&model, &device]() -> SA3Pipeline::BatchRunner
    {
        auto scratchPool =
            std::make_shared<ML::StorageReuse>(device, serverScratchBudgetBytes);
        return [&model, &device, scratchPool](
                   std::span<const SA3Pipeline::Request> requests,
                   const SA3Pipeline::ResultEmitter& emitResult)
        { SA3Pipeline::executeModelBatch(model, device, requests, emitResult); };
    };
}

SA3Pipeline::BatchRunnerFactory makeCheckpointWorkerRunnerFactory(
    const SA3Pipeline::CheckpointFiles& checkpoints, std::string modelName)
{
    return
        [checkpoints, modelName = std::move(modelName)]() -> SA3Pipeline::BatchRunner
    {
        // GPU::Device binds ownership to the worker thread that constructs it.
        auto state = std::make_shared<WorkerOwnedPipelineState>();

        if (!state->device.isValid())
        {
            throw std::runtime_error {
                "Could not create GPU device on HTTP batcher worker"};
        }

        state->scratchPool.emplace(state->device, serverScratchBudgetBytes);
        state->model = SA3Pipeline::load(checkpoints, modelName, state->device);

        if (state->model == nullptr)
        {
            throw std::runtime_error {
                "Could not load Stable Audio 3 model on HTTP batcher worker"};
        }

        return [state](std::span<const SA3Pipeline::Request> requests,
                       const SA3Pipeline::ResultEmitter& emitResult)
        {
            SA3Pipeline::executeModelBatch(
                *state->model, state->device, requests, emitResult);
        };
    };
}
} // namespace

HttpService::HttpService(SA3Pipeline::BatchRunner runner,
                         HttpServiceConfig configToUse)
    : config(configToUse)
    , batcher(std::move(runner), config.batcher)
    , server(buildHttpServerOptions(config))
{
    registerRoutes();
}

HttpService::HttpService(SA3Pipeline::BatchRunnerFactory makeRunnerOnWorker,
                         HttpServiceConfig configToUse)
    : config(configToUse)
    , batcher(std::move(makeRunnerOnWorker), config.batcher)
    , server(buildHttpServerOptions(config))
{
    registerRoutes();
}

HttpService::HttpService(SA3Pipeline::Model& model,
                         GPU::Device& device,
                         HttpServiceConfig configToUse)
    : HttpService(makeExternalModelRunnerFactory(model, device), configToUse)
{
}

HttpService::HttpService(const SA3Pipeline::CheckpointFiles& checkpoints,
                         std::string modelName,
                         HttpServiceConfig configToUse)
    : HttpService(
          makeCheckpointWorkerRunnerFactory(checkpoints, std::move(modelName)),
          configToUse)
{
}

HttpService::~HttpService()
{
    stop();
}

bool HttpService::listen(int port)
{
    return server.listen(port);
}

int HttpService::boundPort() const
{
    return server.boundPort();
}

void HttpService::stop()
{
    batcher.stop();
    server.stop();
}

void HttpService::registerRoutes()
{
    auto healthHandler = [](const HTTP::Request&) { return buildHealthResponse(); };
    auto generateHandler = [this](const HTTP::Request& httpRequest)
    { return handleGenerateRoute(httpRequest); };

    server.get("/health", healthHandler);
    server.get("/v1/health", healthHandler);
    server.post("/generate", generateHandler);
    server.post("/v1/generate", generateHandler);
}

HTTP::Response HttpService::handleGenerateRoute(const HTTP::Request& httpRequest)
{
    const auto plan = parseGenerateRequest(httpRequest, config);

    if (!plan.requests.has_value())
    {
        return buildErrorResponse(httpStatusBadRequest, plan.errorMessage);
    }

    const auto requestsSpan = std::span<const SA3Pipeline::Request> {
        plan.requests->data(), plan.requests->getSize()};
    const auto outcome = submitAndCollectWaveforms(batcher, requestsSpan);

    if (!outcome.waveforms.has_value())
    {
        return buildErrorResponse(outcome.errorStatusCode, outcome.errorMessage);
    }

    const auto waveformsSpan = std::span<const SA3Codec::StereoWaveform> {
        outcome.waveforms->data(), outcome.waveforms->getSize()};
    return buildWavPackSuccessResponse(requestsSpan, waveformsSpan);
}
} // namespace eacp::SA3Http
