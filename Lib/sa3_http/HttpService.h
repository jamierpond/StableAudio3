#pragma once

#include <sa3_pipeline/Batcher.h>
#include <sa3_pipeline/Pipeline.h>

#include <eacp/Core/Utils/Time.h>
#include <eacp/Network/HTTPServer/HttpServer.h>
#include <ea_data_structures/Structures/Vector.h>
#include <Miro/Reflect.h>

#include <cstdint>
#include <optional>
#include <string>

namespace eacp::SA3Http
{
inline constexpr auto defaultHttpMaxBatchSize = 8;
inline constexpr auto defaultHttpMaxWaitMilliseconds = 25;
inline constexpr auto defaultHttpMaxQueueDepth = 64;
inline constexpr auto defaultHttpSamplerSteps = 8;
inline constexpr auto defaultMaxClipsPerRequest = 64;
inline constexpr auto defaultClipDurationSeconds = 8.0f;
inline constexpr auto maxClipDurationSeconds = 60.0f;

using BatcherConfig = SA3Pipeline::BatcherSettings;

struct GenerateRequestBody
{
    std::string prompt;
    EA::Vector<std::string> prompts;
    std::optional<int> batch;
    std::optional<float> seconds;
    std::optional<float> secondsTotal;
    std::optional<std::uint64_t> seed;
    EA::Vector<std::uint64_t> seeds;
    std::optional<int> samplerSteps;

    MIRO_REFLECT_MEMBERS(prompt,
                         "prompt",
                         prompts,
                         "prompts",
                         batch,
                         "batch",
                         seconds,
                         "seconds",
                         secondsTotal,
                         "secondsTotal",
                         seed,
                         "seed",
                         seeds,
                         "seeds",
                         samplerSteps,
                         "samplerSteps");
};

struct HttpServiceConfig
{
    SA3Pipeline::BatcherSettings batcher {
        .maxBatchSize = defaultHttpMaxBatchSize,
        .maxWait = Time::MS {defaultHttpMaxWaitMilliseconds},
        .maxQueueDepth = defaultHttpMaxQueueDepth,
    };
    int defaultSamplerSteps = defaultHttpSamplerSteps;
    int maxClipsPerRequest = defaultMaxClipsPerRequest;
    int httpThreadPoolSize = 0;
    BindInterface bindTo = BindInterface::loopback;
};

class HttpService
{
public:
    explicit HttpService(SA3Pipeline::BatchRunner runner,
                         HttpServiceConfig configToUse = {});
    explicit HttpService(SA3Pipeline::BatchRunnerFactory makeRunnerOnWorker,
                         HttpServiceConfig configToUse = {});
    HttpService(SA3Pipeline::Model& model,
                GPU::Device& device,
                HttpServiceConfig configToUse = {});
    HttpService(const SA3Pipeline::CheckpointFiles& checkpoints,
                std::string modelName,
                HttpServiceConfig configToUse = {});
    ~HttpService();

    HttpService(const HttpService&) = delete;
    HttpService& operator=(const HttpService&) = delete;

    bool listen(int port);
    [[nodiscard]] int boundPort() const;
    void stop();

private:
    void registerRoutes();
    HTTP::Response handleGenerateRoute(const HTTP::Request& httpRequest);

    HttpServiceConfig config;
    SA3Pipeline::Batcher batcher;
    HTTP::Server server;
};
} // namespace eacp::SA3Http
