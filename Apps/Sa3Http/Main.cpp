#include <sa3_http/HttpService.h>
#include <sa3_pipeline/Pipeline.h>

#include <eacp/Core/Threads/EventLoop.h>
#include <eacp/Core/Threads/Timer.h>
#include <eacp/Core/Utils/Time.h>

#include <array>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <string_view>

using namespace eacp;

namespace
{
constexpr auto defaultListenPort = 8080;
constexpr auto minimumListenPort = 0;
constexpr auto maximumListenPort = 65535;
constexpr auto automaticThreadCount = 0;
constexpr auto shutdownSignalPollInterval = Time::MS {50};
constexpr auto loopbackHostAddress = std::string_view {"127.0.0.1"};
constexpr auto wildcardHostAddress = std::string_view {"0.0.0.0"};

volatile std::sig_atomic_t receivedShutdownSignal = 0;

void handleShutdownSignal(int signalNumber)
{
    receivedShutdownSignal = signalNumber;
}

struct ServerCommandOptions
{
    int port = defaultListenPort;
    std::string bindMode = "loopback";
    std::string modelName = "small";
    int maxBatchSize = SA3Http::defaultHttpMaxBatchSize;
    int maxWaitMilliseconds = SA3Http::defaultHttpMaxWaitMilliseconds;
    int maxQueueDepth = SA3Http::defaultHttpMaxQueueDepth;
    int samplerSteps = SA3Http::defaultHttpSamplerSteps;
    int httpThreads = automaticThreadCount;
    bool hasParseFailure = false;
};

struct CommandArgumentView
{
    int count = 0;
    char** values = nullptr;
};

struct OptionValueText
{
    std::string_view rawText;
};

bool assignParsedInteger(int& destination, OptionValueText text)
{
    auto parsedValue = 0;
    const auto* begin = text.rawText.data();
    const auto* end = begin + text.rawText.size();
    const auto result = std::from_chars(begin, end, parsedValue);

    if (result.ec != std::errc {} || result.ptr != end)
    {
        return false;
    }

    destination = parsedValue;
    return true;
}

void setIntegerOption(ServerCommandOptions& options,
                      int& field,
                      OptionValueText text)
{
    if (!assignParsedInteger(field, text))
    {
        options.hasParseFailure = true;
    }
}

using ServerOptionUpdater = void (*)(ServerCommandOptions& options,
                                     OptionValueText value);

struct ServerOptionSpec
{
    std::string_view flagName;
    ServerOptionUpdater apply;
};

constexpr auto serverOptionTable = std::to_array<ServerOptionSpec>({
    {"--port",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.port, value); }},
    {"--bind",
     [](ServerCommandOptions& options, OptionValueText value)
     { options.bindMode = std::string {value.rawText}; }},
    {"--model",
     [](ServerCommandOptions& options, OptionValueText value)
     { options.modelName = std::string {value.rawText}; }},
    {"--max-batch-size",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.maxBatchSize, value); }},
    {"--max-wait-ms",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.maxWaitMilliseconds, value); }},
    {"--max-queue-depth",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.maxQueueDepth, value); }},
    {"--samplerSteps",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.samplerSteps, value); }},
    {"--sampler-steps",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.samplerSteps, value); }},
    {"--threads",
     [](ServerCommandOptions& options, OptionValueText value)
     { setIntegerOption(options, options.httpThreads, value); }},
});

std::optional<ServerOptionSpec> findServerOptionSpec(std::string_view flagName)
{
    for (const auto& spec: serverOptionTable)
    {
        if (spec.flagName == flagName)
        {
            return spec;
        }
    }

    return std::nullopt;
}

ServerCommandOptions parseServerCommandOptions(CommandArgumentView arguments)
{
    auto options = ServerCommandOptions {};

    for (auto index = 1; index < arguments.count; ++index)
    {
        const auto spec = findServerOptionSpec(arguments.values[index]);

        if (!spec.has_value())
        {
            options.hasParseFailure = true;
            continue;
        }

        if (index + 1 >= arguments.count)
        {
            options.hasParseFailure = true;
            break;
        }

        spec->apply(options, {arguments.values[++index]});
    }

    return options;
}

bool isValidPortNumber(int portNumber)
{
    return portNumber >= minimumListenPort && portNumber <= maximumListenPort;
}

bool isSupportedModelChoice(std::string_view modelName)
{
    return modelName == "small" || modelName == "medium";
}

bool isSupportedBindMode(std::string_view bindMode)
{
    return bindMode == "loopback" || bindMode == "any";
}

bool hasValidBatcherLimits(const ServerCommandOptions& options)
{
    if (options.maxBatchSize <= 0 || options.maxQueueDepth <= 0)
    {
        return false;
    }

    if (options.maxWaitMilliseconds < 0 || options.samplerSteps <= 0)
    {
        return false;
    }

    return options.httpThreads >= 0;
}

bool validateServerCommandOptions(const ServerCommandOptions& options)
{
    if (options.hasParseFailure)
    {
        std::fprintf(stderr, "Invalid or incomplete command-line option.\n");
        return false;
    }

    if (!isSupportedModelChoice(options.modelName))
    {
        std::fprintf(stderr, "--model must be small or medium.\n");
        return false;
    }

    if (!isSupportedBindMode(options.bindMode))
    {
        std::fprintf(stderr, "--bind must be loopback or any.\n");
        return false;
    }

    if (!isValidPortNumber(options.port))
    {
        std::fprintf(stderr, "--port must be between 0 and 65535.\n");
        return false;
    }

    if (!hasValidBatcherLimits(options))
    {
        std::fprintf(stderr,
                     "Batch size, queue depth, and sampler steps must be positive; "
                     "wait milliseconds and threads must be non-negative.\n");
        return false;
    }

    return true;
}

const SA3Checkpoints::Repo&
    selectCheckpointRepository(const ServerCommandOptions& options)
{
    if (options.modelName == "medium")
    {
        return SA3Checkpoints::medium;
    }

    return SA3Checkpoints::smallMusic;
}

BindInterface resolveBindInterface(const ServerCommandOptions& options)
{
    if (options.bindMode == "any")
    {
        return BindInterface::any;
    }

    return BindInterface::loopback;
}

std::string_view resolveDisplayHost(const ServerCommandOptions& options)
{
    if (options.bindMode == "any")
    {
        return wildcardHostAddress;
    }

    return loopbackHostAddress;
}

SA3Http::HttpServiceConfig
    buildHttpServiceConfig(const ServerCommandOptions& options)
{
    return SA3Http::HttpServiceConfig {
        .batcher =
            SA3Pipeline::BatcherSettings {
                .maxBatchSize = options.maxBatchSize,
                .maxWait = Time::MS {options.maxWaitMilliseconds},
                .maxQueueDepth = options.maxQueueDepth,
            },
        .defaultSamplerSteps = options.samplerSteps,
        .httpThreadPoolSize = options.httpThreads,
        .bindTo = resolveBindInterface(options),
    };
}

void installShutdownSignalHandlers()
{
    receivedShutdownSignal = 0;
    std::signal(SIGINT, handleShutdownSignal);
    std::signal(SIGTERM, handleShutdownSignal);
}

int runHttpServerProcess(const ServerCommandOptions& options)
{
    const auto checkpoints =
        SA3Pipeline::fetchCheckpoints(selectCheckpointRepository(options));
    auto service = SA3Http::HttpService {
        checkpoints, options.modelName, buildHttpServiceConfig(options)};

    if (!service.listen(options.port))
    {
        std::fprintf(
            stderr, "Could not bind HTTP server on port %d.\n", options.port);
        return 1;
    }

    const auto hostText = resolveDisplayHost(options);
    std::printf(
        "Sa3Http listening on http://%.*s:%d (model %s, max batch %d, max wait "
        "%dms)\n",
        static_cast<int>(hostText.size()),
        hostText.data(),
        service.boundPort(),
        options.modelName.c_str(),
        options.maxBatchSize,
        options.maxWaitMilliseconds);
    std::fflush(stdout);

    installShutdownSignalHandlers();
    auto signalWatchTimer = Threads::Timer {[]
                                            {
                                                if (receivedShutdownSignal != 0)
                                                {
                                                    Threads::stopEventLoop();
                                                }
                                            },
                                            shutdownSignalPollInterval};

    Threads::runEventLoop();
    service.stop();
    return 0;
}
} // namespace

int main(int argc, char** argv)
{
    const auto options = parseServerCommandOptions({argc, argv});

    if (!validateServerCommandOptions(options))
    {
        return 1;
    }

    try
    {
        return runHttpServerProcess(options);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
