#include <sa3_http/HttpService.h>
#include <sa3_pipeline/Pipeline.h>

#include <eacp/Core/Threads/EventLoop.h>
#include <eacp/Core/Threads/Timer.h>
#include <eacp/Core/Utils/Time.h>

#include <algorithm>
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
    std::optional<std::string> checkpointDirectory;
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

struct OptionToken
{
    std::string_view text;
};

using IntegerOptionMember = int ServerCommandOptions::*;

void parseIntegerIntoMember(ServerCommandOptions& options,
                            IntegerOptionMember member,
                            OptionToken valueToken)
{
    auto parsedValue = 0;
    const auto* begin = valueToken.text.data();
    const auto* end = begin + valueToken.text.size();
    const auto result = std::from_chars(begin, end, parsedValue);

    if (result.ec != std::errc {} || result.ptr != end)
    {
        options.hasParseFailure = true;
        return;
    }

    options.*member = parsedValue;
}

using ServerOptionUpdater = void (*)(ServerCommandOptions& options,
                                     OptionToken value);

struct ServerOptionSpec
{
    std::string_view flagName;
    ServerOptionUpdater apply;
};

constexpr auto serverOptionTable = std::to_array<ServerOptionSpec>({
    {"--port",
     [](ServerCommandOptions& options, OptionToken value)
     { parseIntegerIntoMember(options, &ServerCommandOptions::port, value); }},
    {"--bind",
     [](ServerCommandOptions& options, OptionToken value)
     { options.bindMode = std::string {value.text}; }},
    {"--model",
     [](ServerCommandOptions& options, OptionToken value)
     { options.modelName = std::string {value.text}; }},
    {"--checkpoint-dir",
     [](ServerCommandOptions& options, OptionToken value)
     { options.checkpointDirectory = std::string {value.text}; }},
    {"--max-batch-size",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(options, &ServerCommandOptions::maxBatchSize, value);
     }},
    {"--max-wait-ms",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(
             options, &ServerCommandOptions::maxWaitMilliseconds, value);
     }},
    {"--max-queue-depth",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(
             options, &ServerCommandOptions::maxQueueDepth, value);
     }},
    {"--samplerSteps",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(options, &ServerCommandOptions::samplerSteps, value);
     }},
    {"--sampler-steps",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(options, &ServerCommandOptions::samplerSteps, value);
     }},
    {"--threads",
     [](ServerCommandOptions& options, OptionToken value)
     {
         parseIntegerIntoMember(options, &ServerCommandOptions::httpThreads, value);
     }},
});

bool applyFlagWithValue(ServerCommandOptions& options,
                        OptionToken flagToken,
                        OptionToken valueToken)
{
    const auto matched =
        std::ranges::find_if(serverOptionTable,
                             [&](const ServerOptionSpec& spec)
                             { return spec.flagName == flagToken.text; });

    if (matched == serverOptionTable.end())
    {
        options.hasParseFailure = true;
        return false;
    }

    matched->apply(options, valueToken);
    return true;
}

ServerCommandOptions parseServerCommandOptions(CommandArgumentView arguments)
{
    auto options = ServerCommandOptions {};

    for (auto index = 1; index < arguments.count; ++index)
    {
        if (index + 1 >= arguments.count)
        {
            options.hasParseFailure = true;
            break;
        }

        const auto flagToken = OptionToken {arguments.values[index]};
        const auto valueToken = OptionToken {arguments.values[index + 1]};

        if (applyFlagWithValue(options, flagToken, valueToken))
        {
            ++index;
        }
    }

    return options;
}

bool hasValidPortNumber(const ServerCommandOptions& options)
{
    return options.port >= minimumListenPort && options.port <= maximumListenPort;
}

bool hasSupportedModelChoice(const ServerCommandOptions& options)
{
    return options.modelName == "small" || options.modelName == "medium";
}

bool hasSupportedBindMode(const ServerCommandOptions& options)
{
    return options.bindMode == "loopback" || options.bindMode == "any";
}

bool hasValidCheckpointDirectory(const ServerCommandOptions& options)
{
    return !options.checkpointDirectory.has_value()
           || !options.checkpointDirectory->empty();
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

    if (!hasSupportedModelChoice(options))
    {
        std::fprintf(stderr, "--model must be small or medium.\n");
        return false;
    }

    if (!hasValidCheckpointDirectory(options))
    {
        std::fprintf(stderr, "--checkpoint-dir must not be empty.\n");
        return false;
    }

    if (!hasSupportedBindMode(options))
    {
        std::fprintf(stderr, "--bind must be loopback or any.\n");
        return false;
    }

    if (!hasValidPortNumber(options))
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

SA3Pipeline::CheckpointFiles
    resolveServerCheckpoints(const ServerCommandOptions& options)
{
    if (options.checkpointDirectory.has_value())
    {
        return SA3Pipeline::resolveCheckpointsFromDirectory(
            FilePath {*options.checkpointDirectory});
    }

    return SA3Pipeline::fetchCheckpoints(selectCheckpointRepository(options));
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
    const auto checkpoints = resolveServerCheckpoints(options);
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
