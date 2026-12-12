#include "Checkpoints.h"

#include <eacp/Core/Utils/Environment.h>
#include <eacp/Core/Utils/Files.h>
#include <eacp/Core/Utils/Strings.h>
#include <eacp/Network/HTTP/Http.h>
#include <eacp/Network/OnlineResource/OnlineResource.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace eacp::SA3Checkpoints
{
namespace
{
constexpr auto bytesPerMegabyte = 1024.0 * 1024.0;
constexpr auto progressIntervalMilliseconds = 1000;
constexpr auto httpOkStatus = 200;

struct RepoPath
{
    const Repo& repo;
    std::string pathInRepo;
};

struct DownloadLabel
{
    std::string text;
};

struct BearerToken
{
    std::string value;
};

struct ByteCounts
{
    std::int64_t received = 0;
    std::int64_t total = -1;
};

std::string readHuggingFaceToken()
{
    if (auto fromEnvironment = Strings::trim(getEnvValue("HF_TOKEN"));
        !fromEnvironment.empty())
    {
        return fromEnvironment;
    }

    if (auto home = getEnvValue("HF_HOME"); !home.empty())
    {
        auto fromHome = Strings::trim(Files::readFile(FilePath {home} / "token"));

        if (!fromHome.empty())
            return fromHome;
    }

    return Strings::trim(Files::readFile(FilePath::homeDirectory() / ".cache"
                                         / "huggingface" / "token"));
}

void printByteProgress(const DownloadLabel& label, ByteCounts counts)
{
    auto receivedBytes = static_cast<double>(counts.received);
    auto totalBytes = static_cast<double>(counts.total);
    std::fprintf(stderr,
                 "%s: %.0f / %.0f MB\n",
                 label.text.c_str(),
                 receivedBytes / bytesPerMegabyte,
                 totalBytes / bytesPerMegabyte);
}

void printDownloadProgress(const DownloadLabel& label,
                           const OnlineResource::Progress& progress)
{
    if (progress.stage != OnlineResource::Progress::Stage::downloading)
        return;

    printByteProgress(label, {progress.bytesReceived, progress.totalBytes});
}

class ScopedProgressReporter
{
public:
    ScopedProgressReporter(DownloadLabel labelToUse,
                           const HTTP::DownloadProgress& progressToWatch)
        : label(std::move(labelToUse))
        , progress(progressToWatch)
        , worker([this](std::stop_token stopToken) { run(stopToken); })
    {
    }

    ~ScopedProgressReporter()
    {
        worker.request_stop();
        wake.notify_all();
    }

    ScopedProgressReporter(const ScopedProgressReporter&) = delete;
    ScopedProgressReporter& operator=(const ScopedProgressReporter&) = delete;

private:
    void run(std::stop_token stopToken)
    {
        auto interval = std::chrono::milliseconds {progressIntervalMilliseconds};
        auto lock = std::unique_lock {mutex};

        while (!wake.wait_for(
            lock, stopToken, interval, [&] { return stopToken.stop_requested(); }))
        {
            auto received = progress.bytesReceived.load();
            auto total = progress.totalBytes.load();

            if (received > 0)
                printByteProgress(label, {received, total});
        }
    }

    DownloadLabel label;
    const HTTP::DownloadProgress& progress;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::jthread worker;
};

FilePath buildRelativeRepoDirectory(const Repo& repo)
{
    auto folder = repo.id;
    folder.replace(folder.find('/'), 1, "--");

    return FilePath {"huggingface"} / folder / repo.revision;
}

FilePath findBundledCheckpoint(const RepoPath& target)
{
    auto resources = Files::resourcesDirectory();

    if (resources.empty())
        return {};

    auto path = resources / buildRelativeRepoDirectory(target.repo).str()
                / target.pathInRepo;

    return Files::isFile(path) ? path : FilePath {};
}

std::string buildCheckpointLabel(const RepoPath& target)
{
    return target.repo.id + "/" + target.pathInRepo;
}

std::string buildCheckpointUrl(const RepoPath& target)
{
    return "https://huggingface.co/" + target.repo.id + "/resolve/"
           + target.repo.revision + "/" + target.pathInRepo;
}

OnlineResource::Options buildDownloadOptions(const RepoPath& target)
{
    auto options = OnlineResource::Options {};
    options.info.name = buildCheckpointLabel(target);
    options.info.url = buildCheckpointUrl(target);
    options.directory =
        (directory(target.repo) / target.pathInRepo).parentDirectory();
    options.freshness = OnlineResource::Freshness::trust;
    options.progressInterval = Time::MS {progressIntervalMilliseconds};
    options.onProgress =
        [label = DownloadLabel {options.info.name}](const auto& progress)
    { printDownloadProgress(label, progress); };

    return options;
}

std::string describeHttpFailure(const HTTP::Response& response)
{
    if (!response.error.empty())
        return response.error;

    return "HTTP " + std::to_string(response.statusCode);
}

HTTP::Response downloadWithProgress(HTTP::Request request,
                                    const FilePath& partialPath,
                                    const DownloadLabel& label)
{
    auto progress = HTTP::DownloadProgress {};
    request.progress = &progress;

    auto reporter = ScopedProgressReporter {label, progress};
    return request.downloadTo(partialPath.str());
}

FilePath downloadAuthenticatedCheckpoint(const RepoPath& target,
                                         const BearerToken& token)
{
    auto destination = directory(target.repo) / target.pathInRepo;
    auto partialPath = FilePath {destination.str() + ".part"};
    auto label = DownloadLabel {buildCheckpointLabel(target)};

    if (!Files::createDirectories(destination.parentDirectory()))
    {
        throw std::runtime_error {"Could not create "
                                  + destination.parentDirectory().str()};
    }

    Files::removeAll(partialPath);

    auto request = HTTP::Request {buildCheckpointUrl(target)};
    request.headers["Authorization"] = "Bearer " + token.value;

    auto response = downloadWithProgress(std::move(request), partialPath, label);

    if (!response.error.empty() || response.statusCode != httpOkStatus)
    {
        Files::removeAll(partialPath);
        throw std::runtime_error {"Could not fetch " + label.text + ": "
                                  + describeHttpFailure(response)};
    }

    if (!Files::moveFile(partialPath, destination))
    {
        Files::removeAll(partialPath);
        throw std::runtime_error {"Could not move " + partialPath.str()
                                  + " into place"};
    }

    return destination;
}
} // namespace

FilePath directory(const Repo& repo)
{
    return FilePath::appSupportDirectory("", "StableAudio3") / "Resources"
           / buildRelativeRepoDirectory(repo).str();
}

FilePath fetch(const Repo& repo, const std::string& pathInRepo)
{
    auto target = RepoPath {repo, pathInRepo};

    if (auto inBundle = findBundledCheckpoint(target); !inBundle.empty())
        return inBundle;

    auto cachedPath = directory(repo) / pathInRepo;

    if (Files::isFile(cachedPath))
        return cachedPath;

    auto bearer = readHuggingFaceToken();

    if (bearer.empty())
        return OnlineResource::fetch(buildDownloadOptions(target)).path;

    return downloadAuthenticatedCheckpoint(target, {bearer});
}
} // namespace eacp::SA3Checkpoints
