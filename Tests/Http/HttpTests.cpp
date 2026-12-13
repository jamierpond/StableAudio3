#include <NanoTest/NanoTest.h>

#include <sa3_codec/FlacFile.h>
#include <sa3_codec/WavFile.h>
#include <sa3_http/HttpService.h>
#include <sa3_http/WavPack.h>
#include <sa3_pipeline/Batcher.h>
#include <sa3_pipeline/Pipeline.h>

#include <eacp/Core/Threads/EventLoop.h>
#include <eacp/Core/Threads/Mutex.h>
#include <eacp/Core/Threads/Thread.h>
#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Time.h>
#include <eacp/Core/Utils/Zip.h>
#include <eacp/Network/HTTP/Http.h>
#include <eacp/Network/HTTP/HttpProtocol.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace SA3HttpTests
{
using namespace nano;
using namespace eacp;
using namespace eacp::SA3Http;

constexpr auto ephemeralPort = 0;
constexpr auto httpStatusOk = 200;
constexpr auto httpStatusBadRequest = 400;
constexpr auto httpStatusForbidden = 403;
constexpr auto httpStatusInternalServerError = 500;
constexpr auto httpStatusBadGateway = 502;
constexpr auto httpStatusServiceUnavailable = 503;

constexpr auto flacMagicByteCount = std::size_t {4};
constexpr auto flacMagicByteZero = std::uint8_t {'f'};
constexpr auto flacMagicByteOne = std::uint8_t {'L'};
constexpr auto flacMagicByteTwo = std::uint8_t {'a'};
constexpr auto flacMagicByteThree = std::uint8_t {'C'};
constexpr auto pcm16MaxMagnitude = 32767.0f;
constexpr auto pcm16Tolerance = 1.0f / pcm16MaxMagnitude;
constexpr auto uploadBatchClipCount = 2;
constexpr auto uploadBaseSeed = std::uint64_t {42};
constexpr auto mockBucketThreadPoolSize = 4;

constexpr auto gzipMagicFirst = std::uint8_t {0x1f};
constexpr auto gzipMagicSecond = std::uint8_t {0x8b};
constexpr auto corruptedMagicByte = std::uint8_t {0x00};
constexpr auto bitFlipMask = std::uint8_t {0xff};
constexpr auto unsupportedFormatVersionByte = std::uint8_t {2};
constexpr auto packVersionByteOffset = std::size_t {4};
constexpr auto trailerCrcLastByteReverseOffset = std::size_t {5};
constexpr auto truncatedStreamCutBytes = std::size_t {10};

constexpr auto roundTripClipCount = 3;
constexpr auto firstRoundTripSeed = std::uint64_t {0x0102030405060708ull};
constexpr auto secondRoundTripSeed = std::uint64_t {0xfeedfacecafebeefull};
constexpr auto thirdRoundTripSeed = std::uint64_t {42ull};
constexpr auto firstRoundTripSamples = std::size_t {37};
constexpr auto secondRoundTripSamples = std::size_t {129};
constexpr auto thirdRoundTripSamples = std::size_t {512};

constexpr auto batchEndpointClipCount = 4;
constexpr auto batchEndpointBaseSeed = std::uint64_t {12345};
constexpr auto coalesceCallerCount = 4;
constexpr auto coalesceBaseSeed = std::uint64_t {7000};
constexpr auto singleBatchExecution = 1;
constexpr auto singleClipCount = 1;
constexpr auto overflowBatchSize = 2;
constexpr auto blockerRequestSeed = std::uint64_t {99999};

constexpr auto testLoopBudget = Time::MS {15000};
constexpr auto coalesceMaxWait = Time::MS {500};
constexpr auto immediateMaxWait = Time::MS {0};
constexpr auto synthesizedSampleCount = std::size_t {64};
constexpr auto phaseDenominator = 64.0f;
constexpr auto amplitudeModulus = 97u;
constexpr auto minimumAmplitudeNumerator = 12.0f;
constexpr auto amplitudeScaleDenominator = 128.0f;
constexpr auto rightChannelPolarity = -0.75f;

struct ClipSpec
{
    std::uint64_t seed = 0;
    std::size_t sampleCount = synthesizedSampleCount;
};

struct RecordedRunnerBatch
{
    EA::Vector<std::string> prompts;
    EA::Vector<std::uint64_t> seeds;
};

struct LoopbackEndpoint
{
    int port = 0;

    [[nodiscard]] std::string urlForPath(std::string_view path) const
    {
        return "http://127.0.0.1:" + std::to_string(port) + std::string {path};
    }
};

class SignalGate
{
public:
    void open()
    {
        {
            auto lock = Threads::ScopedLock {mutex};
            isOpen = true;
        }

        condition.notifyAll();
    }

    void wait()
    {
        auto lock = Threads::ScopedLock {mutex};
        condition.wait(lock, [&] { return isOpen; });
    }

private:
    Threads::Mutex mutex;
    Threads::ConditionVariable condition;
    bool isOpen = false;
};

class RunnerBatchLog
{
public:
    void record(std::span<const SA3Pipeline::Request> requests)
    {
        auto entry = RecordedRunnerBatch {};
        entry.prompts.reserve(static_cast<int>(requests.size()));
        entry.seeds.reserve(static_cast<int>(requests.size()));

        for (const auto& request: requests)
        {
            entry.prompts.add(request.prompt);
            entry.seeds.add(request.seed);
        }

        auto lock = Threads::ScopedLock {mutex};
        entries.add(std::move(entry));
    }

    [[nodiscard]] EA::Vector<RecordedRunnerBatch> snapshot() const
    {
        auto lock = Threads::ScopedLock {mutex};
        return entries;
    }

private:
    mutable Threads::Mutex mutex;
    EA::Vector<RecordedRunnerBatch> entries;
};

SA3Codec::StereoWaveform synthesizeWaveformForClip(ClipSpec spec)
{
    const auto seedBucket =
        static_cast<float>(spec.seed % amplitudeModulus) + minimumAmplitudeNumerator;
    const auto baseAmplitude = seedBucket / amplitudeScaleDenominator;

    auto waveform = SA3Codec::StereoWaveform {};
    waveform.left.resize(spec.sampleCount);
    waveform.right.resize(spec.sampleCount);

    for (auto index = std::size_t {0}; index < spec.sampleCount; ++index)
    {
        const auto phase = static_cast<float>(index) / phaseDenominator;
        const auto sample = baseAmplitude * std::sin(phase);
        waveform.left[index] = sample;
        waveform.right[index] = sample * rightChannelPolarity;
    }

    return waveform;
}

void emitSynthesizedBatch(std::span<const SA3Pipeline::Request> requests,
                          const SA3Pipeline::ResultEmitter& emitResult)
{
    for (auto index = std::size_t {0}; index < requests.size(); ++index)
    {
        emitResult(
            index,
            synthesizeWaveformForClip({.seed = requests[index].seed,
                                       .sampleCount = synthesizedSampleCount}));
    }
}

bool areByteVectorsEqual(const EA::Vector<std::uint8_t>& left,
                         const EA::Vector<std::uint8_t>& right)
{
    if (left.getSize() != right.getSize())
    {
        return false;
    }

    for (auto index = std::size_t {0}; index < left.getSize(); ++index)
    {
        if (left[index] != right[index])
        {
            return false;
        }
    }

    return true;
}

bool areWaveformsIdentical(const SA3Codec::StereoWaveform& left,
                           const SA3Codec::StereoWaveform& right)
{
    return left.left == right.left && left.right == right.right;
}

template <typename Callable>
bool throwsRuntimeError(Callable&& action)
{
    try
    {
        action();
    }
    catch (const std::runtime_error&)
    {
        return true;
    }

    return false;
}

bool runClientWorkersAgainstEventLoop(int workerCount,
                                      const std::function<void(int)>& workerTask)
{
    auto loopHasExited = std::make_shared<bool>(false);
    auto remainingWorkers = std::make_shared<std::atomic<int>>(workerCount);
    auto workers = EA::Vector<Threads::Thread> {};
    workers.reserve(workerCount);

    auto stopLoopOnMain = [loopHasExited]
    {
        if (!*loopHasExited)
        {
            Threads::stopEventLoop();
        }
    };

    auto launchWorkers = [&]
    {
        for (auto workerIndex = 0; workerIndex < workerCount; ++workerIndex)
        {
            workers.emplace_back(
                [&, workerIndex]
                {
                    workerTask(workerIndex);

                    if (remainingWorkers->fetch_sub(1) == 1)
                    {
                        Threads::callAsync(stopLoopOnMain);
                    }
                });
        }
    };

    const auto stoppedBeforeTimeout =
        Threads::runEventLoopFor(testLoopBudget, launchWorkers);
    *loopHasExited = true;

    for (auto& worker: workers)
    {
        worker.join();
    }

    return stoppedBeforeTimeout;
}

HTTP::Request makeJsonPostRequest(const LoopbackEndpoint& endpoint,
                                  std::string_view routePath,
                                  std::string jsonBody)
{
    auto request =
        HTTP::Request::post(endpoint.urlForPath(routePath), std::move(jsonBody));
    request.headers["Content-Type"] = "application/json";
    HTTP::preferIdentityEncoding(request);
    return request;
}

EA::Vector<PackedWavClip> unpackResponseWavPack(const HTTP::Response& response)
{
    const auto* rawData =
        reinterpret_cast<const std::uint8_t*>(response.content.data());
    const auto byteSpan =
        std::span<const std::uint8_t> {rawData, response.content.size()};
    return unpackWavArrayGzip(byteSpan);
}

bool verifyRoundTripClipMatchesReference(const PackedWavClip& unpacked,
                                         ClipSpec expectedSpec)
{
    if (unpacked.seed != expectedSpec.seed
        || unpacked.sampleRate != SA3Pipeline::sampleRate)
    {
        return false;
    }

    const auto sourceWaveform = synthesizeWaveformForClip(expectedSpec);
    const auto expectedWavBytes =
        SA3Codec::encodeWavBytes(sourceWaveform, SA3Pipeline::sampleRate);

    if (!areByteVectorsEqual(unpacked.wavBytes, expectedWavBytes))
    {
        return false;
    }

    const auto decodedFromPack = decodeWaveformFromPackedClip(unpacked);
    const auto expectedSpan = std::span<const std::uint8_t> {
        expectedWavBytes.data(), expectedWavBytes.getSize()};
    const auto decodedDirect = SA3Codec::decodeWavBytes(expectedSpan);

    return areWaveformsIdentical(decodedFromPack.waveform, decodedDirect.waveform);
}

auto tWavPackRoundTripsMultipleClips =
    test("WavPack/roundTripsMultipleClipsThroughGzip") = []
{
    const auto specs = EA::Vector<ClipSpec> {
        {.seed = firstRoundTripSeed, .sampleCount = firstRoundTripSamples},
        {.seed = secondRoundTripSeed, .sampleCount = secondRoundTripSamples},
        {.seed = thirdRoundTripSeed, .sampleCount = thirdRoundTripSamples},
    };

    auto inputClips = EA::Vector<PackedWavClip> {};
    inputClips.reserve(specs.size());

    for (const auto& spec: specs)
    {
        inputClips.add(encodeWaveformToPackedClip(
            synthesizeWaveformForClip(spec), SA3Pipeline::sampleRate, spec.seed));
    }

    const auto inputSpan =
        std::span<const PackedWavClip> {inputClips.data(), inputClips.getSize()};
    const auto gzipped = packWavArrayGzip(inputSpan);

    check(gzipped.getSize() > truncatedStreamCutBytes);
    check(gzipped[0] == gzipMagicFirst);
    check(gzipped[1] == gzipMagicSecond);

    const auto gzippedSpan =
        std::span<const std::uint8_t> {gzipped.data(), gzipped.getSize()};
    const auto unpacked = unpackWavArrayGzip(gzippedSpan);

    check(unpacked.size() == roundTripClipCount);

    for (auto index = 0; index < specs.size(); ++index)
    {
        check(verifyRoundTripClipMatchesReference(unpacked[index], specs[index]));
    }
};

void verifyGzipCorruptionCasesReject(const EA::Vector<std::uint8_t>& validGzipped)
{
    auto badMagic = validGzipped;
    badMagic[0] = corruptedMagicByte;
    check(throwsRuntimeError(
        [&]
        {
            unpackWavArrayGzip(
                std::span<const std::uint8_t> {badMagic.data(), badMagic.getSize()});
        }));

    auto badCrc = validGzipped;
    const auto crcByteOffset = badCrc.getSize() - trailerCrcLastByteReverseOffset;
    badCrc[crcByteOffset] ^= bitFlipMask;
    check(throwsRuntimeError(
        [&]
        {
            unpackWavArrayGzip(
                std::span<const std::uint8_t> {badCrc.data(), badCrc.getSize()});
        }));

    const auto truncatedLength = validGzipped.getSize() - truncatedStreamCutBytes;
    const auto truncatedSpan =
        std::span<const std::uint8_t> {validGzipped.data(), truncatedLength};
    check(throwsRuntimeError([&] { unpackWavArrayGzip(truncatedSpan); }));
}

void verifyFrameCorruptionCasesReject(const EA::Vector<std::uint8_t>& validPacked)
{
    auto badFrameMagic = validPacked;
    badFrameMagic[0] = corruptedMagicByte;
    const auto badMagicGzip = Zip::gzip(
        Span<const std::uint8_t> {badFrameMagic.data(), badFrameMagic.getSize()});
    check(throwsRuntimeError(
        [&]
        {
            unpackWavArrayGzip(std::span<const std::uint8_t> {
                badMagicGzip.data(), badMagicGzip.getSize()});
        }));

    auto badVersion = validPacked;
    badVersion[packVersionByteOffset] = unsupportedFormatVersionByte;
    const auto badVersionGzip = Zip::gzip(
        Span<const std::uint8_t> {badVersion.data(), badVersion.getSize()});
    check(throwsRuntimeError(
        [&]
        {
            unpackWavArrayGzip(std::span<const std::uint8_t> {
                badVersionGzip.data(), badVersionGzip.getSize()});
        }));

    const auto truncatedFrameSpan = std::span<const std::uint8_t> {
        validPacked.data(), validPacked.getSize() - truncatedStreamCutBytes};
    const auto truncatedFrameGzip = Zip::gzip(Span<const std::uint8_t> {
        truncatedFrameSpan.data(), truncatedFrameSpan.size()});
    check(throwsRuntimeError(
        [&]
        {
            unpackWavArrayGzip(std::span<const std::uint8_t> {
                truncatedFrameGzip.data(), truncatedFrameGzip.getSize()});
        }));
}

auto tWavPackRejectsCorruptInputs =
    test("WavPack/rejectsCorruptGzipAndMalformedFrames") = []
{
    const auto clip = encodeWaveformToPackedClip(
        synthesizeWaveformForClip({.seed = thirdRoundTripSeed}),
        SA3Pipeline::sampleRate,
        thirdRoundTripSeed);
    const auto clipSpan = std::span<const PackedWavClip> {&clip, singleClipCount};
    const auto validPacked = packWavArray(clipSpan);
    const auto validGzipped = packWavArrayGzip(clipSpan);

    verifyGzipCorruptionCasesReject(validGzipped);
    verifyFrameCorruptionCasesReject(validPacked);
};

auto tHttpServiceServesBatchWavPack =
    test("HttpService/servesBatchRequestAsGzippedWavPack") = []
{
    auto service = HttpService {emitSynthesizedBatch};
    check(service.listen(ephemeralPort));
    const auto endpoint = LoopbackEndpoint {.port = service.boundPort()};

    auto response = HTTP::Response {};
    const auto completed = runClientWorkersAgainstEventLoop(
        singleClipCount,
        [&](int)
        {
            auto request = makeJsonPostRequest(
                endpoint,
                "/v1/generate",
                "{\"prompt\":\"jungle drum and bass\",\"batch\":4,"
                "\"seed\":12345,\"seconds\":0.5}");
            response = HTTP::httpRequest(request);
        });
    service.stop();

    check(completed);
    check(response.statusCode == httpStatusOk);
    check(HTTP::findHeaderIgnoringCase(response.headers, "Content-Type")
          == wavPackGzipContentType);
    check(HTTP::findHeaderIgnoringCase(response.headers, "X-Clip-Count") == "4");
    check(HTTP::findHeaderIgnoringCase(response.headers, "X-Base-Seed") == "12345");
    check(response.content.size() > truncatedStreamCutBytes);
    check(static_cast<std::uint8_t>(response.content[0]) == gzipMagicFirst);
    check(static_cast<std::uint8_t>(response.content[1]) == gzipMagicSecond);

    const auto clips = unpackResponseWavPack(response);
    check(clips.size() == batchEndpointClipCount);

    for (auto index = 0; index < batchEndpointClipCount; ++index)
    {
        const auto expectedSeed = SA3Pipeline::deriveBatchSeed(
            {.baseSeed = batchEndpointBaseSeed, .itemOffset = index});
        check(verifyRoundTripClipMatchesReference(clips[index],
                                                  {.seed = expectedSeed}));

        if (index > 0)
        {
            const auto previousDecoded =
                decodeWaveformFromPackedClip(clips[index - 1]);
            const auto currentDecoded = decodeWaveformFromPackedClip(clips[index]);
            check(!areWaveformsIdentical(previousDecoded.waveform,
                                         currentDecoded.waveform));
        }
    }
};

auto tHttpServiceCoalescesConcurrentRequests =
    test("HttpService/coalescesConcurrentHttpRequestsIntoSingleBatch") = []
{
    auto batchLog = RunnerBatchLog {};
    auto config = HttpServiceConfig {
        .batcher =
            SA3Pipeline::BatcherSettings {
                .maxBatchSize = coalesceCallerCount,
                .maxWait = coalesceMaxWait,
                .maxQueueDepth = defaultHttpMaxQueueDepth,
            },
    };
    auto service =
        HttpService {[&batchLog](std::span<const SA3Pipeline::Request> requests,
                                 const SA3Pipeline::ResultEmitter& emitResult)
                     {
                         batchLog.record(requests);
                         emitSynthesizedBatch(requests, emitResult);
                     },
                     config};
    check(service.listen(ephemeralPort));
    const auto endpoint = LoopbackEndpoint {.port = service.boundPort()};

    const auto warmupCompleted = runClientWorkersAgainstEventLoop(
        singleClipCount,
        [&](int)
        {
            const auto warmupResponse =
                HTTP::httpRequest(HTTP::Request {endpoint.urlForPath("/health")});
            check(warmupResponse.statusCode == httpStatusOk);
        });
    check(warmupCompleted);

    auto responses = EA::Vector<HTTP::Response> {};
    responses.resize(coalesceCallerCount);

    const auto completed = runClientWorkersAgainstEventLoop(
        coalesceCallerCount,
        [&](int callerIndex)
        {
            const auto callerSeed =
                coalesceBaseSeed + static_cast<std::uint64_t>(callerIndex);
            const auto body = "{\"prompt\":\"caller-" + std::to_string(callerIndex)
                              + "\",\"seed\":" + std::to_string(callerSeed)
                              + ",\"seconds\":0.5}";
            responses[callerIndex] = HTTP::httpRequest(
                makeJsonPostRequest(endpoint, "/v1/generate", body));
        });
    service.stop();

    check(completed);
    const auto recordedBatches = batchLog.snapshot();
    check(recordedBatches.size() == singleBatchExecution);
    check(recordedBatches.front().seeds.size() == coalesceCallerCount);

    for (auto callerIndex = 0; callerIndex < coalesceCallerCount; ++callerIndex)
    {
        const auto expectedSeed =
            coalesceBaseSeed + static_cast<std::uint64_t>(callerIndex);
        check(responses[callerIndex].statusCode == httpStatusOk);
        const auto clips = unpackResponseWavPack(responses[callerIndex]);
        check(clips.size() == singleClipCount);
        check(verifyRoundTripClipMatchesReference(clips.front(),
                                                  {.seed = expectedSeed}));
    }
};

void checkBadGeneratePayloadsReturn400(const LoopbackEndpoint& endpoint)
{
    const auto invalidBodies = EA::Vector<std::string> {
        "{malformed",
        "{\"prompt\":\"\"}",
        "{\"prompt\":\"house\",\"batch\":0}",
        "{\"prompt\":\"house\",\"seconds\":-2}",
    };

    for (const auto& body: invalidBodies)
    {
        const auto response =
            HTTP::httpRequest(makeJsonPostRequest(endpoint, "/generate", body));
        check(response.statusCode == httpStatusBadRequest);
    }
}

void checkQueueOverflowReturns503(const LoopbackEndpoint& endpoint,
                                  SignalGate& blockerEntered,
                                  SignalGate& releaseBlocker)
{
    auto blockerResponse = HTTP::Response {};
    auto blockerThread = Threads::Thread {
        [&]
        {
            const auto blockerBody = "{\"prompt\":\"blocker\",\"seed\":"
                                     + std::to_string(blockerRequestSeed) + "}";
            blockerResponse = HTTP::httpRequest(
                makeJsonPostRequest(endpoint, "/v1/generate", blockerBody));
        }};

    blockerEntered.wait();

    const auto overflowBody = "{\"prompt\":\"overflow\",\"batch\":"
                              + std::to_string(overflowBatchSize) + "}";
    const auto overflowResponse = HTTP::httpRequest(
        makeJsonPostRequest(endpoint, "/v1/generate", overflowBody));
    check(overflowResponse.statusCode == httpStatusServiceUnavailable);

    releaseBlocker.open();
    blockerThread.join();
    check(blockerResponse.statusCode == httpStatusOk);
}

auto tHttpServiceStatusCodesAndOverflow =
    test("HttpService/returnsExpectedStatusCodesForHealthAndInvalidRequests") = []
{
    auto blockerEntered = SignalGate {};
    auto releaseBlocker = SignalGate {};
    auto config = HttpServiceConfig {
        .batcher =
            SA3Pipeline::BatcherSettings {
                .maxBatchSize = singleClipCount,
                .maxWait = immediateMaxWait,
                .maxQueueDepth = singleClipCount,
            },
    };

    auto service = HttpService {[&](std::span<const SA3Pipeline::Request> requests,
                                    const SA3Pipeline::ResultEmitter& emitResult)
                                {
                                    if (requests.front().seed == blockerRequestSeed)
                                    {
                                        blockerEntered.open();
                                        releaseBlocker.wait();
                                    }

                                    emitSynthesizedBatch(requests, emitResult);
                                },
                                config};
    check(service.listen(ephemeralPort));
    const auto endpoint = LoopbackEndpoint {.port = service.boundPort()};

    const auto completed = runClientWorkersAgainstEventLoop(
        singleClipCount,
        [&](int)
        {
            const auto healthResponse =
                HTTP::httpRequest(HTTP::Request {endpoint.urlForPath("/health")});
            check(healthResponse.statusCode == httpStatusOk);
            check(healthResponse.content == "ok\n");

            checkBadGeneratePayloadsReturn400(endpoint);
            checkQueueOverflowReturns503(endpoint, blockerEntered, releaseBlocker);
        });
    service.stop();

    check(completed);
};

struct MockPutRouteSpec
{
    std::string path;
    int responseStatusCode = httpStatusOk;
};

struct CapturedPutUpload
{
    std::string contentType;
    std::string body;
    int requestCount = 0;
};

class MockPutBucket
{
public:
    MockPutBucket()
        : server(HTTP::ServerOptions {
              .threading = HTTP::ServerThreadingMode::ThreadPool,
              .threadPoolSize = mockBucketThreadPoolSize,
              .bindTo = BindInterface::loopback,
          })
    {
    }

    void addPutRoute(const MockPutRouteSpec& route)
    {
        server.put(route.path,
                   [this, route](const HTTP::Request& request)
                   {
                       recordPut(route.path, request);
                       auto response = HTTP::Response {};
                       response.statusCode = route.responseStatusCode;
                       return response;
                   });
    }

    bool listen() { return server.listen(ephemeralPort); }

    void stop() { server.stop(); }

    [[nodiscard]] LoopbackEndpoint endpoint() const
    {
        return LoopbackEndpoint {.port = server.boundPort()};
    }

    [[nodiscard]] CapturedPutUpload snapshot(const std::string& path) const
    {
        auto lock = Threads::ScopedLock {mutex};
        const auto found = uploads.find(path);

        if (found == uploads.end())
        {
            return {};
        }

        return found->second;
    }

private:
    void recordPut(const std::string& path, const HTTP::Request& request)
    {
        auto lock = Threads::ScopedLock {mutex};
        auto& entry = uploads[path];
        entry.contentType =
            HTTP::findHeaderIgnoringCase(request.headers, "Content-Type");
        entry.body = request.body;
        ++entry.requestCount;
    }

    mutable Threads::Mutex mutex;
    std::map<std::string, CapturedPutUpload> uploads;
    HTTP::Server server;
};

bool hasFlacMagicHeader(const CapturedPutUpload& upload)
{
    if (upload.body.size() < flacMagicByteCount)
    {
        return false;
    }

    return static_cast<std::uint8_t>(upload.body[0]) == flacMagicByteZero
           && static_cast<std::uint8_t>(upload.body[1]) == flacMagicByteOne
           && static_cast<std::uint8_t>(upload.body[2]) == flacMagicByteTwo
           && static_cast<std::uint8_t>(upload.body[3]) == flacMagicByteThree;
}

bool areWaveformsCloseWithinPcm16(const SA3Codec::StereoWaveform& actual,
                                  const SA3Codec::StereoWaveform& expected)
{
    if (actual.left.size() != expected.left.size()
        || actual.right.size() != expected.right.size())
    {
        return false;
    }

    for (auto index = std::size_t {0}; index < expected.left.size(); ++index)
    {
        if (std::abs(actual.left[index] - expected.left[index]) > pcm16Tolerance
            || std::abs(actual.right[index] - expected.right[index])
                   > pcm16Tolerance)
        {
            return false;
        }
    }

    return true;
}

bool doesUploadedReceiptMatch(const CapturedPutUpload& upload,
                              const UploadedClipReceipt& receipt,
                              ClipSpec expectedSpec)
{
    const auto expectedBytes = static_cast<std::uint64_t>(upload.body.size());
    return receipt.seed == expectedSpec.seed
           && receipt.sampleRate == SA3Pipeline::sampleRate
           && receipt.flacBytes == expectedBytes;
}

bool verifyUploadedFlacMatchesClip(const CapturedPutUpload& upload,
                                   const UploadedClipReceipt& receipt,
                                   ClipSpec expectedSpec)
{
    const auto hasValidPut = upload.requestCount == singleClipCount
                             && upload.contentType == defaultUploadContentType
                             && hasFlacMagicHeader(upload);

    if (!hasValidPut || !doesUploadedReceiptMatch(upload, receipt, expectedSpec))
    {
        return false;
    }

    const auto* rawBytes = reinterpret_cast<const std::uint8_t*>(upload.body.data());
    const auto decoded = SA3Codec::decodeFlacBytes(
        std::span<const std::uint8_t> {rawBytes, upload.body.size()},
        "uploaded-clip.flac");
    const auto expectedWaveform = synthesizeWaveformForClip(expectedSpec);
    return decoded.sampleRate == SA3Pipeline::sampleRate
           && areWaveformsCloseWithinPcm16(decoded.waveform, expectedWaveform);
}

auto tHttpServiceUploadsFlacToPresignedPutUrls =
    test("HttpService/uploadsFlacClipsToPresignedPutUrls") = []
{
    auto bucket = MockPutBucket {};
    bucket.addPutRoute({.path = "/clip-0.flac", .responseStatusCode = httpStatusOk});
    bucket.addPutRoute({.path = "/clip-1.flac", .responseStatusCode = httpStatusOk});
    check(bucket.listen());
    const auto bucketEndpoint = bucket.endpoint();

    auto service = HttpService {emitSynthesizedBatch};
    check(service.listen(ephemeralPort));
    const auto serviceEndpoint = LoopbackEndpoint {.port = service.boundPort()};

    const auto url0 = bucketEndpoint.urlForPath("/clip-0.flac");
    const auto url1 = bucketEndpoint.urlForPath("/clip-1.flac");
    const auto requestBody = "{\"prompt\":\"ambient pad\",\"batch\":2,\"seed\":42,"
                             "\"seconds\":0.5,\"uploadUrls\":[\""
                             + url0 + "\",\"" + url1 + "\"]}";

    auto response = HTTP::Response {};
    const auto completed = runClientWorkersAgainstEventLoop(
        singleClipCount,
        [&](int)
        {
            response = HTTP::httpRequest(
                makeJsonPostRequest(serviceEndpoint, "/v1/generate", requestBody));
        });
    service.stop();
    bucket.stop();

    check(completed);
    check(response.statusCode == httpStatusOk);
    check(HTTP::findHeaderIgnoringCase(response.headers, "Content-Type")
          == "application/json");
    check(HTTP::findHeaderIgnoringCase(response.headers, "X-Clip-Count") == "2");
    check(HTTP::findHeaderIgnoringCase(response.headers, "X-Base-Seed") == "42");

    auto parsedReceipt = UploadResponseBody {};
    Miro::fromJSON(parsedReceipt, Miro::Json::parse(response.content));
    check(parsedReceipt.clips.size() == uploadBatchClipCount);

    const auto expectedSeed0 =
        SA3Pipeline::deriveBatchSeed({.baseSeed = uploadBaseSeed, .itemOffset = 0});
    const auto expectedSeed1 =
        SA3Pipeline::deriveBatchSeed({.baseSeed = uploadBaseSeed, .itemOffset = 1});
    check(verifyUploadedFlacMatchesClip(bucket.snapshot("/clip-0.flac"),
                                        parsedReceipt.clips[0],
                                        {.seed = expectedSeed0}));
    check(verifyUploadedFlacMatchesClip(bucket.snapshot("/clip-1.flac"),
                                        parsedReceipt.clips[1],
                                        {.seed = expectedSeed1}));
};

void checkInvalidUploadPayloadsReturn400(const LoopbackEndpoint& serviceEndpoint,
                                         const LoopbackEndpoint& bucketEndpoint)
{
    const auto validUrl = bucketEndpoint.urlForPath("/unused.flac");
    const auto invalidBodies = EA::Vector<std::string> {
        "{\"prompt\":\"pad\",\"batch\":2,\"uploadUrl\":\"" + validUrl + "\"}",
        "{\"prompt\":\"pad\",\"batch\":2,\"uploadUrls\":[\"" + validUrl + "\"]}",
        "{\"prompt\":\"pad\",\"uploadUrl\":\"" + validUrl + "\",\"uploadUrls\":[\""
            + validUrl + "\"]}",
        "{\"prompt\":\"pad\",\"uploadUrl\":\"ftp://example.com/clip.flac\"}",
        "{\"prompt\":\"pad\",\"uploadUrl\":\"" + validUrl
            + "\",\"uploadContentType\":\"\"}",
    };

    for (const auto& body: invalidBodies)
    {
        const auto response = HTTP::httpRequest(
            makeJsonPostRequest(serviceEndpoint, "/v1/generate", body));
        check(response.statusCode == httpStatusBadRequest);
    }
}

auto tHttpServiceValidatesUploadUrlsAndReportsFailures =
    test("HttpService/validatesUploadUrlsAndReportsUploadFailure") = []
{
    auto bucket = MockPutBucket {};
    bucket.addPutRoute({.path = "/fail-500.flac",
                        .responseStatusCode = httpStatusInternalServerError});
    bucket.addPutRoute(
        {.path = "/fail-403.flac", .responseStatusCode = httpStatusForbidden});
    check(bucket.listen());
    const auto bucketEndpoint = bucket.endpoint();

    auto service = HttpService {emitSynthesizedBatch};
    check(service.listen(ephemeralPort));
    const auto serviceEndpoint = LoopbackEndpoint {.port = service.boundPort()};

    auto serverErrorResponse = HTTP::Response {};
    auto forbiddenResponse = HTTP::Response {};
    const auto completed = runClientWorkersAgainstEventLoop(
        singleClipCount,
        [&](int)
        {
            checkInvalidUploadPayloadsReturn400(serviceEndpoint, bucketEndpoint);

            const auto fail500Body = "{\"prompt\":\"pad\",\"uploadUrl\":\""
                                     + bucketEndpoint.urlForPath("/fail-500.flac")
                                     + "\"}";
            serverErrorResponse = HTTP::httpRequest(
                makeJsonPostRequest(serviceEndpoint, "/v1/generate", fail500Body));

            const auto fail403Body = "{\"prompt\":\"pad\",\"uploadUrl\":\""
                                     + bucketEndpoint.urlForPath("/fail-403.flac")
                                     + "\"}";
            forbiddenResponse = HTTP::httpRequest(
                makeJsonPostRequest(serviceEndpoint, "/v1/generate", fail403Body));
        });
    service.stop();
    bucket.stop();

    check(completed);
    check(serverErrorResponse.statusCode == httpStatusBadGateway);
    check(bucket.snapshot("/fail-500.flac").requestCount
          == defaultUploadMaxAttempts);
    check(forbiddenResponse.statusCode == httpStatusBadGateway);
    check(bucket.snapshot("/fail-403.flac").requestCount == singleClipCount);
};
} // namespace SA3HttpTests
