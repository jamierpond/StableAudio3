#include <NanoTest/NanoTest.h>

#include <sa3_pipeline/Batcher.h>

#include <eacp/Core/Maths/Constants.h>
#include <eacp/Core/Threads/Mutex.h>
#include <eacp/Core/Threads/Thread.h>
#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Files.h>
#include <eacp/Core/Utils/Time.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace BatcherTests
{
using namespace nano;
using namespace eacp;
using namespace eacp::SA3Pipeline;

struct SeedTag
{
    std::uint64_t value = 0;

    SeedTag offsetBy(int index) const
    {
        auto delta = static_cast<std::uint64_t>(index);
        return SeedTag {value + delta};
    }

    friend constexpr bool operator==(SeedTag, SeedTag) = default;
};

struct StepSchedule
{
    int count = 8;
};

struct CallerGroup
{
    int count = 1;
};

struct RecordedBatch
{
    Vector<SeedTag> seeds;

    int getItemCount() const { return seeds.size(); }
};

constexpr auto standardMaxBatchSize = 4;
constexpr auto pairBatchSize = 2;
constexpr auto singleItemBatchSize = 1;
constexpr auto standardMaxQueueDepth = 64;
constexpr auto cappedQueueDepth = 2;

constexpr auto longCoalesceTimeout = Time::MS {5000};
constexpr auto shortPartialTimeout = Time::MS {25};
constexpr auto fastPartitionTimeout = Time::MS {15};
constexpr auto zeroTimeout = Time::MS {0};

constexpr auto immediateFlushCeilingMs = 200.0;
constexpr auto minimumPartialWaitMs = 15.0;
constexpr auto maximumPartialWaitMs = 500.0;
constexpr auto waveformComparisonTolerance = 1.0e-5f;
constexpr auto rightChannelScale = -2.0f;

constexpr auto defaultSteps = StepSchedule {8};
constexpr auto alternateSteps = StepSchedule {16};

constexpr auto blockerSeed = SeedTag {900};
constexpr auto firstSeed = SeedTag {101};
constexpr auto secondSeed = SeedTag {202};
constexpr auto thirdSeed = SeedTag {303};
constexpr auto cancelledSeed = SeedTag {777};
constexpr auto keptSeed = SeedTag {888};
constexpr auto concurrentBaseSeed = SeedTag {1000};

constexpr auto fullCallerGroup = CallerGroup {standardMaxBatchSize};
constexpr auto partialCallerGroup = CallerGroup {pairBatchSize};

class TestGate
{
public:
    void open()
    {
        {
            auto lock = Threads::ScopedLock {mutex};
            opened = true;
        }

        condition.notifyAll();
    }

    void wait()
    {
        auto lock = Threads::ScopedLock {mutex};
        condition.wait(lock, [&] { return opened; });
    }

private:
    Threads::Mutex mutex;
    Threads::ConditionVariable condition;
    bool opened = false;
};

class BatchRecorder
{
public:
    void recordBatch(std::span<const Request> requests)
    {
        auto requestCount = static_cast<int>(requests.size());
        auto recorded = RecordedBatch {};
        recorded.seeds.reserve(requestCount);

        for (const auto& request: requests)
            recorded.seeds.add(SeedTag {request.seed});

        auto lock = Threads::ScopedLock {mutex};
        batches.add(std::move(recorded));
    }

    Vector<RecordedBatch> getBatches() const
    {
        auto lock = Threads::ScopedLock {mutex};
        return batches;
    }

private:
    mutable Threads::Mutex mutex;
    Vector<RecordedBatch> batches;
};

Request makeSeededRequest(SeedTag seed, StepSchedule steps = defaultSteps)
{
    auto request = Request {};
    request.seed = seed.value;
    request.samplerSteps = steps.count;
    return request;
}

SA3Codec::StereoWaveform makeWaveformForSeed(SeedTag seed)
{
    auto seedSample = static_cast<float>(seed.value);
    auto rightSample = seedSample * rightChannelScale;
    return SA3Codec::StereoWaveform {{seedSample}, {rightSample}};
}

bool matchesSeedWaveform(const SA3Codec::StereoWaveform& waveform, SeedTag seed)
{
    constexpr auto expectedSampleCount = std::size_t {1};

    if (waveform.left.size() != expectedSampleCount
        || waveform.right.size() != expectedSampleCount)
    {
        return false;
    }

    auto expectedLeft = static_cast<float>(seed.value);
    auto expectedRight = expectedLeft * rightChannelScale;

    return Maths::nearlyEqual(
               waveform.left.front(), expectedLeft, waveformComparisonTolerance)
           && Maths::nearlyEqual(
               waveform.right.front(), expectedRight, waveformComparisonTolerance);
}

void emitSeededWaveforms(std::span<const Request> requests,
                         const ResultEmitter& emitResult)
{
    for (std::size_t index = 0; index < requests.size(); ++index)
        emitResult(index, makeWaveformForSeed(SeedTag {requests[index].seed}));
}

Vector<SA3Codec::StereoWaveform> submitConcurrentlyAndWait(Batcher& batcher,
                                                           CallerGroup group)
{
    auto outputs = Vector<std::optional<SA3Codec::StereoWaveform>> {};
    outputs.resize(group.count);

    auto callerThreads = Vector<Threads::Thread> {};
    callerThreads.reserve(group.count);

    for (int callerIndex = 0; callerIndex < group.count; ++callerIndex)
    {
        auto seed = concurrentBaseSeed.offsetBy(callerIndex);
        auto& thread = callerThreads.create();

        thread.start(
            [&batcher, &outputs, callerIndex, seed]
            {
                auto ticket = batcher.submit(makeSeededRequest(seed));
                outputs[callerIndex] = ticket.wait();
            });
    }

    for (auto& thread: callerThreads)
        thread.join();

    auto collected = Vector<SA3Codec::StereoWaveform> {};
    collected.reserve(group.count);

    for (int callerIndex = 0; callerIndex < group.count; ++callerIndex)
        collected.add(std::move(*outputs[callerIndex]));

    return collected;
}

bool hasExpectedWaveforms(const Vector<SA3Codec::StereoWaveform>& waveforms,
                          CallerGroup group)
{
    if (waveforms.size() != group.count)
        return false;

    for (int callerIndex = 0; callerIndex < group.count; ++callerIndex)
    {
        auto expectedSeed = concurrentBaseSeed.offsetBy(callerIndex);

        if (!matchesSeedWaveform(waveforms[callerIndex], expectedSeed))
            return false;
    }

    return true;
}

auto tBatcherCoalescesUpToMaxBatchSizeImmediately =
    test("Batcher/coalescesUpToMaxBatchSizeImmediately") = []
{
    auto recorder = BatchRecorder {};
    auto settings = BatcherSettings {.maxBatchSize = standardMaxBatchSize,
                                     .maxWait = longCoalesceTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {[&recorder](std::span<const Request> requests,
                                        const ResultEmitter& emitResult)
                            {
                                recorder.recordBatch(requests);
                                emitSeededWaveforms(requests, emitResult);
                            },
                            settings};

    auto stopwatch = Time::Stopwatch {};
    auto waveforms = submitConcurrentlyAndWait(batcher, fullCallerGroup);
    auto elapsedMs = stopwatch.elapsedMilliseconds();

    check(elapsedMs < immediateFlushCeilingMs);

    auto batches = recorder.getBatches();
    check(batches.size() == singleItemBatchSize);
    check(batches.front().getItemCount() == standardMaxBatchSize);
    check(hasExpectedWaveforms(waveforms, fullCallerGroup));
};

auto tBatcherFlushesPartialBatchAfterMaxWait =
    test("Batcher/flushesPartialBatchAfterMaxWait") = []
{
    auto recorder = BatchRecorder {};
    auto settings = BatcherSettings {.maxBatchSize = standardMaxBatchSize,
                                     .maxWait = shortPartialTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {[&recorder](std::span<const Request> requests,
                                        const ResultEmitter& emitResult)
                            {
                                recorder.recordBatch(requests);
                                emitSeededWaveforms(requests, emitResult);
                            },
                            settings};

    auto stopwatch = Time::Stopwatch {};
    auto waveforms = submitConcurrentlyAndWait(batcher, partialCallerGroup);
    auto elapsedMs = stopwatch.elapsedMilliseconds();

    check(elapsedMs >= minimumPartialWaitMs);
    check(elapsedMs < maximumPartialWaitMs);

    auto batches = recorder.getBatches();
    check(batches.size() == singleItemBatchSize);
    check(batches.front().getItemCount() == partialCallerGroup.count);
    check(hasExpectedWaveforms(waveforms, partialCallerGroup));
};

auto tBatcherSeparatesDifferentSamplerSteps =
    test("Batcher/separatesDifferentSamplerStepsIntoDistinctBatches") = []
{
    auto recorder = BatchRecorder {};
    auto blockerStarted = TestGate {};
    auto releaseBlocker = TestGate {};

    auto settings = BatcherSettings {.maxBatchSize = standardMaxBatchSize,
                                     .maxWait = fastPartitionTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {
        [&](std::span<const Request> requests, const ResultEmitter& emitResult)
        {
            if (requests.front().seed == blockerSeed.value)
            {
                blockerStarted.open();
                releaseBlocker.wait();
                emitSeededWaveforms(requests, emitResult);
                return;
            }

            recorder.recordBatch(requests);
            emitSeededWaveforms(requests, emitResult);
        },
        settings};

    auto blockerTicket = batcher.submit(makeSeededRequest(blockerSeed));
    blockerStarted.wait();

    auto firstTicket = batcher.submit(makeSeededRequest(firstSeed, defaultSteps));
    auto secondTicket =
        batcher.submit(makeSeededRequest(secondSeed, alternateSteps));
    auto thirdTicket = batcher.submit(makeSeededRequest(thirdSeed, defaultSteps));

    releaseBlocker.open();

    check(matchesSeedWaveform(blockerTicket.wait(), blockerSeed));
    check(matchesSeedWaveform(firstTicket.wait(), firstSeed));
    check(matchesSeedWaveform(secondTicket.wait(), secondSeed));
    check(matchesSeedWaveform(thirdTicket.wait(), thirdSeed));

    auto batches = recorder.getBatches();
    check(batches.size() == pairBatchSize);
    check(batches[0].seeds == Vector<SeedTag> {firstSeed, thirdSeed});
    check(batches[1].seeds == Vector<SeedTag> {secondSeed});
};

auto tBatcherSkipsCancelledTicketBeforeBatchStarts =
    test("Batcher/skipsCancelledTicketBeforeBatchStarts") = []
{
    auto recorder = BatchRecorder {};
    auto blockerStarted = TestGate {};
    auto releaseBlocker = TestGate {};

    auto settings = BatcherSettings {.maxBatchSize = standardMaxBatchSize,
                                     .maxWait = zeroTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {
        [&](std::span<const Request> requests, const ResultEmitter& emitResult)
        {
            if (requests.front().seed == blockerSeed.value)
            {
                blockerStarted.open();
                releaseBlocker.wait();
                emitSeededWaveforms(requests, emitResult);
                return;
            }

            recorder.recordBatch(requests);
            emitSeededWaveforms(requests, emitResult);
        },
        settings};

    auto blockerTicket = batcher.submit(makeSeededRequest(blockerSeed));
    blockerStarted.wait();

    auto cancelledTicket = batcher.submit(makeSeededRequest(cancelledSeed));
    auto keptTicket = batcher.submit(makeSeededRequest(keptSeed));

    check(cancelledTicket.cancel());
    check(cancelledTicket.isCancelled());

    releaseBlocker.open();

    check(matchesSeedWaveform(blockerTicket.wait(), blockerSeed));
    check(matchesSeedWaveform(keptTicket.wait(), keptSeed));
    check(!keptTicket.cancel());

    auto cancelledWaitThrew = false;

    try
    {
        auto unusedWaveform = cancelledTicket.wait();
        check(unusedWaveform.left.empty());
    }
    catch (const TicketCancelledError&)
    {
        cancelledWaitThrew = true;
    }

    check(cancelledWaitThrew);

    auto batches = recorder.getBatches();
    check(batches.size() == singleItemBatchSize);
    check(batches.front().seeds == Vector<SeedTag> {keptSeed});
};

auto tBatcherPropagatesRunnerException =
    test("Batcher/propagatesRunnerExceptionToAllUnfulfilledTickets") = []
{
    constexpr auto failureMessage = "Simulated GPU decode failure";
    auto settings = BatcherSettings {.maxBatchSize = pairBatchSize,
                                     .maxWait = longCoalesceTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {
        [](std::span<const Request> requests, const ResultEmitter& emitResult)
        {
            emitResult(0, makeWaveformForSeed(SeedTag {requests[0].seed}));
            throw std::runtime_error {failureMessage};
        },
        settings};

    auto firstTicket = batcher.submit(makeSeededRequest(firstSeed));
    auto secondTicket = batcher.submit(makeSeededRequest(secondSeed));

    check(matchesSeedWaveform(firstTicket.wait(), firstSeed));

    auto caughtMessage = std::string {};

    try
    {
        auto unusedWaveform = secondTicket.wait();
        check(unusedWaveform.left.empty());
    }
    catch (const std::runtime_error& error)
    {
        caughtMessage = error.what();
    }

    check(caughtMessage == failureMessage);
};

auto tBatcherRefusesSubmissionsPastMaxQueueDepth =
    test("Batcher/refusesSubmissionsPastMaxQueueDepth") = []
{
    auto runnerEntered = TestGate {};
    auto releaseRunner = TestGate {};
    auto firstInvocation = true;

    auto settings = BatcherSettings {.maxBatchSize = singleItemBatchSize,
                                     .maxWait = zeroTimeout,
                                     .maxQueueDepth = cappedQueueDepth};

    auto batcher = Batcher {
        [&](std::span<const Request> requests, const ResultEmitter& emitResult)
        {
            if (firstInvocation)
            {
                firstInvocation = false;
                runnerEntered.open();
                releaseRunner.wait();
            }

            emitSeededWaveforms(requests, emitResult);
        },
        settings};

    auto runningTicket = batcher.submit(makeSeededRequest(blockerSeed));
    runnerEntered.wait();

    auto firstQueuedTicket = batcher.submit(makeSeededRequest(firstSeed));
    auto secondQueuedTicket = batcher.submit(makeSeededRequest(secondSeed));
    check(batcher.getQueuedCount() == cappedQueueDepth);

    auto threwQueueFull = false;

    try
    {
        batcher.submit(makeSeededRequest(thirdSeed));
    }
    catch (const QueueFullError&)
    {
        threwQueueFull = true;
    }

    check(threwQueueFull);

    releaseRunner.open();

    check(matchesSeedWaveform(runningTicket.wait(), blockerSeed));
    check(matchesSeedWaveform(firstQueuedTicket.wait(), firstSeed));
    check(matchesSeedWaveform(secondQueuedTicket.wait(), secondSeed));

    batcher.stop();

    auto threwStopped = false;

    try
    {
        batcher.submit(makeSeededRequest(thirdSeed));
    }
    catch (const BatcherStoppedError&)
    {
        threwStopped = true;
    }

    check(threwStopped);
};

auto tBatcherWakesCallerAsSoonAsItsClipEmits =
    test("Batcher/wakesCallerAsSoonAsItsClipEmits") = []
{
    auto firstEmitted = TestGate {};
    auto releaseSecondDecode = TestGate {};

    auto settings = BatcherSettings {.maxBatchSize = pairBatchSize,
                                     .maxWait = longCoalesceTimeout,
                                     .maxQueueDepth = standardMaxQueueDepth};

    auto batcher = Batcher {
        [&](std::span<const Request> requests, const ResultEmitter& emitResult)
        {
            emitResult(0, makeWaveformForSeed(SeedTag {requests[0].seed}));
            firstEmitted.open();
            releaseSecondDecode.wait();
            emitResult(1, makeWaveformForSeed(SeedTag {requests[1].seed}));
        },
        settings};

    auto firstTicket = batcher.submit(makeSeededRequest(firstSeed));
    auto secondTicket = batcher.submit(makeSeededRequest(secondSeed));

    firstEmitted.wait();
    check(matchesSeedWaveform(firstTicket.wait(), firstSeed));
    check(!secondTicket.isReady());

    releaseSecondDecode.open();
    check(matchesSeedWaveform(secondTicket.wait(), secondSeed));
};

auto tDeriveBatchSeedDeterministicallyExpandsFromBaseSeed =
    test("Batcher/deriveBatchSeedKeepsBaseSeedAndExpandsDeterministically") = []
{
    constexpr auto baseSeedA = std::uint64_t {1337};
    constexpr auto baseSeedB = std::uint64_t {1338};
    constexpr auto batchLength = 16;

    check(deriveBatchSeed({.baseSeed = baseSeedA, .itemOffset = 0}) == baseSeedA);

    auto derivedA = Vector<std::uint64_t> {};

    for (auto index = 0; index < batchLength; ++index)
    {
        auto seed = deriveBatchSeed({.baseSeed = baseSeedA, .itemOffset = index});
        auto repeated =
            deriveBatchSeed({.baseSeed = baseSeedA, .itemOffset = index});
        check(seed == repeated);
        check(!derivedA.contains(seed));
        derivedA.add(seed);

        auto otherBase =
            deriveBatchSeed({.baseSeed = baseSeedB, .itemOffset = index});
        check(seed != otherBase);
    }
};

class ScopedTempDirectory
{
public:
    explicit ScopedTempDirectory(std::string_view prefix)
        : directory(Files::nonexistentChild(FilePath::tempDirectory(), prefix, ""))
    {
        Files::createDirectories(directory);
    }

    ~ScopedTempDirectory() { Files::removeAll(directory); }

    const FilePath& getPath() const { return directory; }

private:
    FilePath directory;
};

auto tResolveCheckpointsFromDirectoryFindsFilesAndRejectsMissingOnes = test(
    "Batcher/resolveCheckpointsFromDirectoryFindsFilesAndRejectsMissingOnes") = []
{
    auto tempDirectory = ScopedTempDirectory {"sa3-checkpoint-dir-test-"};
    const auto root = tempDirectory.getPath();
    const auto expectedModel = root / "model.safetensors";
    const auto expectedTokenizer = root / "t5gemma-b-b-ul2/tokenizer.json";
    const auto expectedTextEncoder = root / "t5gemma-b-b-ul2/model.safetensors";

    Files::writeFile(expectedModel, "model");
    Files::writeFile(expectedTokenizer, "tokenizer");
    Files::writeFile(expectedTextEncoder, "text-encoder");

    const auto resolved = resolveCheckpointsFromDirectory(root);
    check(resolved.model == expectedModel);
    check(resolved.tokenizer == expectedTokenizer);
    check(resolved.textEncoder == expectedTextEncoder);

    check(Files::removeFile(expectedTokenizer));

    auto missingErrorMessage = std::string {};

    try
    {
        auto unusedCheckpoints = resolveCheckpointsFromDirectory(root);
        check(unusedCheckpoints.model.empty());
    }
    catch (const std::runtime_error& error)
    {
        missingErrorMessage = error.what();
    }

    check(!missingErrorMessage.empty());
    check(missingErrorMessage.find(expectedTokenizer.str()) != std::string::npos);
};
} // namespace BatcherTests
