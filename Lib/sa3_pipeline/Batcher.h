#pragma once

#include "Pipeline.h"

#include <eacp/Core/Threads/Mutex.h>
#include <eacp/Core/Threads/Thread.h>
#include <eacp/Core/Utils/Containers.h>
#include <eacp/Core/Utils/Time.h>

#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace eacp::SA3Pipeline
{
inline constexpr auto defaultMaxBatchSize = 4;
inline constexpr auto defaultMaxWaitMilliseconds = 20;
inline constexpr auto defaultMaxQueueDepth = 64;

struct QueueFullError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct BatcherStoppedError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct TicketCancelledError : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

struct BatcherSettings
{
    int maxBatchSize = defaultMaxBatchSize;
    Time::MS maxWait {defaultMaxWaitMilliseconds};
    int maxQueueDepth = defaultMaxQueueDepth;
};

using ResultEmitter = ClipDecodedCallback;
using BatchRunner = std::function<void(std::span<const Request> requests,
                                       const ResultEmitter& emitResult)>;
using BatchRunnerFactory = std::function<BatchRunner()>;
using ModelBatchExecutor = std::function<void(Model& model,
                                              GPU::Device& device,
                                              std::span<const Request> requests,
                                              const ResultEmitter& emitResult)>;

void executeModelBatch(Model& model,
                       GPU::Device& device,
                       std::span<const Request> requests,
                       const ResultEmitter& emitResult);

struct ModelWorkerOptions
{
    CheckpointFiles checkpoints;
    std::string modelName = "small";
    LoadedPart onLoaded = [](const std::string&) {};
    ModelBatchExecutor executeBatch = executeModelBatch;
};

class BatchTicket
{
public:
    BatchTicket(BatchTicket&&) noexcept = default;
    BatchTicket& operator=(BatchTicket&&) noexcept = default;

    BatchTicket(const BatchTicket&) = delete;
    BatchTicket& operator=(const BatchTicket&) = delete;

    SA3Codec::StereoWaveform wait();
    bool cancel();

    [[nodiscard]] bool isCancelled() const;
    [[nodiscard]] bool isReady() const;

private:
    friend class Batcher;

    struct SharedState;
    explicit BatchTicket(std::shared_ptr<SharedState> stateToUse);

    std::shared_ptr<SharedState> state;
};

using PendingWaveform = BatchTicket;

class Batcher
{
public:
    explicit Batcher(BatchRunner runnerToUse, BatcherSettings settingsToUse = {});
    explicit Batcher(BatchRunnerFactory makeRunnerOnWorker,
                     BatcherSettings settingsToUse = {});
    explicit Batcher(ModelWorkerOptions workerOptions,
                     BatcherSettings settingsToUse = {});
    Batcher(
        const CheckpointFiles& checkpoints,
        std::string modelName = "small",
        BatcherSettings settingsToUse = {},
        LoadedPart onLoaded = [](const std::string&) {});
    ~Batcher();

    Batcher(const Batcher&) = delete;
    Batcher& operator=(const Batcher&) = delete;

    BatchTicket submit(Request request);
    void stop();

    [[nodiscard]] const BatcherSettings& getSettings() const;
    [[nodiscard]] int getQueuedCount() const;

private:
    struct QueuedEntry
    {
        Request request;
        Threads::SteadyDeadline deadline;
        std::shared_ptr<BatchTicket::SharedState> ticket;
    };

    struct SharedQueue
    {
        mutable Threads::Mutex mutex;
        Threads::ConditionVariable condition;
        Vector<QueuedEntry> entries;
        bool stopping = false;
    };

    struct ClaimedBatch
    {
        Vector<Request> requests;
        Vector<std::shared_ptr<BatchTicket::SharedState>> tickets;
    };

    struct EmissionState;

    void runWorkerThread(const BatchRunnerFactory& makeRunnerOnWorker);
    void runBatchLoop(const BatchRunner& runner);
    bool waitForNextHeadEntry(Threads::ScopedLock& lock);
    ClaimedBatch claimCompatibleBatch(int targetSamplerSteps);
    static void pruneCancelledEntries(Vector<QueuedEntry>& entries);
    static int countCompatibleReadyEntries(const Vector<QueuedEntry>& entries,
                                           int targetSamplerSteps);
    static void executeClaimedBatch(const BatchRunner& runner, ClaimedBatch& batch);
    void failRemainingQueuedEntries();

    BatcherSettings settings;
    std::shared_ptr<SharedQueue> queue;
    Threads::Mutex startupMutex;
    Threads::ConditionVariable startupCondition;
    bool startupFinished = false;
    std::exception_ptr startupError;
    Threads::Thread worker;
};
} // namespace eacp::SA3Pipeline
