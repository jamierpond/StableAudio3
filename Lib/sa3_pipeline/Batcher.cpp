#include "Batcher.h"

#include <eacp/GPU/Device/Device.h>

#include <cstdint>
#include <optional>
#include <utility>

namespace eacp::SA3Pipeline
{
namespace
{
constexpr auto batcherThreadName = "SA3 Batcher";

enum class TicketPhase
{
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled
};

enum class BatchSlotState : std::uint8_t
{
    Pending,
    Emitted
};

struct WorkerOwnedModelState
{
    GPU::Device device;
    OwningPointer<Model> model;
};

void validateBatcherSettings(const BatcherSettings& settingsToCheck)
{
    if (settingsToCheck.maxBatchSize <= 0)
        throw std::invalid_argument {"Batcher maxBatchSize must be positive"};

    if (settingsToCheck.maxQueueDepth <= 0)
        throw std::invalid_argument {"Batcher maxQueueDepth must be positive"};
}

BatchRunnerFactory makeModelRunnerFactory(ModelWorkerOptions workerOptions)
{
    if (!workerOptions.executeBatch)
        throw std::invalid_argument {"ModelWorkerOptions requires executeBatch"};

    return [options = std::move(workerOptions)]() -> BatchRunner
    {
        // GPU::Device binds ownership to the worker thread that constructs it.
        auto owned = std::make_shared<WorkerOwnedModelState>();

        if (!owned->device.isValid())
            throw std::runtime_error {
                "Could not create GPU device on batcher worker"};

        owned->model = load(
            options.checkpoints, options.modelName, owned->device, options.onLoaded);

        if (owned->model == nullptr)
            throw std::runtime_error {"Could not load model on batcher worker"};

        return
            [owned, execute = options.executeBatch](
                std::span<const Request> requests, const ResultEmitter& emitResult)
        { execute(*owned->model, owned->device, requests, emitResult); };
    };
}
} // namespace

struct BatchTicket::SharedState
{
    explicit SharedState(Callback onCancelledToUse)
        : onCancelled(std::move(onCancelledToUse))
    {
    }

    bool tryStartExecution()
    {
        auto lock = Threads::ScopedLock {mutex};

        if (phase != TicketPhase::Queued)
            return false;

        phase = TicketPhase::Running;
        return true;
    }

    void completeWithWaveform(SA3Codec::StereoWaveform&& generatedWaveform)
    {
        {
            auto lock = Threads::ScopedLock {mutex};
            waveform = std::move(generatedWaveform);
            phase = TicketPhase::Completed;
        }

        condition.notifyAll();
    }

    void failWithException(std::exception_ptr capturedError)
    {
        {
            auto lock = Threads::ScopedLock {mutex};

            if (phase != TicketPhase::Queued && phase != TicketPhase::Running)
                return;

            error = std::move(capturedError);
            phase = TicketPhase::Failed;
        }

        condition.notifyAll();
    }

    bool cancelIfQueued()
    {
        auto wasQueued = false;

        {
            auto lock = Threads::ScopedLock {mutex};

            if (phase == TicketPhase::Queued)
            {
                phase = TicketPhase::Cancelled;
                wasQueued = true;
            }
        }

        if (!wasQueued)
            return false;

        condition.notifyAll();
        onCancelled();
        return true;
    }

    bool isCancelled() const
    {
        auto lock = Threads::ScopedLock {mutex};
        return phase == TicketPhase::Cancelled;
    }

    bool isReady() const
    {
        auto lock = Threads::ScopedLock {mutex};
        return phase == TicketPhase::Completed || phase == TicketPhase::Failed;
    }

    SA3Codec::StereoWaveform waitForWaveform()
    {
        auto lock = Threads::ScopedLock {mutex};
        condition.wait(lock,
                       [&]
                       {
                           return phase == TicketPhase::Completed
                                  || phase == TicketPhase::Failed
                                  || phase == TicketPhase::Cancelled;
                       });

        if (phase == TicketPhase::Cancelled)
        {
            throw TicketCancelledError {
                "Batch ticket was cancelled before execution"};
        }

        if (phase == TicketPhase::Failed)
            std::rethrow_exception(error);

        if (!waveform.has_value())
            throw std::logic_error {"Batch ticket waveform was already consumed"};

        auto output = std::move(*waveform);
        waveform.reset();
        return output;
    }

    mutable Threads::Mutex mutex;
    Threads::ConditionVariable condition;
    TicketPhase phase = TicketPhase::Queued;
    std::optional<SA3Codec::StereoWaveform> waveform;
    std::exception_ptr error;
    Callback onCancelled = [] {};
};

void executeModelBatch(Model& model,
                       GPU::Device& device,
                       std::span<const Request> requests,
                       const ResultEmitter& emitResult)
{
    generateBatch(model, requests, device, emitResult);
}

BatchTicket::BatchTicket(std::shared_ptr<SharedState> stateToUse)
    : state(std::move(stateToUse))
{
}

SA3Codec::StereoWaveform BatchTicket::wait()
{
    if (!state)
        throw std::logic_error {"Cannot wait on a moved-from BatchTicket"};

    return state->waitForWaveform();
}

bool BatchTicket::cancel()
{
    if (!state)
        return false;

    return state->cancelIfQueued();
}

bool BatchTicket::isCancelled() const
{
    if (!state)
        return false;

    return state->isCancelled();
}

bool BatchTicket::isReady() const
{
    if (!state)
        return false;

    return state->isReady();
}

Batcher::Batcher(BatchRunner runnerToUse, BatcherSettings settingsToUse)
    : Batcher(
          [runner = std::move(runnerToUse)]() mutable -> BatchRunner
          {
              if (!runner)
              {
                  throw std::invalid_argument {
                      "Batcher requires a non-empty BatchRunner"};
              }

              return std::move(runner);
          },
          settingsToUse)
{
}

Batcher::Batcher(BatchRunnerFactory makeRunnerOnWorker,
                 BatcherSettings settingsToUse)
    : settings(settingsToUse)
    , queue(std::make_shared<SharedQueue>())
    , worker(Threads::ThreadOptions {.name = batcherThreadName})
{
    validateBatcherSettings(settings);

    if (!makeRunnerOnWorker)
    {
        throw std::invalid_argument {
            "Batcher requires a non-empty BatchRunnerFactory"};
    }

    worker.start([this, factory = std::move(makeRunnerOnWorker)]
                 { runWorkerThread(factory); });

    auto startupErrorToRethrow = std::exception_ptr {};

    {
        auto lock = Threads::ScopedLock {startupMutex};
        startupCondition.wait(lock, [&] { return startupFinished; });
        startupErrorToRethrow = startupError;
    }

    if (startupErrorToRethrow != nullptr)
    {
        worker.join();
        std::rethrow_exception(startupErrorToRethrow);
    }
}

Batcher::Batcher(ModelWorkerOptions workerOptions, BatcherSettings settingsToUse)
    : Batcher(makeModelRunnerFactory(std::move(workerOptions)), settingsToUse)
{
}

Batcher::Batcher(const CheckpointFiles& checkpoints,
                 std::string modelName,
                 BatcherSettings settingsToUse,
                 LoadedPart onLoaded)
    : Batcher(ModelWorkerOptions {.checkpoints = checkpoints,
                                  .modelName = std::move(modelName),
                                  .onLoaded = std::move(onLoaded)},
              settingsToUse)
{
}

Batcher::~Batcher()
{
    stop();
    worker.join();
}

BatchTicket Batcher::submit(Request request)
{
    auto notifyQueueOnCancel = [weakQueue = std::weak_ptr<SharedQueue> {queue}]
    {
        if (auto lockedQueue = weakQueue.lock())
        {
            auto queueLock = Threads::ScopedLock {lockedQueue->mutex};
            lockedQueue->condition.notifyAll();
        }
    };

    auto ticketState =
        std::make_shared<BatchTicket::SharedState>(std::move(notifyQueueOnCancel));

    {
        auto lock = Threads::ScopedLock {queue->mutex};

        if (queue->stopping)
            throw BatcherStoppedError {"Batcher has stopped accepting requests"};

        pruneCancelledEntries(queue->entries);

        if (queue->entries.size() >= settings.maxQueueDepth)
            throw QueueFullError {"Batcher queue has reached maxQueueDepth"};

        queue->entries.create(QueuedEntry {
            .request = std::move(request),
            .deadline = Threads::SteadyDeadline::after(settings.maxWait),
            .ticket = ticketState});
        queue->condition.notifyAll();
    }

    return BatchTicket {std::move(ticketState)};
}

void Batcher::stop()
{
    auto lock = Threads::ScopedLock {queue->mutex};
    queue->stopping = true;
    queue->condition.notifyAll();
}

const BatcherSettings& Batcher::getSettings() const
{
    return settings;
}

int Batcher::getQueuedCount() const
{
    auto lock = Threads::ScopedLock {queue->mutex};
    return queue->entries.countIf([](const QueuedEntry& entry)
                                  { return !entry.ticket->isCancelled(); });
}

void Batcher::runWorkerThread(const BatchRunnerFactory& makeRunnerOnWorker)
{
    auto runner = BatchRunner {};

    try
    {
        runner = makeRunnerOnWorker();

        if (!runner)
        {
            throw std::invalid_argument {
                "BatchRunnerFactory returned an empty BatchRunner"};
        }
    }
    catch (...)
    {
        auto lock = Threads::ScopedLock {startupMutex};
        startupError = std::current_exception();
        startupFinished = true;
        startupCondition.notifyAll();
        return;
    }

    {
        auto lock = Threads::ScopedLock {startupMutex};
        startupFinished = true;
        startupCondition.notifyAll();
    }

    runBatchLoop(runner);
}

void Batcher::runBatchLoop(const BatchRunner& runner)
{
    while (true)
    {
        auto batch = ClaimedBatch {};

        {
            auto lock = Threads::ScopedLock {queue->mutex};

            if (!waitForNextHeadEntry(lock))
                break;

            auto headSteps = queue->entries.front().request.samplerSteps;
            auto headDeadline = queue->entries.front().deadline;
            auto headTicket = queue->entries.front().ticket;

            queue->condition.waitUntil(
                lock,
                headDeadline,
                [&]
                {
                    return queue->stopping || headTicket->isCancelled()
                           || countCompatibleReadyEntries(queue->entries, headSteps)
                                  >= settings.maxBatchSize;
                });

            if (headTicket->isCancelled())
            {
                pruneCancelledEntries(queue->entries);
                continue;
            }

            batch = claimCompatibleBatch(headSteps);

            if (batch.requests.empty())
                continue;
        }

        executeClaimedBatch(runner, batch);
    }

    failRemainingQueuedEntries();
}

bool Batcher::waitForNextHeadEntry(Threads::ScopedLock& lock)
{
    queue->condition.wait(lock,
                          [&]
                          {
                              pruneCancelledEntries(queue->entries);
                              return queue->stopping || !queue->entries.empty();
                          });

    return !queue->entries.empty();
}

Batcher::ClaimedBatch Batcher::claimCompatibleBatch(int targetSamplerSteps)
{
    auto claimed = ClaimedBatch {};
    auto remaining = Vector<QueuedEntry> {};
    remaining.reserve(queue->entries.size());

    for (auto& entry: queue->entries)
    {
        auto canJoinBatch = claimed.requests.size() < settings.maxBatchSize
                            && entry.request.samplerSteps == targetSamplerSteps;

        if (canJoinBatch && entry.ticket->tryStartExecution())
        {
            claimed.requests.add(std::move(entry.request));
            claimed.tickets.add(std::move(entry.ticket));
            continue;
        }

        if (!entry.ticket->isCancelled())
            remaining.add(std::move(entry));
    }

    queue->entries = std::move(remaining);
    return claimed;
}

void Batcher::pruneCancelledEntries(Vector<QueuedEntry>& entries)
{
    entries.eraseIf([](const QueuedEntry& entry)
                    { return entry.ticket->isCancelled(); });
}

int Batcher::countCompatibleReadyEntries(const Vector<QueuedEntry>& entries,
                                         int targetSamplerSteps)
{
    return entries.countIf(
        [targetSamplerSteps](const QueuedEntry& entry)
        {
            return entry.request.samplerSteps == targetSamplerSteps
                   && !entry.ticket->isCancelled();
        });
}

struct Batcher::EmissionState
{
    explicit EmissionState(
        Vector<std::shared_ptr<BatchTicket::SharedState>>& ticketsToFulfill)
        : tickets(ticketsToFulfill)
    {
        slotStates.resize(tickets.size(), BatchSlotState::Pending);
    }

    void emitAt(std::size_t index, SA3Codec::StereoWaveform waveform)
    {
        if (index >= tickets.getSize())
            throw std::out_of_range {
                "BatchRunner emitted an out-of-range batch index"};

        auto batchIndex = static_cast<int>(index);

        if (slotStates[batchIndex] == BatchSlotState::Emitted)
            throw std::logic_error {
                "BatchRunner emitted duplicate result for batch index"};

        slotStates[batchIndex] = BatchSlotState::Emitted;
        tickets[batchIndex]->completeWithWaveform(std::move(waveform));
    }

    void failPendingSlots(const std::exception_ptr& capturedError)
    {
        auto itemCount = tickets.size();

        for (int index = 0; index < itemCount; ++index)
        {
            if (slotStates[index] == BatchSlotState::Pending)
                tickets[index]->failWithException(capturedError);
        }
    }

    Vector<std::shared_ptr<BatchTicket::SharedState>>& tickets;
    Vector<BatchSlotState> slotStates;
};

void Batcher::executeClaimedBatch(const BatchRunner& runner, ClaimedBatch& batch)
{
    auto emission = EmissionState {batch.tickets};
    auto emitResult = [&](std::size_t index, SA3Codec::StereoWaveform waveform)
    { emission.emitAt(index, std::move(waveform)); };

    auto requestsSpan =
        std::span<const Request> {batch.requests.data(), batch.requests.getSize()};

    try
    {
        runner(requestsSpan, emitResult);
    }
    catch (...)
    {
        emission.failPendingSlots(std::current_exception());
        return;
    }

    auto missingResultError = std::make_exception_ptr(
        std::runtime_error {"BatchRunner finished without emitting every result"});
    emission.failPendingSlots(missingResultError);
}

void Batcher::failRemainingQueuedEntries()
{
    auto abandoned = Vector<QueuedEntry> {};

    {
        auto lock = Threads::ScopedLock {queue->mutex};
        abandoned = std::move(queue->entries);
    }

    auto stoppedError = std::make_exception_ptr(
        BatcherStoppedError {"Batcher stopped before executing queued request"});

    for (auto& entry: abandoned)
        entry.ticket->failWithException(stoppedError);
}
} // namespace eacp::SA3Pipeline
