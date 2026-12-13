#include "BatchTestSupport.h"

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_dit/Ops.h>
#include <sa3_dit/SA3DiT.h>

#include <cmath>
#include <span>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;
using namespace eacp::SA3DiT;
using namespace eacp::SA3DiT::TestSupport;

namespace
{
constexpr auto exactBitwiseTolerance = 0.f;
constexpr auto fourierReferenceTolerance = 1.0e-5f;
constexpr auto adaLNTolerance = 1.0e-4f;
constexpr auto sigmoidGateTolerance = 1.0e-3f;
constexpr auto broadcastRowTolerance = 1.0e-5f;
constexpr auto syntheticBatchTolerance = 1.0e-6f;

constexpr auto unitBatchSize = 3;
constexpr auto unitSegmentRows = 4;
constexpr auto unitColumns = 2;
constexpr auto modulationPartCount = 6;
constexpr auto fourierBatchFeatureDim = 8;
constexpr auto fourierMinFrequency = 0.5f;
constexpr auto fourierMaxFrequency = 10000.f;

void checkCloseToExpected(std::span<const float> actual,
                          const Vector<float>& expected,
                          float tolerance)
{
    auto expectedSpan = std::span<const float> {expected.data(), expected.getSize()};
    check(calculateMaxAbsDifference({actual, expectedSpan}) <= tolerance);
}
} // namespace

auto tExpoFourierFeaturesConstantFrequency =
    test("SA3DiT/expoFourierFeaturesMatchesReferenceAtConstantFrequency") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto quarterTurnValue = 0.25f;
    constexpr auto unitFrequency = 1.0f;
    auto commands = device.makeCommandBuffer();
    auto features = Tensor::uninitializedF32({1, unitColumns}, device);

    {
        auto pass = commands.beginCompute();
        features = expoFourierFeatures(
            pass,
            {quarterTurnValue, unitColumns, {unitFrequency, unitFrequency}},
            device);
    }

    commands.commit();

    auto actual = features.toHostF32();
    checkCloseToExpected(
        actual, Vector<float> {0.f, 1.f}, fourierReferenceTolerance);
};

auto tExpoFourierFeaturesZeroValue =
    test("SA3DiT/expoFourierFeaturesIsAllCosOneAtZero") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto featureDim = 4;
    auto commands = device.makeCommandBuffer();
    auto features = Tensor::uninitializedF32({1, featureDim}, device);

    {
        auto pass = commands.beginCompute();
        features = expoFourierFeatures(
            pass,
            {0.f, featureDim, {fourierMinFrequency, fourierMaxFrequency}},
            device);
    }

    commands.commit();

    auto actual = features.toHostF32();
    checkCloseToExpected(
        actual, Vector<float> {1.f, 1.f, 0.f, 0.f}, fourierReferenceTolerance);
};

auto tExpoFourierFeaturesBatch =
    test("SA3DiT/expoFourierFeaturesBatchMatchesSoloRuns") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto hostValues = Vector<float> {0.15f, 0.5f, 0.85f};
    auto valuesTensor =
        Tensor::fromHostF32(hostValues.data(), {unitBatchSize}, device);
    auto frequencies = FrequencyRange {fourierMinFrequency, fourierMaxFrequency};

    auto commands = device.makeCommandBuffer();
    auto batched =
        Tensor::uninitializedF32({unitBatchSize, fourierBatchFeatureDim}, device);
    auto soloZero = Tensor::uninitializedF32({1, fourierBatchFeatureDim}, device);
    auto soloOne = Tensor::uninitializedF32({1, fourierBatchFeatureDim}, device);
    auto soloTwo = Tensor::uninitializedF32({1, fourierBatchFeatureDim}, device);

    {
        auto pass = commands.beginCompute();
        batched = expoFourierFeaturesBatch(
            pass, {valuesTensor, fourierBatchFeatureDim, frequencies}, device);
        soloZero = expoFourierFeatures(
            pass, {hostValues[0], fourierBatchFeatureDim, frequencies}, device);
        soloOne = expoFourierFeatures(
            pass, {hostValues[1], fourierBatchFeatureDim, frequencies}, device);
        soloTwo = expoFourierFeatures(
            pass, {hostValues[2], fourierBatchFeatureDim, frequencies}, device);
    }

    commands.commit();

    auto expected = Vector<float> {};
    for (auto val: soloZero.toHostF32())
    {
        expected.add(val);
    }
    for (auto val: soloOne.toHostF32())
    {
        expected.add(val);
    }
    for (auto val: soloTwo.toHostF32())
    {
        expected.add(val);
    }

    auto actual = batched.toHostF32();
    checkCloseToExpected(actual, expected, exactBitwiseTolerance);
};

auto tAdaLNModulate = test("SA3DiT/adaLNModulateMatchesReference") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto xHost = Vector<float> {1.f, 2.f, 3.f, 4.f};
    auto scaleHost = Vector<float> {0.f, 1.f};
    auto shiftHost = Vector<float> {10.f, 0.f};

    auto x = Tensor::fromHostF32(xHost.data(), {unitColumns, unitColumns}, device);
    auto scale = Tensor::fromHostF32(scaleHost.data(), {unitColumns}, device);
    auto shift = Tensor::fromHostF32(shiftHost.data(), {unitColumns}, device);

    auto commands = device.makeCommandBuffer();
    auto result = Tensor::uninitializedF32({unitColumns, unitColumns}, device);

    {
        auto pass = commands.beginCompute();
        result = adaLNModulate(pass, x, {scale, shift}, device);
    }

    commands.commit();

    auto actual = result.toHostF32();
    checkCloseToExpected(
        actual, Vector<float> {11.f, 4.f, 13.f, 8.f}, adaLNTolerance);
};

auto tAdaLNModulateSegmented =
    test("SA3DiT/adaLNModulateSegmentedMatchesSoloRuns") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto totalRows = unitBatchSize * unitSegmentRows;
    constexpr auto modCols = modulationPartCount * unitColumns;
    constexpr auto seedInput = std::uint64_t {11};
    constexpr auto seedMod = std::uint64_t {12};

    auto xHost = makeDeterministicFloats({totalRows * unitColumns, seedInput});
    auto modHost = makeDeterministicFloats({unitBatchSize * modCols, seedMod});

    auto x = Tensor::fromHostF32(xHost.data(), {totalRows, unitColumns}, device);
    auto mod = Tensor::fromHostF32(modHost.data(), {unitBatchSize, modCols}, device);

    auto expected = Vector<float> {};

    for (auto segment = 0; segment < unitBatchSize; ++segment)
    {
        auto segInput = Tensor::fromHostF32(
            xHost.data() + segment * unitSegmentRows * unitColumns,
            {unitSegmentRows, unitColumns},
            device);
        auto segScale = Tensor::fromHostF32(
            modHost.data() + segment * modCols, {unitColumns}, device);
        auto segShift = Tensor::fromHostF32(
            modHost.data() + segment * modCols + unitColumns, {unitColumns}, device);

        auto soloCmds = device.makeCommandBuffer();
        auto soloOut =
            Tensor::uninitializedF32({unitSegmentRows, unitColumns}, device);
        {
            auto pass = soloCmds.beginCompute();
            soloOut = adaLNModulate(pass, segInput, {segScale, segShift}, device);
        }
        soloCmds.commit();

        for (auto val: soloOut.toHostF32())
        {
            expected.add(val);
        }
    }

    auto commands = device.makeCommandBuffer();
    auto batched = Tensor::uninitializedF32({totalRows, unitColumns}, device);
    {
        auto pass = commands.beginCompute();
        batched = adaLNModulate(pass,
                                x,
                                {mod.columns(0, unitColumns),
                                 mod.columns(unitColumns, unitColumns),
                                 unitSegmentRows},
                                device);
    }
    commands.commit();

    auto actual = batched.toHostF32();
    checkCloseToExpected(actual, expected, exactBitwiseTolerance);
};

auto tSigmoidGate = test("SA3DiT/sigmoidGateMatchesReference") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto xHost = Vector<float> {2.f, 4.f};
    auto gateHost = Vector<float> {0.f, 100.f};
    auto x = Tensor::fromHostF32(xHost.data(), {1, unitColumns}, device);
    auto gate = Tensor::fromHostF32(gateHost.data(), {unitColumns}, device);

    auto commands = device.makeCommandBuffer();
    auto result = Tensor::uninitializedF32({1, unitColumns}, device);

    {
        auto pass = commands.beginCompute();
        result = sigmoidGate(pass, x, gate, device);
    }

    commands.commit();

    constexpr auto firstInputValue = 2.f;
    auto expectedFirst = firstInputValue * (1.f / (1.f + std::exp(-1.f)));
    auto actual = result.toHostF32();
    checkCloseToExpected(
        actual, Vector<float> {expectedFirst, 0.f}, sigmoidGateTolerance);
};

auto tSigmoidGateSegmented = test("SA3DiT/sigmoidGateSegmentedMatchesSoloRuns") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto totalRows = unitBatchSize * unitSegmentRows;
    constexpr auto modCols = modulationPartCount * unitColumns;
    constexpr auto gateSliceIndex = 2;
    constexpr auto gateOffset = gateSliceIndex * unitColumns;
    constexpr auto seedInput = std::uint64_t {21};
    constexpr auto seedMod = std::uint64_t {22};

    auto xHost = makeDeterministicFloats({totalRows * unitColumns, seedInput});
    auto modHost = makeDeterministicFloats({unitBatchSize * modCols, seedMod});

    auto x = Tensor::fromHostF32(xHost.data(), {totalRows, unitColumns}, device);
    auto mod = Tensor::fromHostF32(modHost.data(), {unitBatchSize, modCols}, device);

    auto expected = Vector<float> {};

    for (auto segment = 0; segment < unitBatchSize; ++segment)
    {
        auto segInput = Tensor::fromHostF32(
            xHost.data() + segment * unitSegmentRows * unitColumns,
            {unitSegmentRows, unitColumns},
            device);
        auto segGate = Tensor::fromHostF32(
            modHost.data() + segment * modCols + gateOffset, {unitColumns}, device);

        auto soloCmds = device.makeCommandBuffer();
        auto soloOut =
            Tensor::uninitializedF32({unitSegmentRows, unitColumns}, device);
        {
            auto pass = soloCmds.beginCompute();
            soloOut = sigmoidGate(pass, segInput, segGate, device);
        }
        soloCmds.commit();

        for (auto val: soloOut.toHostF32())
        {
            expected.add(val);
        }
    }

    auto commands = device.makeCommandBuffer();
    auto batched = Tensor::uninitializedF32({totalRows, unitColumns}, device);
    {
        auto pass = commands.beginCompute();
        batched =
            sigmoidGate(pass,
                        x,
                        {mod.columns(gateOffset, unitColumns), unitSegmentRows},
                        device);
    }
    commands.commit();

    auto actual = batched.toHostF32();
    checkCloseToExpected(actual, expected, exactBitwiseTolerance);
};

auto tAddBroadcastRow = test("SA3DiT/addBroadcastRowSkipsRowsBeforeStart") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto singleSegmentRows = 3;
    constexpr auto prefixRows = 1;
    auto xHost = Vector<float> {1.f, 1.f, 2.f, 2.f, 3.f, 3.f};
    auto addendHost = Vector<float> {10.f, 20.f};

    auto x =
        Tensor::fromHostF32(xHost.data(), {singleSegmentRows, unitColumns}, device);
    auto addend = Tensor::fromHostF32(addendHost.data(), {unitColumns}, device);

    auto commands = device.makeCommandBuffer();
    auto result = Tensor::uninitializedF32({singleSegmentRows, unitColumns}, device);

    {
        auto pass = commands.beginCompute();
        result = addBroadcastRow(pass, x, {addend, prefixRows}, device);
    }

    commands.commit();

    auto actual = result.toHostF32();
    checkCloseToExpected(actual,
                         Vector<float> {1.f, 1.f, 12.f, 22.f, 13.f, 23.f},
                         broadcastRowTolerance);
};

auto tAddBroadcastRowSegmented =
    test("SA3DiT/addBroadcastRowSegmentedMatchesSoloRuns") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto totalRows = unitBatchSize * unitSegmentRows;
    constexpr auto prefixRows = 1;
    constexpr auto seedInput = std::uint64_t {31};
    constexpr auto seedAddend = std::uint64_t {32};

    auto xHost = makeDeterministicFloats({totalRows * unitColumns, seedInput});
    auto addendHost =
        makeDeterministicFloats({unitBatchSize * unitColumns, seedAddend});

    auto x = Tensor::fromHostF32(xHost.data(), {totalRows, unitColumns}, device);
    auto addend =
        Tensor::fromHostF32(addendHost.data(), {unitBatchSize, unitColumns}, device);

    auto expected = Vector<float> {};

    for (auto segment = 0; segment < unitBatchSize; ++segment)
    {
        auto segInput = Tensor::fromHostF32(
            xHost.data() + segment * unitSegmentRows * unitColumns,
            {unitSegmentRows, unitColumns},
            device);
        auto segAddend = Tensor::fromHostF32(
            addendHost.data() + segment * unitColumns, {unitColumns}, device);

        auto soloCmds = device.makeCommandBuffer();
        auto soloOut =
            Tensor::uninitializedF32({unitSegmentRows, unitColumns}, device);
        {
            auto pass = soloCmds.beginCompute();
            soloOut =
                addBroadcastRow(pass, segInput, {segAddend, prefixRows}, device);
        }
        soloCmds.commit();

        for (auto val: soloOut.toHostF32())
        {
            expected.add(val);
        }
    }

    auto commands = device.makeCommandBuffer();
    auto batched = Tensor::uninitializedF32({totalRows, unitColumns}, device);
    {
        auto pass = commands.beginCompute();
        batched =
            addBroadcastRow(pass, x, {addend, prefixRows, unitSegmentRows}, device);
    }
    commands.commit();

    auto actual = batched.toHostF32();
    checkCloseToExpected(actual, expected, exactBitwiseTolerance);
};

auto tSqueezeTrailingUnitDim =
    test("SA3DiT/squeezeTrailingUnitDimDropsKernelDim") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto xHost = Vector<float> {1.f, 2.f, 3.f, 4.f};
    auto x =
        Tensor::fromHostF32(xHost.data(), {unitColumns, unitColumns, 1}, device);
    auto squeezed = squeezeTrailingUnitDim(std::move(x));

    check(squeezed.rank() == unitColumns);
    check(squeezed.dim(0) == unitColumns);
    check(squeezed.dim(1) == unitColumns);
};

auto tForwardBatchMixedLengthsSynthetic =
    test("SA3DiT/forwardBatchMixedLengthsMatchesSoloStandardAndDifferential") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto standardWeights = makeSyntheticWeights({false}, device);
    verifyMixedLengthBatchMatchesSolo(
        {standardWeights, device, syntheticBatchTolerance});

    auto differentialWeights = makeSyntheticWeights({true}, device);
    verifyMixedLengthBatchMatchesSolo(
        {differentialWeights, device, syntheticBatchTolerance});
};
