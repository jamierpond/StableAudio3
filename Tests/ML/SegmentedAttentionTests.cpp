#include <NanoTest/NanoTest.h>

#include <eacp/Core/Utils/Containers.h>
#include <eacp/GPU/CommandBuffer/CommandBuffer.h>
#include <eacp/GPU/Device/Device.h>
#include <eacp/GPU/Frame/ComputePass.h>
#include <sa3_ml/Kernels/Attention.h>
#include <sa3_ml/Kernels/TensorOps.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

using namespace nano;
using namespace eacp;
using namespace eacp::GPU;
using namespace eacp::ML;

namespace
{
constexpr auto hashIndexMultiplier = 37;
constexpr auto hashSeedMultiplier = 11;
constexpr auto hashModulus = 23;
constexpr auto hashCenterOffset = 11;
constexpr auto hashValueScale = 0.125f;
constexpr auto bitExactTolerance = 0.0f;
constexpr auto qkNormEpsilon = 1.0e-6f;
constexpr auto paddingPoisonValue = 250.0f;

constexpr auto batchSegmentCount = 3;
constexpr auto squareSegmentRows = 19;
constexpr auto squareHeadCount = 4;
constexpr auto standardHeadDim = 16;

constexpr auto mixedValidLength0 = 7u;
constexpr auto mixedValidLength1 = 19u;
constexpr auto mixedValidLength2 = 11u;
constexpr auto mixedHeadCount = 3;

constexpr auto crossQuerySegmentRows = 15;
constexpr auto crossKeySegmentRows = 23;
constexpr auto crossHeadCount = 4;
constexpr auto fusedTripleMultiplier = 3;
constexpr auto fusedValueSliceIndex = 2;

constexpr auto scoredSegmentRows = 17;
constexpr auto scoredHeadCount = 3;
constexpr auto fusedPairMultiplier = 2;

constexpr auto prefixRowCount = 5;
constexpr auto bodySegmentRows = 11;
constexpr auto segmentColumnCount = 12;
constexpr auto interiorSliceStart = 2;
constexpr auto interiorSliceLength = 7;
constexpr auto broadcastRowCount = 17;

constexpr auto querySeed = 3;
constexpr auto keySeed = 7;
constexpr auto valueSeed = 13;
constexpr auto queryNormSeed = 17;
constexpr auto keyNormSeed = 19;
constexpr auto scoreSeed = 23;
constexpr auto prefixSeed = 29;
constexpr auto segmentSeed = 31;
constexpr auto broadcastInputSeed = 41;
constexpr auto broadcastRowSeed = 43;

struct SequencePattern
{
    int elementCount = 0;
    int seed = 0;
};

Vector<float> generateScatteredFloats(SequencePattern pattern)
{
    auto values = Vector<float> {};
    values.reserve(pattern.elementCount);

    for (auto index = 0; index < pattern.elementCount; ++index)
    {
        auto hashed =
            ((index * hashIndexMultiplier + pattern.seed * hashSeedMultiplier)
             % hashModulus)
            - hashCenterOffset;
        auto sample = static_cast<float>(hashed) * hashValueScale;
        values.add(sample);
    }

    return values;
}

Vector<float> readTensorValues(const Tensor& tensor)
{
    auto hostValues = tensor.toHostF32();
    auto values = Vector<float> {};
    auto count = static_cast<int>(hostValues.size());
    values.reserve(count);

    for (auto value: hostValues)
    {
        values.add(value);
    }

    return values;
}

Vector<float> concatenateTensorOutputs(const Vector<Tensor>& tensors)
{
    auto combined = Vector<float> {};

    for (const auto& tensor: tensors)
    {
        auto part = readTensorValues(tensor);

        for (auto value: part)
        {
            combined.add(value);
        }
    }

    return combined;
}

void checkBitExactMatch(const Vector<float>& actual, const Vector<float>& expected)
{
    check(actual.size() == expected.size());

    auto maxDifference = 0.0f;

    for (auto index = 0; index < expected.size(); ++index)
    {
        auto difference = std::abs(actual[index] - expected[index]);

        if (difference > maxDifference)
        {
            maxDifference = difference;
        }
    }

    check(maxDifference <= bitExactTolerance);
}

struct MatrixDimensions
{
    int rows = 0;
    int cols = 0;
};

Tensor uploadMatrixSlice(const Vector<float>& source,
                         int rowOffset,
                         MatrixDimensions dimensions,
                         Device& device)
{
    auto startElement = rowOffset * dimensions.cols;
    return Tensor::fromHostF32(source.getVector().data() + startElement,
                               {dimensions.rows, dimensions.cols},
                               device);
}

void poisonTrailingRows(Vector<float>& buffer,
                        int segmentIndex,
                        int validRows,
                        MatrixDimensions segmentShape)
{
    auto segmentStart = segmentIndex * segmentShape.rows * segmentShape.cols;

    for (auto row = validRows; row < segmentShape.rows; ++row)
    {
        auto rowStart = segmentStart + row * segmentShape.cols;

        for (auto col = 0; col < segmentShape.cols; ++col)
        {
            buffer[rowStart + col] = paddingPoisonValue;
        }
    }
}
} // namespace

auto tSquareBatchedSelfAttention =
    test("SegmentedAttention/squareBatchedMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto embedDim = squareHeadCount * standardHeadDim;
    constexpr auto totalRows = batchSegmentCount * squareSegmentRows;

    auto qValues = generateScatteredFloats({totalRows * embedDim, querySeed});
    auto kValues = generateScatteredFloats({totalRows * embedDim, keySeed});
    auto vValues = generateScatteredFloats({totalRows * embedDim, valueSeed});

    auto qStacked = uploadMatrixSlice(qValues, 0, {totalRows, embedDim}, device);
    auto kStacked = uploadMatrixSlice(kValues, 0, {totalRows, embedDim}, device);
    auto vStacked = uploadMatrixSlice(vValues, 0, {totalRows, embedDim}, device);

    auto qSolo = Vector<Tensor> {};
    auto kSolo = Vector<Tensor> {};
    auto vSolo = Vector<Tensor> {};

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        auto firstRow = segment * squareSegmentRows;
        qSolo.add(uploadMatrixSlice(
            qValues, firstRow, {squareSegmentRows, embedDim}, device));
        kSolo.add(uploadMatrixSlice(
            kValues, firstRow, {squareSegmentRows, embedDim}, device));
        vSolo.add(uploadMatrixSlice(
            vValues, firstRow, {squareSegmentRows, embedDim}, device));
    }

    auto commands = device.makeCommandBuffer();
    auto batchedOutput = std::optional<Tensor> {};
    auto soloOutputs = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        batchedOutput =
            attention(pass,
                      qStacked,
                      kStacked,
                      vStacked,
                      squareHeadCount,
                      standardHeadDim,
                      {.segments = {.querySegmentRows = squareSegmentRows,
                                    .keySegmentRows = squareSegmentRows}},
                      device);

        for (auto segment = 0; segment < batchSegmentCount; ++segment)
        {
            soloOutputs.add(attention(pass,
                                      qSolo[segment],
                                      kSolo[segment],
                                      vSolo[segment],
                                      squareHeadCount,
                                      standardHeadDim,
                                      {},
                                      device));
        }
    }

    commands.commit();

    checkBitExactMatch(readTensorValues(*batchedOutput),
                       concatenateTensorOutputs(soloOutputs));
};

auto tMixedLengthBatchedSelfAttention =
    test("SegmentedAttention/mixedKeyLengthsMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto embedDim = mixedHeadCount * standardHeadDim;
    constexpr auto totalRows = batchSegmentCount * squareSegmentRows;
    auto validLengths = Vector<std::uint32_t> {
        mixedValidLength0, mixedValidLength1, mixedValidLength2};

    auto qValues = generateScatteredFloats({totalRows * embedDim, querySeed});
    auto kValues = generateScatteredFloats({totalRows * embedDim, keySeed});
    auto vValues = generateScatteredFloats({totalRows * embedDim, valueSeed});

    auto qSolo = Vector<Tensor> {};
    auto kSolo = Vector<Tensor> {};
    auto vSolo = Vector<Tensor> {};

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        auto validRows = static_cast<int>(validLengths[segment]);
        auto firstRow = segment * squareSegmentRows;
        qSolo.add(
            uploadMatrixSlice(qValues, firstRow, {validRows, embedDim}, device));
        kSolo.add(
            uploadMatrixSlice(kValues, firstRow, {validRows, embedDim}, device));
        vSolo.add(
            uploadMatrixSlice(vValues, firstRow, {validRows, embedDim}, device));

        poisonTrailingRows(
            kValues, segment, validRows, {squareSegmentRows, embedDim});
        poisonTrailingRows(
            vValues, segment, validRows, {squareSegmentRows, embedDim});
    }

    auto qStacked = uploadMatrixSlice(qValues, 0, {totalRows, embedDim}, device);
    auto kStacked = uploadMatrixSlice(kValues, 0, {totalRows, embedDim}, device);
    auto vStacked = uploadMatrixSlice(vValues, 0, {totalRows, embedDim}, device);
    auto validLengthsBuffer = makeUIntBuffer(validLengths, device);

    auto commands = device.makeCommandBuffer();
    auto batchedOutput = std::optional<Tensor> {};
    auto soloOutputs = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        batchedOutput = attention(
            pass,
            qStacked,
            kStacked,
            vStacked,
            mixedHeadCount,
            standardHeadDim,
            {.segments = {.querySegmentRows = squareSegmentRows,
                          .keySegmentRows = squareSegmentRows,
                          .validKeyLengths = BufferRange::of(validLengthsBuffer)}},
            device);

        for (auto segment = 0; segment < batchSegmentCount; ++segment)
        {
            soloOutputs.add(attention(pass,
                                      qSolo[segment],
                                      kSolo[segment],
                                      vSolo[segment],
                                      mixedHeadCount,
                                      standardHeadDim,
                                      {},
                                      device));
        }
    }

    commands.commit();

    auto batchedValues = readTensorValues(*batchedOutput);

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        auto validRows = static_cast<int>(validLengths[segment]);
        auto validCount = validRows * embedDim;
        auto segmentBase = segment * squareSegmentRows * embedDim;
        auto batchedSlice = Vector<float> {};
        batchedSlice.copyFrom(batchedValues, segmentBase, validCount);
        checkBitExactMatch(batchedSlice, readTensorValues(soloOutputs[segment]));
    }
};

auto tRectangularCrossAttentionWithColumnView = test(
    "SegmentedAttention/rectangularCrossAttentionWithViewMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto embedDim = crossHeadCount * standardHeadDim;
    constexpr auto fusedCols = fusedTripleMultiplier * embedDim;
    constexpr auto valueOffset = fusedValueSliceIndex * embedDim;
    constexpr auto totalQueryRows = batchSegmentCount * crossQuerySegmentRows;
    constexpr auto totalKeyRows = batchSegmentCount * crossKeySegmentRows;

    auto qValues = generateScatteredFloats({totalQueryRows * embedDim, querySeed});
    auto kValues = generateScatteredFloats({totalKeyRows * embedDim, keySeed});
    auto kvValues = generateScatteredFloats({totalKeyRows * fusedCols, valueSeed});
    auto qGammaValues = generateScatteredFloats({standardHeadDim, queryNormSeed});
    auto kGammaValues = generateScatteredFloats({standardHeadDim, keyNormSeed});

    auto qStacked =
        uploadMatrixSlice(qValues, 0, {totalQueryRows, embedDim}, device);
    auto kStacked = uploadMatrixSlice(kValues, 0, {totalKeyRows, embedDim}, device);
    auto kvStacked =
        uploadMatrixSlice(kvValues, 0, {totalKeyRows, fusedCols}, device);
    auto qGamma = Tensor::fromHostF32(
        qGammaValues.getVector().data(), {standardHeadDim}, device);
    auto kGamma = Tensor::fromHostF32(
        kGammaValues.getVector().data(), {standardHeadDim}, device);

    auto qSolo = Vector<Tensor> {};
    auto kSolo = Vector<Tensor> {};
    auto kvSolo = Vector<Tensor> {};

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        qSolo.add(uploadMatrixSlice(qValues,
                                    segment * crossQuerySegmentRows,
                                    {crossQuerySegmentRows, embedDim},
                                    device));
        kSolo.add(uploadMatrixSlice(kValues,
                                    segment * crossKeySegmentRows,
                                    {crossKeySegmentRows, embedDim},
                                    device));
        kvSolo.add(uploadMatrixSlice(kvValues,
                                     segment * crossKeySegmentRows,
                                     {crossKeySegmentRows, fusedCols},
                                     device));
    }

    auto commands = device.makeCommandBuffer();
    auto batchedOutput = std::optional<Tensor> {};
    auto soloOutputs = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        batchedOutput =
            attention(pass,
                      qStacked,
                      kStacked,
                      kvStacked.columns(valueOffset, embedDim),
                      crossHeadCount,
                      standardHeadDim,
                      {.queryNorm = &qGamma,
                       .keyNorm = &kGamma,
                       .normEpsilon = qkNormEpsilon,
                       .segments = {.querySegmentRows = crossQuerySegmentRows,
                                    .keySegmentRows = crossKeySegmentRows}},
                      device);

        for (auto segment = 0; segment < batchSegmentCount; ++segment)
        {
            soloOutputs.add(attention(pass,
                                      qSolo[segment],
                                      kSolo[segment],
                                      kvSolo[segment].columns(valueOffset, embedDim),
                                      crossHeadCount,
                                      standardHeadDim,
                                      {.queryNorm = &qGamma,
                                       .keyNorm = &kGamma,
                                       .normEpsilon = qkNormEpsilon},
                                      device));
        }
    }

    commands.commit();

    checkBitExactMatch(readTensorValues(*batchedOutput),
                       concatenateTensorOutputs(soloOutputs));
};

auto tSegmentedAttendWithScores =
    test("SegmentedAttention/attendWithScoresMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto embedDim = scoredHeadCount * standardHeadDim;
    constexpr auto fusedCols = fusedPairMultiplier * embedDim;
    constexpr auto totalRows = batchSegmentCount * scoredSegmentRows;
    constexpr auto soloScoreElements =
        scoredSegmentRows * scoredHeadCount * scoredSegmentRows;

    auto scoreValues =
        generateScatteredFloats({batchSegmentCount * soloScoreElements, scoreSeed});
    auto packedValues = generateScatteredFloats({totalRows * fusedCols, valueSeed});

    auto batchedScores =
        Tensor::fromHostF32(scoreValues.getVector().data(),
                            {totalRows, scoredHeadCount, scoredSegmentRows},
                            device);
    auto batchedValues =
        uploadMatrixSlice(packedValues, 0, {totalRows, fusedCols}, device);

    auto soloScores = Vector<Tensor> {};
    auto soloValues = Vector<Tensor> {};

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        soloScores.add(Tensor::fromHostF32(
            scoreValues.getVector().data() + segment * soloScoreElements,
            {scoredSegmentRows, scoredHeadCount, scoredSegmentRows},
            device));
        soloValues.add(uploadMatrixSlice(packedValues,
                                         segment * scoredSegmentRows,
                                         {scoredSegmentRows, fusedCols},
                                         device));
    }

    auto commands = device.makeCommandBuffer();
    auto batchedOutput = std::optional<Tensor> {};
    auto soloOutputs = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        batchedOutput =
            attendWithScores(pass,
                             {.scores = batchedScores,
                              .value = batchedValues.columns(embedDim, embedDim),
                              .heads = scoredHeadCount,
                              .headDim = standardHeadDim,
                              .querySegmentRows = scoredSegmentRows},
                             device);

        for (auto segment = 0; segment < batchSegmentCount; ++segment)
        {
            soloOutputs.add(
                attendWithScores(pass,
                                 soloScores[segment],
                                 soloValues[segment].columns(embedDim, embedDim),
                                 scoredHeadCount,
                                 standardHeadDim,
                                 device));
        }
    }

    commands.commit();

    checkBitExactMatch(readTensorValues(*batchedOutput),
                       concatenateTensorOutputs(soloOutputs));
    checkBitExactMatch(readTensorValues(batchedScores),
                       concatenateTensorOutputs(soloScores));
};

auto tPrependAndSliceRowsPerSegment =
    test("TensorOps/prependAndSliceRowsPerSegmentMatchSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    constexpr auto totalSegmentRows = batchSegmentCount * bodySegmentRows;
    constexpr auto combinedSegmentRows = prefixRowCount + bodySegmentRows;

    auto prefixValues =
        generateScatteredFloats({prefixRowCount * segmentColumnCount, prefixSeed});
    auto bodyValues = generateScatteredFloats(
        {totalSegmentRows * segmentColumnCount, segmentSeed});

    auto prefix = uploadMatrixSlice(
        prefixValues, 0, {prefixRowCount, segmentColumnCount}, device);
    auto stackedBody = uploadMatrixSlice(
        bodyValues, 0, {totalSegmentRows, segmentColumnCount}, device);

    auto soloBodies = Vector<Tensor> {};

    for (auto segment = 0; segment < batchSegmentCount; ++segment)
    {
        soloBodies.add(uploadMatrixSlice(bodyValues,
                                         segment * bodySegmentRows,
                                         {bodySegmentRows, segmentColumnCount},
                                         device));
    }

    auto commands = device.makeCommandBuffer();
    auto batchedPrepended = std::optional<Tensor> {};
    auto batchedRecoveredBody = std::optional<Tensor> {};
    auto batchedInteriorSlice = std::optional<Tensor> {};
    auto soloPrepended = Vector<Tensor> {};
    auto soloInteriorSlices = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        batchedPrepended = prependRowsPerSegment(
            pass, stackedBody, {prefix, bodySegmentRows}, device);
        batchedRecoveredBody =
            sliceRowsPerSegment(pass,
                                *batchedPrepended,
                                {.segmentRows = combinedSegmentRows,
                                 .start = prefixRowCount,
                                 .length = bodySegmentRows},
                                device);
        batchedInteriorSlice =
            sliceRowsPerSegment(pass,
                                *batchedPrepended,
                                {.segmentRows = combinedSegmentRows,
                                 .start = interiorSliceStart,
                                 .length = interiorSliceLength},
                                device);

        for (auto segment = 0; segment < batchSegmentCount; ++segment)
        {
            auto joined = concatRows(pass, {prefix, soloBodies[segment]}, device);
            soloInteriorSlices.add(sliceRows(
                pass, joined, interiorSliceStart, interiorSliceLength, device));
            soloPrepended.add(std::move(joined));
        }
    }

    commands.commit();

    checkBitExactMatch(readTensorValues(*batchedPrepended),
                       concatenateTensorOutputs(soloPrepended));
    checkBitExactMatch(readTensorValues(*batchedRecoveredBody), bodyValues);
    checkBitExactMatch(readTensorValues(*batchedInteriorSlice),
                       concatenateTensorOutputs(soloInteriorSlices));
};

auto tAddRowBroadcast = test("TensorOps/addRowBroadcastMatchesSoloBitExact") = []
{
    auto& device = Device::shared();

    if (!device.isValid())
    {
        return;
    }

    auto inputValues = generateScatteredFloats(
        {broadcastRowCount * segmentColumnCount, broadcastInputSeed});
    auto rowValues = generateScatteredFloats({segmentColumnCount, broadcastRowSeed});

    auto input = uploadMatrixSlice(
        inputValues, 0, {broadcastRowCount, segmentColumnCount}, device);
    auto twoDimRow =
        uploadMatrixSlice(rowValues, 0, {1, segmentColumnCount}, device);
    auto oneDimRow = Tensor::fromHostF32(
        rowValues.getVector().data(), {segmentColumnCount}, device);

    auto commands = device.makeCommandBuffer();
    auto broadcastFromTwoDim = std::optional<Tensor> {};
    auto broadcastFromOneDim = std::optional<Tensor> {};
    auto soloRows = Vector<Tensor> {};

    {
        auto pass = commands.beginCompute();
        broadcastFromTwoDim = addRowBroadcast(pass, input, twoDimRow, device);
        broadcastFromOneDim = addRowBroadcast(pass, input, oneDimRow, device);

        for (auto row = 0; row < broadcastRowCount; ++row)
        {
            auto singleInputRow = sliceRows(pass, input, row, 1, device);
            soloRows.add(add(pass, singleInputRow, twoDimRow, device));
        }
    }

    commands.commit();

    auto expected = concatenateTensorOutputs(soloRows);
    checkBitExactMatch(readTensorValues(*broadcastFromTwoDim), expected);
    checkBitExactMatch(readTensorValues(*broadcastFromOneDim), expected);
};
