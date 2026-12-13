#include "Attention.h"

#include "KernelCache.h"
#include <eacp/GPU/Frame/ComputePass.h>
#include "Norm.h"

#include <cassert>
#include <cmath>
#include <optional>
#include <vector>

namespace eacp::ML
{
using namespace eacp::GPU;

namespace
{
constexpr auto maskedScore = -1.0e9f;
// The side of the block of scores - and of rows in the weighted sum - one
// thread computes.
constexpr auto scoreBlock = 4u;
constexpr auto fourWideStep = 4u;
constexpr auto scoreRowAxis = 0;
constexpr auto scoreColumnAxis = 2;

int blocksOf(int extent, int block)
{
    return (extent + block - 1) / block;
}

Float selectVectorComponent(const Float4& vector, int index)
{
    if (index == 0)
    {
        return vector.x();
    }

    if (index == 1)
    {
        return vector.y();
    }

    if (index == 2)
    {
        return vector.z();
    }

    return vector.w();
}

AttentionMask selectMaskKind(const Tensor* mask)
{
    if (mask != nullptr)
    {
        return AttentionMask::Additive;
    }

    return AttentionMask::None;
}

AttentionKeyLengths selectKeyLengthsKind(const BufferRange& validKeyLengths)
{
    if (validKeyLengths.isValid())
    {
        return AttentionKeyLengths::PerSegment;
    }

    return AttentionKeyLengths::Full;
}
} // namespace

AttentionScoresKernel::AttentionScoresKernel(AttentionMask maskToUse)
    : mask(maskToUse)
{
    compile();
}

void AttentionScoresKernel::reflectMembers(ShaderVisitor& visitor)
{
    visitor("query", query);
    visitor("key", key);

    if (mask == AttentionMask::Additive)
        visitor("additiveMask", additiveMask);

    visitor("scores", scores);
    visitor("headCount", headCount);
    visitor("headDimension", headDimension);
    visitor("rowCount", rowCount);
    visitor("columnCount", columnCount);
    visitor("scale", scale);
}

void AttentionScoresKernel::dispatch(ComputePass& pass,
                                     int rows,
                                     int heads,
                                     int cols)
{
    assert(headDimension.value % 4 == 0);

    headCount = (std::uint32_t) heads;
    rowCount = (std::uint32_t) rows;
    columnCount = (std::uint32_t) cols;

    // Columns, rows and heads a grid dimension each, so none of them - and no
    // product of them - meets a backend's per-dimension threadgroup ceiling.
    pass.dispatch(*this,
                  blocksOf(cols, (int) scoreBlock),
                  blocksOf(rows, (int) scoreBlock),
                  heads);
}

// A block of 4 x 4 scores of one head per thread.
void AttentionScoresKernel::define()
{
    auto position = threadPosition3();
    auto firstColumn = position.x * scoreBlock;
    auto firstRow = position.y * scoreBlock;
    auto head = position.z;

    auto rowBase = [&](unsigned a)
    {
        auto row = min(firstRow + a, rowCount - 1u);
        return (row * headCount + head) * headDimension;
    };

    auto columnBase = [&](unsigned b)
    {
        auto column = min(firstColumn + b, columnCount - 1u);
        return (column * headCount + head) * headDimension;
    };

    // One accumulator per row of the block, over its four columns. Each score
    // is the same running sum over d, in the same order, that one thread per
    // score made - a block of them only shares the reads.
    auto zero = float4(constant(0.f), 0.f, 0.f, 0.f);
    auto sum0 = var(zero), sum1 = var(zero), sum2 = var(zero), sum3 = var(zero);
    Var<Float4>* sums[] = {&sum0, &sum1, &sum2, &sum3};

    auto d = var(0u);

    loop(d.get() < headDimension,
         [&]
         {
             Float4 queries[] = {query.read4((rowBase(0u) + d.get()) / 4u),
                                 query.read4((rowBase(1u) + d.get()) / 4u),
                                 query.read4((rowBase(2u) + d.get()) / 4u),
                                 query.read4((rowBase(3u) + d.get()) / 4u)};

             Float4 keys[] = {key.read4((columnBase(0u) + d.get()) / 4u),
                              key.read4((columnBase(1u) + d.get()) / 4u),
                              key.read4((columnBase(2u) + d.get()) / 4u),
                              key.read4((columnBase(3u) + d.get()) / 4u)};

             auto component = [](const Float4& v, int c)
             {
                 return c == 0 ? v.x() : c == 1 ? v.y() : c == 2 ? v.z() : v.w();
             };

             for (auto c = 0; c < 4; ++c)
             {
                 auto keyColumn = float4(component(keys[0], c),
                                         component(keys[1], c),
                                         component(keys[2], c),
                                         component(keys[3], c));

                 for (auto a = 0; a < 4; ++a)
                     *sums[a] =
                         sums[a]->get() + component(queries[a], c) * keyColumn;
             }

             d = d.get() + 4u;
         });

    auto scaledScore = [&](const Float& dot, const UInt& row, const UInt& column)
    {
        if (mask == AttentionMask::None)
            return dot * scale;

        return dot * scale + additiveMask[row * columnCount + column];
    };

    for (auto a = 0u; a < scoreBlock; ++a)
    {
        auto sum = sums[a]->get();
        Float dots[] = {sum.x(), sum.y(), sum.z(), sum.w()};

        for (auto b = 0u; b < scoreBlock; ++b)
        {
            auto row = firstRow + a;
            auto column = firstColumn + b;

            ifThen(row < rowCount && column < columnCount,
                   [&]
                   {
                       auto score = scaledScore(dots[b], row, column);
                       write(scores,
                             (row * headCount + head) * columnCount + column,
                             score);
                   });
        }
    }
}

AttentionRowStatsKernel::AttentionRowStatsKernel()
    : ComputeProgram({attentionGroupWidth, 1, 1})
{
    compile();
}

void AttentionRowStatsKernel::dispatch(ComputePass& pass,
                                       int rows,
                                       int heads,
                                       int cols)
{
    columnCount = (std::uint32_t) cols;

    // Rows and heads take a dimension each rather than one multiplied
    // together: the product is what runs past a backend's threadgroup ceiling
    // at real sequence lengths. See ComputePass::dispatch.
    pass.dispatch(*this, attentionGroupWidth, rows, heads);
}

void AttentionRowStatsKernel::define()
{
    auto position = threadPosition3();
    auto lane = position.x;
    auto rowGroup = position.y * gridDepth() + position.z;
    auto base = rowGroup * columnCount;

    auto localMax = var(-3.0e38f);
    auto col = var(lane);

    loop(col.get() < columnCount,
         [&]
         {
             localMax = max(localMax.get(), scores[base + col.get()]);
             col = col.get() + (unsigned) attentionGroupWidth;
         });

    auto peak = groupMax(localMax.get());

    auto localSum = var(0.f);
    col = lane;

    loop(col.get() < columnCount,
         [&]
         {
             auto index = base + col.get();
             // A var, because the sum reads it after the write: the EDSL
             // prints an expression where it is used, which there would be
             // the exp of the stored probability.
             auto probability = var(exp(scores[index] - peak));
             write(scores, index, probability.get());
             localSum = localSum.get() + probability.get();
             col = col.get() + (unsigned) attentionGroupWidth;
         });

    auto total = groupSum(localSum.get());

    ifThen(lane == 0u, [&] { write(rowSum, rowGroup, total); });
}

AttentionWeightedSumKernel::AttentionWeightedSumKernel()
{
    compile();
}

void AttentionWeightedSumKernel::dispatch(ComputePass& pass,
                                          int rows,
                                          int heads,
                                          int headDim)
{
    assert(headDim % 4 == 0);

    headCount = (std::uint32_t) heads;
    rowCount = (std::uint32_t) rows;

    // Four of d, four rows and a head per thread, and each of the three a grid
    // dimension of its own - rows x heads x headDim as one count is what ran
    // past a backend's threadgroup ceiling on a long SAME-L decode.
    pass.dispatch(*this, headDim / 4, blocksOf(rows, (int) scoreBlock), heads);
}

// Four rows by four of d per thread, over one head. Each output is the same
// running sum over the columns, in ascending order, that one thread per output
// made; the block shares the value read across its four rows.
void AttentionWeightedSumKernel::define()
{
    auto position = threadPosition3();
    auto firstDepth = position.x * 4u;
    auto firstRow = position.y * scoreBlock;
    auto head = position.z;

    auto probabilityBase = [&](unsigned a)
    {
        auto row = min(firstRow + a, rowCount - 1u);
        return (row * headCount + head) * columnCount;
    };

    auto zero = float4(constant(0.f), 0.f, 0.f, 0.f);
    auto sum0 = var(zero), sum1 = var(zero), sum2 = var(zero), sum3 = var(zero);
    Var<Float4>* sums[] = {&sum0, &sum1, &sum2, &sum3};

    auto col = var(0u);

    loop(col.get() < columnCount,
         [&]
         {
             auto valueStart = col.get() * valueRowStride + valueColumnOffset
                               + head * headDimension + firstDepth;
             auto values = value.read4(valueStart / 4u);

             for (auto a = 0u; a < scoreBlock; ++a)
                 *sums[a] = sums[a]->get()
                            + probabilities[probabilityBase(a) + col.get()] * values;

             col = col.get() + 1u;
         });

    for (auto a = 0u; a < scoreBlock; ++a)
    {
        auto row = firstRow + a;

        ifThen(row < rowCount,
               [&]
               {
                   auto rowHead = row * headCount + head;
                   auto total = rowSum[rowHead];
                   auto sum = sums[a]->get();
                   auto at = rowHead * headDimension + firstDepth;

                   write(output, at, sum.x() / total);
                   write(output, at + 1u, sum.y() / total);
                   write(output, at + 2u, sum.z() / total);
                   write(output, at + 3u, sum.w() / total);
               });
    }
}

struct SegmentedAttentionScoresKernel::TileCoordinates
{
    UInt firstColumn;
    UInt segment;
    UInt localFirstRow;
    UInt head;
    Array<UInt, scoreTileSide> queryBases;
    Array<UInt, scoreTileSide> keyBases;
};

struct SegmentedAttentionScoresKernel::ScoreLookup
{
    UInt globalRow;
    UInt column;
    UInt validLimit;
};

SegmentedAttentionScoresKernel::SegmentedAttentionScoresKernel(
    AttentionMask maskToUse, AttentionKeyLengths keyLengthsToUse)
    : mask(maskToUse)
    , keyLengths(keyLengthsToUse)
{
    compile();
}

void SegmentedAttentionScoresKernel::reflectMembers(ShaderVisitor& visitor)
{
    visitor("query", query);
    visitor("key", key);

    if (mask == AttentionMask::Additive)
    {
        visitor("additiveMask", additiveMask);
    }

    if (keyLengths == AttentionKeyLengths::PerSegment)
    {
        visitor("validKeyLengths", validKeyLengths);
    }

    visitor("scores", scores);
    visitor("headCount", headCount);
    visitor("headDimension", headDimension);
    visitor("querySegmentRows", querySegmentRows);
    visitor("queryBlocksPerSegment", queryBlocksPerSegment);
    visitor("columnCount", columnCount);
    visitor("maskRowModulus", maskRowModulus);
    visitor("scale", scale);
}

void SegmentedAttentionScoresKernel::dispatch(ComputePass& pass,
                                              const SegmentedScoresGrid& grid)
{
    assert(headDimension.value % fourWideStep == 0u);

    auto tileSide = static_cast<int>(scoreBlock);
    auto blocksPerSegment = blocksOf(grid.querySegmentRows, tileSide);
    auto columnBlocks = blocksOf(grid.keySegmentRows, tileSide);

    auto headCountValue = static_cast<std::uint32_t>(grid.heads);
    auto querySegmentRowsValue = static_cast<std::uint32_t>(grid.querySegmentRows);
    auto queryBlocksValue = static_cast<std::uint32_t>(blocksPerSegment);
    auto columnCountValue = static_cast<std::uint32_t>(grid.keySegmentRows);

    headCount = headCountValue;
    querySegmentRows = querySegmentRowsValue;
    queryBlocksPerSegment = queryBlocksValue;
    columnCount = columnCountValue;

    pass.dispatch(
        *this, columnBlocks, grid.segmentCount * blocksPerSegment, grid.heads);
}

Array<Float4, SegmentedAttentionScoresKernel::scoreTileSide>
    SegmentedAttentionScoresKernel::accumulateTileDotProducts(
        const TileCoordinates& tile)
{
    auto zero = float4(constant(0.f), 0.f, 0.f, 0.f);
    auto sum0 = var(zero);
    auto sum1 = var(zero);
    auto sum2 = var(zero);
    auto sum3 = var(zero);
    Array<Var<Float4>*, scoreTileSide> sums {&sum0, &sum1, &sum2, &sum3};

    auto depth = var(0u);

    loop(depth.get() < headDimension,
         [&]
         {
             Array<Float4, scoreTileSide> queries {
                 query.read4((tile.queryBases[0] + depth.get()) / fourWideStep),
                 query.read4((tile.queryBases[1] + depth.get()) / fourWideStep),
                 query.read4((tile.queryBases[2] + depth.get()) / fourWideStep),
                 query.read4((tile.queryBases[3] + depth.get()) / fourWideStep)};

             Array<Float4, scoreTileSide> keys {
                 key.read4((tile.keyBases[0] + depth.get()) / fourWideStep),
                 key.read4((tile.keyBases[1] + depth.get()) / fourWideStep),
                 key.read4((tile.keyBases[2] + depth.get()) / fourWideStep),
                 key.read4((tile.keyBases[3] + depth.get()) / fourWideStep)};

             for (auto componentIndex = 0; componentIndex < scoreTileSide;
                  ++componentIndex)
             {
                 auto keyColumn =
                     float4(selectVectorComponent(keys[0], componentIndex),
                            selectVectorComponent(keys[1], componentIndex),
                            selectVectorComponent(keys[2], componentIndex),
                            selectVectorComponent(keys[3], componentIndex));

                 for (auto rowSlot = 0; rowSlot < scoreTileSide; ++rowSlot)
                 {
                     auto queryValue =
                         selectVectorComponent(queries[rowSlot], componentIndex);
                     *sums[rowSlot] = sums[rowSlot]->get() + queryValue * keyColumn;
                 }
             }

             depth = depth.get() + fourWideStep;
         });

    return {sum0.get(), sum1.get(), sum2.get(), sum3.get()};
}

Float SegmentedAttentionScoresKernel::computeMaskedScore(const ScoreLookup& lookup,
                                                         const Float& dotProduct)
{
    auto score = dotProduct * scale;

    if (mask == AttentionMask::Additive)
    {
        auto maskRow = lookup.globalRow % maskRowModulus;
        score = score + additiveMask[maskRow * columnCount + lookup.column];
    }

    if (keyLengths == AttentionKeyLengths::PerSegment)
    {
        score =
            select(lookup.column < lookup.validLimit, score, constant(maskedScore));
    }

    return score;
}

void SegmentedAttentionScoresKernel::writeSegmentedTileScores(
    const TileCoordinates& tile, const Array<Float4, scoreTileSide>& dotSums)
{
    UInt validLimit = columnCount;

    if (keyLengths == AttentionKeyLengths::PerSegment)
    {
        validLimit = var(validKeyLengths[tile.segment]).get();
    }

    for (auto rowSlot = 0; rowSlot < scoreTileSide; ++rowSlot)
    {
        const auto& sum = dotSums[rowSlot];
        Array<Float, scoreTileSide> dots {sum.x(), sum.y(), sum.z(), sum.w()};
        auto rowOffset = static_cast<unsigned>(rowSlot);
        auto localRow = tile.localFirstRow + rowOffset;
        auto globalRow = tile.segment * querySegmentRows + localRow;

        for (auto colSlot = 0; colSlot < scoreTileSide; ++colSlot)
        {
            auto colOffset = static_cast<unsigned>(colSlot);
            auto column = tile.firstColumn + colOffset;

            ifThen(localRow < querySegmentRows && column < columnCount,
                   [&]
                   {
                       auto score = computeMaskedScore(
                           {globalRow, column, validLimit}, dots[colSlot]);
                       auto scoreIndex =
                           (globalRow * headCount + tile.head) * columnCount
                           + column;
                       write(scores, scoreIndex, score);
                   });
        }
    }
}

// queryBlocksPerSegment keeps every 4-row tile within one segment so all four rows share one key block.
void SegmentedAttentionScoresKernel::define()
{
    auto position = threadPosition3();
    auto firstColumn = position.x * scoreBlock;
    auto segment = position.y / queryBlocksPerSegment;
    auto localFirstRow = (position.y % queryBlocksPerSegment) * scoreBlock;
    auto head = position.z;

    auto tile = TileCoordinates {
        .firstColumn = firstColumn,
        .segment = segment,
        .localFirstRow = localFirstRow,
        .head = head,
    };

    for (auto slot = 0; slot < scoreTileSide; ++slot)
    {
        auto slotOffset = static_cast<unsigned>(slot);
        auto localRow = min(localFirstRow + slotOffset, querySegmentRows - 1u);
        auto globalRow = segment * querySegmentRows + localRow;
        tile.queryBases[slot] = (globalRow * headCount + head) * headDimension;

        auto localColumn = min(firstColumn + slotOffset, columnCount - 1u);
        auto globalColumn = segment * columnCount + localColumn;
        tile.keyBases[slot] = (globalColumn * headCount + head) * headDimension;
    }

    auto dotSums = accumulateTileDotProducts(tile);
    writeSegmentedTileScores(tile, dotSums);
}

struct SegmentedAttentionWeightedSumKernel::RowTileCoordinates
{
    UInt firstDepth;
    UInt segment;
    UInt localFirstRow;
    UInt head;
    Array<UInt, scoreTileSide> probabilityBases;
};

SegmentedAttentionWeightedSumKernel::SegmentedAttentionWeightedSumKernel(
    AttentionKeyLengths keyLengthsToUse)
    : keyLengths(keyLengthsToUse)
{
    compile();
}

void SegmentedAttentionWeightedSumKernel::reflectMembers(ShaderVisitor& visitor)
{
    visitor("value", value);
    visitor("probabilities", probabilities);
    visitor("rowSum", rowSum);

    if (keyLengths == AttentionKeyLengths::PerSegment)
    {
        visitor("validKeyLengths", validKeyLengths);
    }

    visitor("output", output);
    visitor("headCount", headCount);
    visitor("headDimension", headDimension);
    visitor("querySegmentRows", querySegmentRows);
    visitor("queryBlocksPerSegment", queryBlocksPerSegment);
    visitor("columnCount", columnCount);
    visitor("valueRowStride", valueRowStride);
    visitor("valueColumnOffset", valueColumnOffset);
}

void SegmentedAttentionWeightedSumKernel::dispatch(
    ComputePass& pass, const SegmentedWeightedSumGrid& grid)
{
    auto depthStride = static_cast<int>(fourWideStep);
    assert(grid.headDim % depthStride == 0);

    auto tileSide = static_cast<int>(scoreBlock);
    auto blocksPerSegment = blocksOf(grid.querySegmentRows, tileSide);

    auto headCountValue = static_cast<std::uint32_t>(grid.heads);
    auto headDimValue = static_cast<std::uint32_t>(grid.headDim);
    auto querySegmentRowsValue = static_cast<std::uint32_t>(grid.querySegmentRows);
    auto queryBlocksValue = static_cast<std::uint32_t>(blocksPerSegment);

    headCount = headCountValue;
    headDimension = headDimValue;
    querySegmentRows = querySegmentRowsValue;
    queryBlocksPerSegment = queryBlocksValue;

    pass.dispatch(*this,
                  grid.headDim / depthStride,
                  grid.segmentCount * blocksPerSegment,
                  grid.heads);
}

Array<Float4, SegmentedAttentionWeightedSumKernel::scoreTileSide>
    SegmentedAttentionWeightedSumKernel::accumulateWeightedValues(
        const RowTileCoordinates& tile)
{
    auto zero = float4(constant(0.f), 0.f, 0.f, 0.f);
    auto sum0 = var(zero);
    auto sum1 = var(zero);
    auto sum2 = var(zero);
    auto sum3 = var(zero);
    Array<Var<Float4>*, scoreTileSide> sums {&sum0, &sum1, &sum2, &sum3};

    UInt columnLimit = columnCount;

    if (keyLengths == AttentionKeyLengths::PerSegment)
    {
        columnLimit = var(min(validKeyLengths[tile.segment], columnCount)).get();
    }

    auto col = var(0u);

    loop(col.get() < columnLimit,
         [&]
         {
             auto globalKeyRow = tile.segment * columnCount + col.get();
             auto valueStart = globalKeyRow * valueRowStride + valueColumnOffset
                               + tile.head * headDimension + tile.firstDepth;
             auto values = value.read4(valueStart / fourWideStep);

             for (auto rowSlot = 0; rowSlot < scoreTileSide; ++rowSlot)
             {
                 auto probability =
                     probabilities[tile.probabilityBases[rowSlot] + col.get()];
                 *sums[rowSlot] = sums[rowSlot]->get() + probability * values;
             }

             col = col.get() + 1u;
         });

    return {sum0.get(), sum1.get(), sum2.get(), sum3.get()};
}

void SegmentedAttentionWeightedSumKernel::writeNormalizedRows(
    const RowTileCoordinates& tile, const Array<Float4, scoreTileSide>& weightedSums)
{
    for (auto rowSlot = 0; rowSlot < scoreTileSide; ++rowSlot)
    {
        auto rowOffset = static_cast<unsigned>(rowSlot);
        auto localRow = tile.localFirstRow + rowOffset;

        ifThen(localRow < querySegmentRows,
               [&]
               {
                   auto globalRow = tile.segment * querySegmentRows + localRow;
                   auto rowHead = globalRow * headCount + tile.head;
                   auto total = rowSum[rowHead];
                   const auto& sum = weightedSums[rowSlot];
                   auto outputStart = rowHead * headDimension + tile.firstDepth;

                   write(output, outputStart, sum.x() / total);
                   write(output, outputStart + 1u, sum.y() / total);
                   write(output, outputStart + 2u, sum.z() / total);
                   write(output, outputStart + 3u, sum.w() / total);
               });
    }
}

void SegmentedAttentionWeightedSumKernel::define()
{
    auto position = threadPosition3();
    auto firstDepth = position.x * fourWideStep;
    auto segment = position.y / queryBlocksPerSegment;
    auto localFirstRow = (position.y % queryBlocksPerSegment) * scoreBlock;
    auto head = position.z;

    auto tile = RowTileCoordinates {
        .firstDepth = firstDepth,
        .segment = segment,
        .localFirstRow = localFirstRow,
        .head = head,
    };

    for (auto rowSlot = 0; rowSlot < scoreTileSide; ++rowSlot)
    {
        auto rowOffset = static_cast<unsigned>(rowSlot);
        auto localRow = min(localFirstRow + rowOffset, querySegmentRows - 1u);
        auto globalRow = segment * querySegmentRows + localRow;
        tile.probabilityBases[rowSlot] =
            (globalRow * headCount + head) * columnCount;
    }

    auto weightedSums = accumulateWeightedValues(tile);
    writeNormalizedRows(tile, weightedSums);
}

Tensor buildCausalMask(int rows, int cols, Device& device)
{
    auto values = std::vector<float>((std::size_t) rows * cols);

    for (auto row = 0; row < rows; ++row)
        for (auto col = 0; col < cols; ++col)
            values[(std::size_t) row * cols + col] = col > row ? maskedScore : 0.f;

    return Tensor::fromHostF32(values.data(), {rows, cols}, device);
}

Tensor buildZeroMask(int rows, int cols, Device& device)
{
    auto values = std::vector<float>((std::size_t) rows * cols, 0.f);
    return Tensor::fromHostF32(values.data(), {rows, cols}, device);
}

namespace
{
struct WeightedSumDispatch
{
    const ScoredAttention& inputs;
    const Tensor& rowSum;
    Tensor& output;
    Device& device;
};

bool hasSegmentedWeightedSum(const ScoredAttention& inputs)
{
    auto cols = inputs.scores.dim(scoreColumnAxis);
    return inputs.querySegmentRows > 0 || inputs.validKeyLengths.isValid()
           || inputs.value.rows() != cols;
}

SegmentedWeightedSumGrid resolveWeightedSumGrid(const ScoredAttention& inputs)
{
    auto rows = inputs.scores.dim(scoreRowAxis);
    auto cols = inputs.scores.dim(scoreColumnAxis);

    if (inputs.querySegmentRows > 0)
    {
        assert(rows % inputs.querySegmentRows == 0);
        auto segmentCount = rows / inputs.querySegmentRows;
        assert(inputs.value.rows() == segmentCount * cols);
        return {segmentCount, inputs.querySegmentRows, inputs.heads, inputs.headDim};
    }

    assert(cols > 0);
    assert(inputs.value.rows() % cols == 0);
    auto segmentCount = inputs.value.rows() / cols;
    assert(segmentCount > 0);
    assert(rows % segmentCount == 0);
    return {segmentCount, rows / segmentCount, inputs.heads, inputs.headDim};
}

void dispatchPlainWeightedSum(ComputePass& pass, const WeightedSumDispatch& job)
{
    auto rows = job.inputs.scores.dim(scoreRowAxis);
    auto cols = job.inputs.scores.dim(scoreColumnAxis);
    auto headDimValue = static_cast<std::uint32_t>(job.inputs.headDim);
    auto colsValue = static_cast<std::uint32_t>(cols);
    auto rowStrideValue = static_cast<std::uint32_t>(job.inputs.value.rowStride());
    auto colOffsetValue =
        static_cast<std::uint32_t>(job.inputs.value.columnOffset());

    auto& weightedSumKernel = sharedKernel<AttentionWeightedSumKernel>(job.device);
    weightedSumKernel.value = job.inputs.value.range();
    weightedSumKernel.probabilities = job.inputs.scores;
    weightedSumKernel.rowSum = job.rowSum;
    weightedSumKernel.output = job.output;
    weightedSumKernel.headDimension = headDimValue;
    weightedSumKernel.columnCount = colsValue;
    weightedSumKernel.valueRowStride = rowStrideValue;
    weightedSumKernel.valueColumnOffset = colOffsetValue;
    weightedSumKernel.dispatch(pass, rows, job.inputs.heads, job.inputs.headDim);
}

void dispatchSegmentedWeightedSum(ComputePass& pass, const WeightedSumDispatch& job)
{
    auto cols = job.inputs.scores.dim(scoreColumnAxis);
    auto grid = resolveWeightedSumGrid(job.inputs);
    auto keyLengthsKind = selectKeyLengthsKind(job.inputs.validKeyLengths);
    auto colsValue = static_cast<std::uint32_t>(cols);
    auto rowStrideValue = static_cast<std::uint32_t>(job.inputs.value.rowStride());
    auto colOffsetValue =
        static_cast<std::uint32_t>(job.inputs.value.columnOffset());

    auto& weightedSumKernel = sharedKernel<SegmentedAttentionWeightedSumKernel>(
        job.device, keyLengthsKind);
    weightedSumKernel.value = job.inputs.value.range();
    weightedSumKernel.probabilities = job.inputs.scores;
    weightedSumKernel.rowSum = job.rowSum;
    weightedSumKernel.output = job.output;
    weightedSumKernel.columnCount = colsValue;
    weightedSumKernel.valueRowStride = rowStrideValue;
    weightedSumKernel.valueColumnOffset = colOffsetValue;

    if (job.inputs.validKeyLengths.isValid())
    {
        weightedSumKernel.validKeyLengths = job.inputs.validKeyLengths;
    }

    weightedSumKernel.dispatch(pass, grid);
}

struct AttentionRowCounts
{
    int queryRows = 0;
    int keyRows = 0;
    int heads = 0;
};

bool hasSegmentedLayout(const AttentionSegments& segments)
{
    return segments.querySegmentRows > 0 || segments.keySegmentRows > 0
           || segments.validKeyLengths.isValid();
}

SegmentedScoresGrid resolveSegmentedScoresGrid(const AttentionRowCounts& counts,
                                               const AttentionSegments& segments)
{
    if (segments.querySegmentRows > 0)
    {
        assert(counts.queryRows % segments.querySegmentRows == 0);
        auto segmentCount = counts.queryRows / segments.querySegmentRows;
        assert(segmentCount > 0);
        auto keySegmentRows = segments.keySegmentRows;

        if (keySegmentRows <= 0)
        {
            assert(counts.keyRows % segmentCount == 0);
            keySegmentRows = counts.keyRows / segmentCount;
        }

        assert(counts.keyRows == segmentCount * keySegmentRows);
        return {
            segmentCount, segments.querySegmentRows, keySegmentRows, counts.heads};
    }

    if (segments.keySegmentRows > 0)
    {
        assert(counts.keyRows % segments.keySegmentRows == 0);
        auto segmentCount = counts.keyRows / segments.keySegmentRows;
        assert(segmentCount > 0);
        assert(counts.queryRows % segmentCount == 0);
        return {segmentCount,
                counts.queryRows / segmentCount,
                segments.keySegmentRows,
                counts.heads};
    }

    constexpr auto uintByteSize = static_cast<std::int64_t>(sizeof(std::uint32_t));
    auto segmentCount =
        static_cast<int>(segments.validKeyLengths.bytes / uintByteSize);
    assert(segmentCount > 0);
    assert(counts.queryRows % segmentCount == 0);
    assert(counts.keyRows % segmentCount == 0);
    return {segmentCount,
            counts.queryRows / segmentCount,
            counts.keyRows / segmentCount,
            counts.heads};
}

struct PreparedAttention
{
    const Tensor& query;
    const Tensor& key;
    TensorView value;
    int heads = 0;
    int headDim = 0;
    const AttentionOptions& options;
    Device& device;
};

struct HeadNormInputs
{
    const Tensor& input;
    const Tensor* gamma = nullptr;
    int headDim = 0;
    float epsilon = 0.f;
};

std::optional<Tensor> normalizeHeadIfPresent(ComputePass& pass,
                                             const HeadNormInputs& norm,
                                             Device& device)
{
    if (norm.gamma == nullptr)
    {
        return std::nullopt;
    }

    return rmsNormPerHead(
        pass, norm.input, *norm.gamma, norm.headDim, norm.epsilon, device);
}

Tensor runPlainAttention(ComputePass& pass, const PreparedAttention& prepared)
{
    auto rows = prepared.query.rows();
    auto cols = prepared.key.rows();
    auto scores =
        Tensor::uninitializedF32({rows, prepared.heads, cols}, prepared.device);
    auto headDimFloat = static_cast<float>(prepared.headDim);
    auto scale = 1.f / std::sqrt(headDimFloat);
    auto headDimValue = static_cast<std::uint32_t>(prepared.headDim);
    auto mask = selectMaskKind(prepared.options.mask);

    auto& scoresKernel = sharedKernel<AttentionScoresKernel>(prepared.device, mask);
    scoresKernel.query = prepared.query;
    scoresKernel.key = prepared.key;
    scoresKernel.scores = scores;
    scoresKernel.headDimension = headDimValue;
    scoresKernel.scale = scale;

    if (prepared.options.mask != nullptr)
    {
        scoresKernel.additiveMask = *prepared.options.mask;
    }

    scoresKernel.dispatch(pass, rows, prepared.heads, cols);

    return attendWithScores(pass,
                            scores,
                            prepared.value,
                            prepared.heads,
                            prepared.headDim,
                            prepared.device);
}

Tensor runSegmentedAttention(ComputePass& pass, const PreparedAttention& prepared)
{
    const auto& segments = prepared.options.segments;
    auto rows = prepared.query.rows();
    auto keyRows = prepared.key.rows();
    auto grid =
        resolveSegmentedScoresGrid({rows, keyRows, prepared.heads}, segments);
    auto scores = Tensor::uninitializedF32(
        {rows, prepared.heads, grid.keySegmentRows}, prepared.device);
    auto headDimFloat = static_cast<float>(prepared.headDim);
    auto scale = 1.f / std::sqrt(headDimFloat);
    auto headDimValue = static_cast<std::uint32_t>(prepared.headDim);
    auto maskKind = selectMaskKind(prepared.options.mask);
    auto keyLengthsKind = selectKeyLengthsKind(segments.validKeyLengths);

    auto& scoresKernel = sharedKernel<SegmentedAttentionScoresKernel>(
        prepared.device, maskKind, keyLengthsKind);
    scoresKernel.query = prepared.query;
    scoresKernel.key = prepared.key;
    scoresKernel.scores = scores;
    scoresKernel.headDimension = headDimValue;
    scoresKernel.maskRowModulus = static_cast<std::uint32_t>(rows);
    scoresKernel.scale = scale;

    if (prepared.options.mask != nullptr)
    {
        scoresKernel.additiveMask = *prepared.options.mask;
        auto maskRows = static_cast<std::uint32_t>(prepared.options.mask->rows());
        scoresKernel.maskRowModulus = maskRows;
    }

    if (segments.validKeyLengths.isValid())
    {
        scoresKernel.validKeyLengths = segments.validKeyLengths;
    }

    scoresKernel.dispatch(pass, grid);

    return attendWithScores(pass,
                            {.scores = scores,
                             .value = prepared.value,
                             .heads = prepared.heads,
                             .headDim = prepared.headDim,
                             .querySegmentRows = grid.querySegmentRows,
                             .validKeyLengths = segments.validKeyLengths},
                            prepared.device);
}
} // namespace

Tensor attendWithScores(ComputePass& pass,
                        const ScoredAttention& inputs,
                        Device& device)
{
    constexpr auto vectorAlignment = static_cast<int>(fourWideStep);
    assert(inputs.value.rowStride() % vectorAlignment == 0);
    assert(inputs.value.columnOffset() % vectorAlignment == 0);
    (void) vectorAlignment;

    auto rows = inputs.scores.dim(scoreRowAxis);
    auto cols = inputs.scores.dim(scoreColumnAxis);

    auto rowSum = Tensor::uninitializedF32({rows * inputs.heads}, device);
    auto output =
        Tensor::uninitializedF32({rows, inputs.heads, inputs.headDim}, device);

    auto& statsKernel = sharedKernel<AttentionRowStatsKernel>(device);
    statsKernel.scores = inputs.scores;
    statsKernel.rowSum = rowSum;
    statsKernel.dispatch(pass, rows, inputs.heads, cols);

    auto dispatchJob = WeightedSumDispatch {inputs, rowSum, output, device};

    if (hasSegmentedWeightedSum(inputs))
    {
        dispatchSegmentedWeightedSum(pass, dispatchJob);
        return output;
    }

    dispatchPlainWeightedSum(pass, dispatchJob);
    return output;
}

Tensor attendWithScores(ComputePass& pass,
                        Tensor& scores,
                        const TensorView& value,
                        int heads,
                        int headDim,
                        Device& device)
{
    return attendWithScores(
        pass,
        ScoredAttention {
            .scores = scores, .value = value, .heads = heads, .headDim = headDim},
        device);
}

Tensor attention(ComputePass& pass,
                 const Tensor& query,
                 const Tensor& key,
                 const TensorView& value,
                 int heads,
                 int headDim,
                 const AttentionOptions& options,
                 Device& device)
{
    auto normalizedQueryStorage = normalizeHeadIfPresent(
        pass, {query, options.queryNorm, headDim, options.normEpsilon}, device);
    const auto& normalizedQuery =
        normalizedQueryStorage.has_value() ? *normalizedQueryStorage : query;

    auto normalizedKeyStorage = normalizeHeadIfPresent(
        pass, {key, options.keyNorm, headDim, options.normEpsilon}, device);
    const auto& normalizedKey =
        normalizedKeyStorage.has_value() ? *normalizedKeyStorage : key;

    auto prepared = PreparedAttention {
        normalizedQuery, normalizedKey, value, heads, headDim, options, device};

    if (hasSegmentedLayout(options.segments))
    {
        return runSegmentedAttention(pass, prepared);
    }

    return runPlainAttention(pass, prepared);
}
} // namespace eacp::ML
