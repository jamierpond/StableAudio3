#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <sa3_ml/Tensor/Tensor.h>

namespace eacp::SA3DiT
{
class AddBroadcastRowKernel final : public GPU::ComputeProgram
{
public:
    AddBroadcastRowKernel();

    void dispatch(GPU::ComputePass& pass, int postPrefixRows, int columns);

    GPU::Uniform<GPU::OutputBuffer> values;
    GPU::Uniform<GPU::InputBuffer> addend;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> rowStart;
    GPU::Uniform<GPU::UInt> segmentRows;
    GPU::Uniform<GPU::UInt> addendRowStride;

    EACP_SHADER(values, addend, columnCount, rowStart, segmentRows, addendRowStride)

private:
    void define() override;
};

class AdaLNModulateKernel final : public GPU::ComputeProgram
{
public:
    AdaLNModulateKernel();

    void dispatch(GPU::ComputePass& pass, int rows, int columns);

    GPU::Uniform<GPU::InputBuffer> input;
    GPU::Uniform<GPU::InputBuffer> scale;
    GPU::Uniform<GPU::InputBuffer> shift;
    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> segmentRows;
    GPU::Uniform<GPU::UInt> scaleRowStride;
    GPU::Uniform<GPU::UInt> shiftRowStride;
    GPU::Uniform<GPU::UInt> scaleColumnOffset;
    GPU::Uniform<GPU::UInt> shiftColumnOffset;

    EACP_SHADER(input,
                scale,
                shift,
                output,
                columnCount,
                segmentRows,
                scaleRowStride,
                shiftRowStride,
                scaleColumnOffset,
                shiftColumnOffset)

private:
    void define() override;
};

class SigmoidGateKernel final : public GPU::ComputeProgram
{
public:
    SigmoidGateKernel();

    void dispatch(GPU::ComputePass& pass, int rows, int columns);

    GPU::Uniform<GPU::InputBuffer> input;
    GPU::Uniform<GPU::InputBuffer> gate;
    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> segmentRows;
    GPU::Uniform<GPU::UInt> gateRowStride;
    GPU::Uniform<GPU::UInt> gateColumnOffset;

    EACP_SHADER(input,
                gate,
                output,
                columnCount,
                segmentRows,
                gateRowStride,
                gateColumnOffset)

private:
    void define() override;
};

class ExpoFourierFeaturesKernel final : public GPU::ComputeProgram
{
public:
    ExpoFourierFeaturesKernel();

    void dispatch(GPU::ComputePass& pass, int halfDim, int batchCount = 1);

    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::InputBuffer> values;
    GPU::Uniform<GPU::Float> logMinFreq;
    GPU::Uniform<GPU::Float> logMaxFreq;
    GPU::Uniform<GPU::Float> rampDenominator;
    GPU::Uniform<GPU::UInt> halfDim;

    EACP_SHADER(output, values, logMinFreq, logMaxFreq, rampDenominator, halfDim)

private:
    void define() override;
};

struct RowBroadcast
{
    const ML::Tensor& addend;
    int rowStart = 0;
    int segmentRows = 0;
};

ML::Tensor addBroadcastRow(GPU::ComputePass& pass,
                           const ML::Tensor& values,
                           const RowBroadcast& broadcast,
                           GPU::Device& device = GPU::Device::shared());

struct ScaleAndShift
{
    GPU::BufferRange scale;
    GPU::BufferRange shift;
};

struct SegmentedScaleAndShift
{
    SegmentedScaleAndShift(ML::TensorView scaleToUse,
                           ML::TensorView shiftToUse,
                           int segmentRowsToUse)
        : scale(scaleToUse)
        , shift(shiftToUse)
        , segmentRows(segmentRowsToUse)
    {
    }

    ML::TensorView scale;
    ML::TensorView shift;
    int segmentRows = 0;
};

struct SegmentedGate
{
    SegmentedGate(ML::TensorView gateToUse, int segmentRowsToUse)
        : gate(gateToUse)
        , segmentRows(segmentRowsToUse)
    {
    }

    ML::TensorView gate;
    int segmentRows = 0;
};

ML::Tensor adaLNModulate(GPU::ComputePass& pass,
                         const ML::Tensor& input,
                         const ScaleAndShift& modulation,
                         GPU::Device& device = GPU::Device::shared());

ML::Tensor adaLNModulate(GPU::ComputePass& pass,
                         const ML::Tensor& input,
                         const SegmentedScaleAndShift& modulation,
                         GPU::Device& device = GPU::Device::shared());

ML::Tensor sigmoidGate(GPU::ComputePass& pass,
                       const ML::Tensor& input,
                       const GPU::BufferRange& gate,
                       GPU::Device& device = GPU::Device::shared());

ML::Tensor sigmoidGate(GPU::ComputePass& pass,
                       const ML::Tensor& input,
                       const SegmentedGate& modulation,
                       GPU::Device& device = GPU::Device::shared());

ML::Tensor squeezeTrailingUnitDim(ML::Tensor input);

struct FrequencyRange
{
    float minFreq = 0.f;
    float maxFreq = 0.f;
};

struct FourierFeatureInput
{
    float value = 0.f;
    int dim = 0;
    FrequencyRange frequencies = {};
};

struct BatchFourierFeatureInput
{
    const ML::Tensor& values;
    int dim = 0;
    FrequencyRange frequencies = {};
};

ML::Tensor expoFourierFeaturesBatch(GPU::ComputePass& pass,
                                    const BatchFourierFeatureInput& input,
                                    GPU::Device& device = GPU::Device::shared());

ML::Tensor expoFourierFeatures(GPU::ComputePass& pass,
                               const FourierFeatureInput& input,
                               GPU::Device& device = GPU::Device::shared());
} // namespace eacp::SA3DiT
