#pragma once

#include <eacp/GPU/Codegen/ComputeProgram.h>
#include <ML/Tensor/Tensor.h>

namespace eacp::SA3DiT
{
class AddBroadcastRowKernel final : public GPU::ComputeProgram
{
public:
    AddBroadcastRowKernel();

    void dispatch(GPU::ComputePass& pass, int rowStart, int rowCount, int columns);

    GPU::Uniform<GPU::OutputBuffer> values;
    GPU::Uniform<GPU::InputBuffer> addend;
    GPU::Uniform<GPU::UInt> columnCount;
    GPU::Uniform<GPU::UInt> rowStart;

    EACP_SHADER(values, addend, columnCount, rowStart)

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

    EACP_SHADER(input, scale, shift, output, columnCount)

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

    EACP_SHADER(input, gate, output, columnCount)

private:
    void define() override;
};

class ExpoFourierFeaturesKernel final : public GPU::ComputeProgram
{
public:
    ExpoFourierFeaturesKernel();

    void dispatch(GPU::ComputePass& pass, int halfDim);

    GPU::Uniform<GPU::OutputBuffer> output;
    GPU::Uniform<GPU::Float> value;
    GPU::Uniform<GPU::Float> logMinFreq;
    GPU::Uniform<GPU::Float> logMaxFreq;
    GPU::Uniform<GPU::Float> rampDenominator;
    GPU::Uniform<GPU::UInt> halfDim;

    EACP_SHADER(output, value, logMinFreq, logMaxFreq, rampDenominator, halfDim)

private:
    void define() override;
};

struct RowBroadcast
{
    const ML::Tensor& addend;
    int rowStart = 0;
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

// scale, shift and gate are ranges, so a tensor binds whole and a row of a
// larger one - the adaLN modulation vector is six side by side - is read where
// it lies rather than copied out first.
ML::Tensor adaLNModulate(GPU::ComputePass& pass,
                         const ML::Tensor& input,
                         const ScaleAndShift& modulation,
                         GPU::Device& device = GPU::Device::shared());

ML::Tensor sigmoidGate(GPU::ComputePass& pass,
                       const ML::Tensor& input,
                       const GPU::BufferRange& gate,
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

ML::Tensor expoFourierFeatures(GPU::ComputePass& pass,
                               const FourierFeatureInput& input,
                               GPU::Device& device = GPU::Device::shared());
} // namespace eacp::SA3DiT
