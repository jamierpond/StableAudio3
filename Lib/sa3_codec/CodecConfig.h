#pragma once

namespace eacp::SA3Codec
{
enum class CodecAttentionMode
{
    ChunkMidpointShift,
    SlidingWindow
};

struct CodecConfig
{
    int channels = 0;
    int transformerDim = 0;
    int transformerDepth = 0;
    int dimHeads = 64;
    int stride = 16;
    int patchChannels = 512;
    int decoderMappingKernelSize = 3;
    int decoderSinusoidalBlockCount = 0;
    CodecAttentionMode attentionMode = CodecAttentionMode::ChunkMidpointShift;
    int chunkSize = 32;
    int slidingWindowRadiusChunks = 1;

    int heads() const { return transformerDim / dimHeads; }

    static CodecConfig sameS()
    {
        constexpr auto sameSChannels = 128;
        constexpr auto sameSTransformerDim = 768;
        constexpr auto sameSTransformerDepth = 6;

        return CodecConfig {.channels = sameSChannels,
                            .transformerDim = sameSTransformerDim,
                            .transformerDepth = sameSTransformerDepth,
                            .slidingWindowRadiusChunks = 0};
    }

    static CodecConfig sameL()
    {
        constexpr auto sameLChannels = 256;
        constexpr auto sameLTransformerDim = 1536;
        constexpr auto sameLTransformerDepth = 12;
        constexpr auto sameLMappingKernelSize = 1;
        constexpr auto sameLSinusoidalBlockCount = 8;

        return CodecConfig {.channels = sameLChannels,
                            .transformerDim = sameLTransformerDim,
                            .transformerDepth = sameLTransformerDepth,
                            .decoderMappingKernelSize = sameLMappingKernelSize,
                            .decoderSinusoidalBlockCount = sameLSinusoidalBlockCount,
                            .attentionMode = CodecAttentionMode::SlidingWindow};
    }
};
} // namespace eacp::SA3Codec
