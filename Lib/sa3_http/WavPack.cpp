#include "WavPack.h"

#include <miniz.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace eacp::SA3Http
{
namespace
{
constexpr auto wavPackMagicText = std::string_view {"SA3W"};
constexpr auto magicByteCount = std::size_t {4};
constexpr auto uint16ByteCount = std::size_t {2};
constexpr auto uint32ByteCount = std::size_t {4};
constexpr auto uint64ByteCount = std::size_t {8};
constexpr auto packHeaderByteCount = std::size_t {12};
constexpr auto clipRecordHeaderByteCount = std::size_t {16};
constexpr auto bitsPerByte = std::size_t {8};
constexpr auto lowByteMask = std::uint64_t {0xff};

constexpr auto gzipFixedHeaderByteCount = std::size_t {10};
constexpr auto gzipTrailerByteCount = std::size_t {8};
constexpr auto minimumGzipMemberByteCount =
    gzipFixedHeaderByteCount + gzipTrailerByteCount;

constexpr auto gzipMagicFirstByte = std::uint8_t {0x1f};
constexpr auto gzipMagicSecondByte = std::uint8_t {0x8b};
constexpr auto gzipMethodDeflate = std::uint8_t {0x08};
constexpr auto gzipMethodByteOffset = std::size_t {2};
constexpr auto gzipFlagsByteOffset = std::size_t {3};

constexpr auto gzipFlagHeaderCrc = std::uint8_t {0x02};
constexpr auto gzipFlagExtraField = std::uint8_t {0x04};
constexpr auto gzipFlagOriginalName = std::uint8_t {0x08};
constexpr auto gzipFlagComment = std::uint8_t {0x10};
constexpr auto gzipReservedFlagsMask = std::uint8_t {0xe0};
constexpr auto gzipStringTerminator = std::uint8_t {0x00};
constexpr auto gzipHeaderCrc16Mask = std::uint32_t {0xffff};

constexpr auto rawDeflateWindowBits = -MZ_DEFAULT_WINDOW_BITS;
constexpr auto inflateChunkLimit = std::size_t {1} << 30;
constexpr auto inflateScratchByteCount = std::size_t {1} << 18;

struct BinaryCursor
{
    std::span<const std::uint8_t> bytes;
    std::size_t offset = 0;

    [[nodiscard]] std::size_t remainingCount() const
    {
        return bytes.size() - offset;
    }
};

struct LittleEndianUint32
{
    std::uint32_t value = 0;
};

struct LittleEndianUint64
{
    std::uint64_t value = 0;
};

struct ClipRecordHeader
{
    std::uint64_t seed = 0;
    int sampleRate = 0;
    std::uint32_t wavByteCount = 0;
};

struct GzipPayloadSlices
{
    std::span<const std::uint8_t> deflateStream;
    std::uint32_t expectedCrc32 = 0;
    std::uint32_t expectedSizeModulo32 = 0;
};

class RawDeflateStreamGuard
{
public:
    RawDeflateStreamGuard()
    {
        if (mz_inflateInit2(&stream, rawDeflateWindowBits) != MZ_OK)
        {
            throw std::runtime_error {"Could not initialize gzip deflate stream"};
        }
    }

    ~RawDeflateStreamGuard() { mz_inflateEnd(&stream); }

    RawDeflateStreamGuard(const RawDeflateStreamGuard&) = delete;
    RawDeflateStreamGuard& operator=(const RawDeflateStreamGuard&) = delete;

    mz_stream stream {};
};

void appendRawByteSpan(EA::Vector<std::uint8_t>& destination,
                       std::span<const std::uint8_t> source)
{
    if (source.empty())
    {
        return;
    }

    const auto previousSize = destination.getSize();
    destination.resize(previousSize + source.size());
    std::memcpy(destination.data() + previousSize, source.data(), source.size());
}

void appendLittleEndianUint32(EA::Vector<std::uint8_t>& destination,
                              LittleEndianUint32 word)
{
    auto encoded = std::array<std::uint8_t, uint32ByteCount> {};

    for (auto byteIndex = std::size_t {0}; byteIndex < uint32ByteCount; ++byteIndex)
    {
        const auto shifted =
            static_cast<std::uint64_t>(word.value) >> (byteIndex * bitsPerByte);
        encoded[byteIndex] = static_cast<std::uint8_t>(shifted & lowByteMask);
    }

    appendRawByteSpan(destination, encoded);
}

void appendLittleEndianUint64(EA::Vector<std::uint8_t>& destination,
                              LittleEndianUint64 word)
{
    auto encoded = std::array<std::uint8_t, uint64ByteCount> {};

    for (auto byteIndex = std::size_t {0}; byteIndex < uint64ByteCount; ++byteIndex)
    {
        const auto shifted = word.value >> (byteIndex * bitsPerByte);
        encoded[byteIndex] = static_cast<std::uint8_t>(shifted & lowByteMask);
    }

    appendRawByteSpan(destination, encoded);
}

std::span<const std::uint8_t> takeCursorBytes(BinaryCursor& cursor,
                                              std::size_t byteCount,
                                              std::string_view errorMessage)
{
    if (cursor.remainingCount() < byteCount)
    {
        throw std::runtime_error {std::string {errorMessage}};
    }

    const auto slice = cursor.bytes.subspan(cursor.offset, byteCount);
    cursor.offset += byteCount;
    return slice;
}

std::uint16_t readLittleEndianUint16(BinaryCursor& cursor,
                                     std::string_view errorMessage)
{
    const auto bytes = takeCursorBytes(cursor, uint16ByteCount, errorMessage);
    const auto lowByte = static_cast<std::uint16_t>(bytes[0]);
    const auto highByte = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(bytes[1]) << bitsPerByte);
    return static_cast<std::uint16_t>(lowByte | highByte);
}

std::uint32_t readLittleEndianUint32(BinaryCursor& cursor,
                                     std::string_view errorMessage)
{
    const auto bytes = takeCursorBytes(cursor, uint32ByteCount, errorMessage);
    auto value = std::uint32_t {0};

    for (auto byteIndex = std::size_t {0}; byteIndex < uint32ByteCount; ++byteIndex)
    {
        const auto byteWord = static_cast<std::uint32_t>(bytes[byteIndex]);
        value |= byteWord << (byteIndex * bitsPerByte);
    }

    return value;
}

std::uint64_t readLittleEndianUint64(BinaryCursor& cursor,
                                     std::string_view errorMessage)
{
    const auto bytes = takeCursorBytes(cursor, uint64ByteCount, errorMessage);
    auto value = std::uint64_t {0};

    for (auto byteIndex = std::size_t {0}; byteIndex < uint64ByteCount; ++byteIndex)
    {
        const auto byteWord = static_cast<std::uint64_t>(bytes[byteIndex]);
        value |= byteWord << (byteIndex * bitsPerByte);
    }

    return value;
}

std::size_t calculatePackedByteTotal(std::span<const PackedWavClip> clips)
{
    constexpr auto maxUint32Size =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());

    if (clips.size() > maxUint32Size)
    {
        throw std::runtime_error {"Packed WAV clip count exceeds 32-bit limit"};
    }

    auto totalBytes = packHeaderByteCount;

    for (const auto& clip: clips)
    {
        if (clip.sampleRate <= 0)
        {
            throw std::runtime_error {
                "Packed WAV clip sample rate must be positive"};
        }

        if (clip.wavBytes.getSize() > maxUint32Size)
        {
            throw std::runtime_error {"Packed WAV clip exceeds 32-bit byte limit"};
        }

        totalBytes += clipRecordHeaderByteCount + clip.wavBytes.getSize();
    }

    return totalBytes;
}

void appendClipRecord(EA::Vector<std::uint8_t>& buffer, const PackedWavClip& clip)
{
    const auto sampleRateWord = static_cast<std::uint32_t>(clip.sampleRate);
    const auto wavByteCountWord =
        static_cast<std::uint32_t>(clip.wavBytes.getSize());
    const auto wavSpan = std::span<const std::uint8_t> {clip.wavBytes.data(),
                                                        clip.wavBytes.getSize()};

    appendLittleEndianUint64(buffer, {clip.seed});
    appendLittleEndianUint32(buffer, {sampleRateWord});
    appendLittleEndianUint32(buffer, {wavByteCountWord});
    appendRawByteSpan(buffer, wavSpan);
}

std::uint32_t parseWavPackHeaderClipCount(BinaryCursor& cursor)
{
    const auto magicBytes = takeCursorBytes(
        cursor, magicByteCount, "Packed WAV stream is shorter than SA3W header");
    const auto magicView = std::string_view {
        reinterpret_cast<const char*>(magicBytes.data()), magicByteCount};

    if (magicView != wavPackMagicText)
    {
        throw std::runtime_error {
            "Packed WAV stream does not begin with SA3W magic"};
    }

    const auto formatVersion =
        readLittleEndianUint32(cursor, "Truncated version in SA3W header");

    if (formatVersion != wavPackFormatVersion)
    {
        throw std::runtime_error {"Unsupported SA3W format version"};
    }

    return readLittleEndianUint32(cursor, "Truncated clip count in SA3W header");
}

ClipRecordHeader readClipRecordHeader(BinaryCursor& cursor)
{
    constexpr auto maxPositiveInt =
        static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    const auto seed =
        readLittleEndianUint64(cursor, "Truncated clip seed in SA3W stream");
    const auto rawSampleRate =
        readLittleEndianUint32(cursor, "Truncated clip sample rate in SA3W stream");
    const auto wavByteCount =
        readLittleEndianUint32(cursor, "Truncated clip byte count in SA3W stream");

    if (rawSampleRate == 0 || rawSampleRate > maxPositiveInt)
    {
        throw std::runtime_error {"Invalid clip sample rate in SA3W stream"};
    }

    return ClipRecordHeader {
        .seed = seed,
        .sampleRate = static_cast<int>(rawSampleRate),
        .wavByteCount = wavByteCount,
    };
}

PackedWavClip readPackedClipRecord(BinaryCursor& cursor)
{
    const auto header = readClipRecordHeader(cursor);
    const auto wavSlice =
        takeCursorBytes(cursor,
                        static_cast<std::size_t>(header.wavByteCount),
                        "Truncated WAV bytes in SA3W stream");

    auto clip = PackedWavClip {
        .seed = header.seed,
        .sampleRate = header.sampleRate,
        .wavBytes = {},
    };
    appendRawByteSpan(clip.wavBytes, wavSlice);
    return clip;
}

void skipZeroTerminatedGzipString(BinaryCursor& headerCursor,
                                  std::string_view errorMessage)
{
    while (headerCursor.remainingCount() > 0)
    {
        const auto currentByte = headerCursor.bytes[headerCursor.offset];
        ++headerCursor.offset;

        if (currentByte == gzipStringTerminator)
        {
            return;
        }
    }

    throw std::runtime_error {std::string {errorMessage}};
}

void skipOptionalGzipHeaderFields(BinaryCursor& headerCursor, std::uint8_t flags)
{
    if ((flags & gzipFlagExtraField) != 0)
    {
        const auto extraLength = readLittleEndianUint16(
            headerCursor, "Truncated FEXTRA length in gzip header");
        takeCursorBytes(headerCursor,
                        static_cast<std::size_t>(extraLength),
                        "Truncated FEXTRA payload in gzip header");
    }

    if ((flags & gzipFlagOriginalName) != 0)
    {
        skipZeroTerminatedGzipString(headerCursor,
                                     "Unterminated FNAME string in gzip header");
    }

    if ((flags & gzipFlagComment) != 0)
    {
        skipZeroTerminatedGzipString(headerCursor,
                                     "Unterminated FCOMMENT string in gzip header");
    }

    if ((flags & gzipFlagHeaderCrc) != 0)
    {
        const auto headerByteLength = headerCursor.offset;
        const auto expectedHeaderCrc =
            readLittleEndianUint16(headerCursor, "Truncated FHCRC in gzip header");
        const auto computedHeaderCrc = static_cast<std::uint16_t>(
            mz_crc32(MZ_CRC32_INIT, headerCursor.bytes.data(), headerByteLength)
            & gzipHeaderCrc16Mask);

        if (computedHeaderCrc != expectedHeaderCrc)
        {
            throw std::runtime_error {"Gzip header CRC16 mismatch"};
        }
    }
}

GzipPayloadSlices parseGzipMemberFraming(std::span<const std::uint8_t> gzippedBytes)
{
    if (gzippedBytes.size() < minimumGzipMemberByteCount)
    {
        throw std::runtime_error {
            "Gzip stream is shorter than RFC 1952 header and trailer"};
    }

    const auto hasGzipMagic = gzippedBytes[0] == gzipMagicFirstByte
                              && gzippedBytes[1] == gzipMagicSecondByte;

    if (!hasGzipMagic)
    {
        throw std::runtime_error {"Gzip stream has invalid magic bytes"};
    }

    if (gzippedBytes[gzipMethodByteOffset] != gzipMethodDeflate)
    {
        throw std::runtime_error {"Gzip stream uses unsupported compression method"};
    }

    const auto flags = gzippedBytes[gzipFlagsByteOffset];

    if ((flags & gzipReservedFlagsMask) != 0)
    {
        throw std::runtime_error {"Gzip stream sets reserved flag bits"};
    }

    const auto trailerOffset = gzippedBytes.size() - gzipTrailerByteCount;
    auto headerAndBodyCursor =
        BinaryCursor {.bytes = gzippedBytes.subspan(0, trailerOffset),
                      .offset = gzipFixedHeaderByteCount};
    skipOptionalGzipHeaderFields(headerAndBodyCursor, flags);

    auto trailerCursor =
        BinaryCursor {.bytes = gzippedBytes.subspan(trailerOffset), .offset = 0};
    const auto expectedCrc32 =
        readLittleEndianUint32(trailerCursor, "Truncated CRC32 in gzip trailer");
    const auto expectedSize =
        readLittleEndianUint32(trailerCursor, "Truncated ISIZE in gzip trailer");

    return GzipPayloadSlices {
        .deflateStream =
            headerAndBodyCursor.bytes.subspan(headerAndBodyCursor.offset),
        .expectedCrc32 = expectedCrc32,
        .expectedSizeModulo32 = expectedSize,
    };
}

EA::Vector<std::uint8_t>
    inflateRawDeflatePayload(const GzipPayloadSlices& payloadSlices)
{
    auto inflaterGuard = RawDeflateStreamGuard {};
    auto& stream = inflaterGuard.stream;
    auto scratch = std::vector<std::uint8_t>(inflateScratchByteCount);
    auto inflated = EA::Vector<std::uint8_t> {};
    auto consumed = std::size_t {0};

    while (true)
    {
        const auto remainingInput = payloadSlices.deflateStream.size() - consumed;
        const auto inputChunk =
            static_cast<unsigned int>(std::min(remainingInput, inflateChunkLimit));

        stream.next_in = payloadSlices.deflateStream.data() + consumed;
        stream.avail_in = inputChunk;
        stream.next_out = scratch.data();
        stream.avail_out = static_cast<unsigned int>(scratch.size());

        const auto status = mz_inflate(&stream, MZ_NO_FLUSH);
        consumed += inputChunk - stream.avail_in;
        const auto produced = scratch.size() - stream.avail_out;
        appendRawByteSpan(inflated,
                          std::span<const std::uint8_t> {scratch.data(), produced});

        if (status == MZ_STREAM_END)
        {
            break;
        }

        const auto stalledWithoutProgress = inputChunk == 0 && produced == 0;

        if (status != MZ_OK || stalledWithoutProgress)
        {
            throw std::runtime_error {
                "Corrupt or truncated deflate stream in gzip payload"};
        }
    }

    if (consumed != payloadSlices.deflateStream.size())
    {
        throw std::runtime_error {
            "Unexpected trailing bytes after deflate stream in gzip payload"};
    }

    return inflated;
}

void verifyGzipTrailerAgainstInflated(const EA::Vector<std::uint8_t>& inflated,
                                      const GzipPayloadSlices& payloadSlices)
{
    const auto actualCrc32 = static_cast<std::uint32_t>(
        mz_crc32(MZ_CRC32_INIT, inflated.data(), inflated.getSize()));

    if (actualCrc32 != payloadSlices.expectedCrc32)
    {
        throw std::runtime_error {"Gzip CRC32 checksum mismatch"};
    }

    const auto actualSizeModulo32 = static_cast<std::uint32_t>(inflated.getSize());

    if (actualSizeModulo32 != payloadSlices.expectedSizeModulo32)
    {
        throw std::runtime_error {"Gzip uncompressed size mismatch"};
    }
}
} // namespace

PackedWavClip encodeWaveformToPackedClip(const SA3Codec::StereoWaveform& waveform,
                                         int sampleRate,
                                         std::uint64_t seed)
{
    if (sampleRate <= 0)
    {
        throw std::runtime_error {"Packed WAV clip sample rate must be positive"};
    }

    return PackedWavClip {
        .seed = seed,
        .sampleRate = sampleRate,
        .wavBytes = SA3Codec::encodeWavBytes(waveform, sampleRate),
    };
}

SA3Codec::WavFileContents decodeWaveformFromPackedClip(const PackedWavClip& clip)
{
    const auto wavSpan = std::span<const std::uint8_t> {clip.wavBytes.data(),
                                                        clip.wavBytes.getSize()};
    auto decoded = SA3Codec::decodeWavBytes(wavSpan, "packed WAV clip");

    if (decoded.sampleRate != clip.sampleRate)
    {
        throw std::runtime_error {
            "Packed WAV clip header sample rate does not match RIFF fmt chunk"};
    }

    return decoded;
}

EA::Vector<std::uint8_t> packWavArray(std::span<const PackedWavClip> clips)
{
    const auto totalBytes = calculatePackedByteTotal(clips);
    const auto magicSpan = std::span<const std::uint8_t> {
        reinterpret_cast<const std::uint8_t*>(wavPackMagicText.data()),
        wavPackMagicText.size()};

    auto packed = EA::Vector<std::uint8_t> {};
    packed.reserve(totalBytes);
    appendRawByteSpan(packed, magicSpan);
    appendLittleEndianUint32(packed, {wavPackFormatVersion});
    appendLittleEndianUint32(packed, {static_cast<std::uint32_t>(clips.size())});

    for (const auto& clip: clips)
    {
        appendClipRecord(packed, clip);
    }

    return packed;
}

EA::Vector<PackedWavClip> unpackWavArray(std::span<const std::uint8_t> packedBytes)
{
    auto cursor = BinaryCursor {.bytes = packedBytes, .offset = 0};
    const auto clipCount = parseWavPackHeaderClipCount(cursor);

    auto clips = EA::Vector<PackedWavClip> {};
    clips.reserve(static_cast<std::size_t>(clipCount));

    for (auto clipIndex = std::uint32_t {0}; clipIndex < clipCount; ++clipIndex)
    {
        clips.add(readPackedClipRecord(cursor));
    }

    if (cursor.remainingCount() != 0)
    {
        throw std::runtime_error {"Unexpected trailing bytes in SA3W stream"};
    }

    return clips;
}

EA::Vector<std::uint8_t> packWavArrayGzip(std::span<const PackedWavClip> clips,
                                          Zip::Level level)
{
    const auto packed = packWavArray(clips);
    const auto packedSpan =
        Span<const std::uint8_t> {packed.data(), packed.getSize()};
    auto gzipped = Zip::gzip(packedSpan, level);

    if (gzipped.empty())
    {
        throw std::runtime_error {"Could not gzip packed WAV array"};
    }

    return gzipped;
}

EA::Vector<PackedWavClip>
    unpackWavArrayGzip(std::span<const std::uint8_t> gzippedBytes)
{
    const auto payloadSlices = parseGzipMemberFraming(gzippedBytes);
    const auto inflated = inflateRawDeflatePayload(payloadSlices);
    verifyGzipTrailerAgainstInflated(inflated, payloadSlices);

    return unpackWavArray(
        std::span<const std::uint8_t> {inflated.data(), inflated.getSize()});
}
} // namespace eacp::SA3Http
