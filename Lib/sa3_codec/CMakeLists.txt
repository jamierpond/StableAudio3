add_library(sa3_codec STATIC)

target_include_directories(sa3_codec PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_codec PUBLIC sa3_ml)

target_sources(sa3_codec PRIVATE
        CodecTransformerBlock.cpp
        GpuOps.cpp
        HostMatrix.cpp
        PatchedPretransform.cpp
        SA3Codec.cpp
        SoftNormBottleneck.cpp
        TransformerResamplingBlock.cpp
        WavFile.cpp
        WNConv1d.cpp)

set_default_target_setting(sa3_codec)
eacp_enable_unity_build(sa3_codec)
add_ide_sources(sa3_codec)
