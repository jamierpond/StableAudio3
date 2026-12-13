add_library(sa3_pipeline STATIC
        Batcher.cpp
        Pipeline.cpp)

target_include_directories(sa3_pipeline PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_pipeline PUBLIC
        sa3_checkpoints
        sa3_text_encoder
        sa3_dit
        sa3_codec
        sa3_sampler)

set_default_target_setting(sa3_pipeline)
add_ide_sources(sa3_pipeline)
