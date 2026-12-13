add_library(sa3_text_encoder STATIC)

target_include_directories(sa3_text_encoder PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_text_encoder PUBLIC sa3_ml TamberRuntimeTokenizer)

target_sources(sa3_text_encoder PRIVATE
        Tokenizer/BpeTokenizer.cpp
        Encoder/GemmaAttention.cpp
        Encoder/T5GemmaEncoder.cpp
        SA3TextEncoder.cpp)

set_default_target_setting(sa3_text_encoder)
eacp_enable_unity_build(sa3_text_encoder)
add_ide_sources(sa3_text_encoder)
