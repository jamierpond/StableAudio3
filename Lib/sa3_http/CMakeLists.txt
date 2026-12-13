add_library(sa3_http STATIC
        HttpService.cpp
        WavPack.cpp)

target_include_directories(sa3_http PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_http
        PUBLIC
            sa3_pipeline
            eacp-network
            Miro
        PRIVATE
            miniz)

set_default_target_setting(sa3_http)
eacp_enable_unity_build(sa3_http)
add_ide_sources(sa3_http)
