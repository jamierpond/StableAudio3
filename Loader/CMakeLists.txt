add_library(eacp-sa3-loader STATIC)

target_include_directories(eacp-sa3-loader PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(eacp-sa3-loader PUBLIC eacp-ml-kernels Miro)

target_sources(eacp-sa3-loader PRIVATE
        SafetensorsReflector.cpp)

set_default_target_setting(eacp-sa3-loader)
eacp_enable_unity_build(eacp-sa3-loader)
add_ide_sources(eacp-sa3-loader)
