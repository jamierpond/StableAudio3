add_library(sa3_loader STATIC)

target_include_directories(sa3_loader PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_loader PUBLIC sa3_ml Miro)

target_sources(sa3_loader PRIVATE
        SafetensorsReflector.cpp)

set_default_target_setting(sa3_loader)
eacp_enable_unity_build(sa3_loader)
add_ide_sources(sa3_loader)
