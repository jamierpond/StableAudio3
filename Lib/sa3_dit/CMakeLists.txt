add_library(sa3_dit STATIC)

target_include_directories(sa3_dit PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_dit PUBLIC sa3_ml)

target_sources(sa3_dit PRIVATE
        Ops.cpp
        SA3DiT.cpp
        Weights.cpp)

set_default_target_setting(sa3_dit)
eacp_enable_unity_build(sa3_dit)
add_ide_sources(sa3_dit)
