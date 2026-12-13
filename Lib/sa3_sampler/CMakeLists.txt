add_library(sa3_sampler STATIC)

target_include_directories(sa3_sampler PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_sampler PUBLIC sa3_dit)

target_sources(sa3_sampler PRIVATE
        Probe.cpp
        Sampler.cpp)

set_default_target_setting(sa3_sampler)
eacp_enable_unity_build(sa3_sampler)
add_ide_sources(sa3_sampler)
