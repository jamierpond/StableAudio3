add_library(sa3_checkpoints STATIC
        Checkpoints.cpp)

target_include_directories(sa3_checkpoints PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_checkpoints PUBLIC eacp-core PRIVATE eacp-network)

set_default_target_setting(sa3_checkpoints)
add_ide_sources(sa3_checkpoints)
