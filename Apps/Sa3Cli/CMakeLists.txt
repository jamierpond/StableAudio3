add_executable(Sa3Cli Main.cpp)
target_link_libraries(Sa3Cli PRIVATE sa3_pipeline)
set_default_target_setting(Sa3Cli)
