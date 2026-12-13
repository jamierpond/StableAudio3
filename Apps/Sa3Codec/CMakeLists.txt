add_executable(Sa3Codec Main.cpp)
target_link_libraries(Sa3Codec PRIVATE sa3_codec sa3_checkpoints)
set_default_target_setting(Sa3Codec)
