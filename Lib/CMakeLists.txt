set(CMAKE_FOLDER Lib)

add_subdirectory(sa3_ml)
add_subdirectory(sa3_loader)
add_subdirectory(sa3_checkpoints)
add_subdirectory(sa3_text_encoder)
add_subdirectory(sa3_codec)
add_subdirectory(sa3_dit)
add_subdirectory(sa3_sampler)
add_subdirectory(sa3_pipeline)

if (NOT IOS)
    add_subdirectory(sa3_http)
endif ()
