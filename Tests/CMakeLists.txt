set(CMAKE_FOLDER Tests)

find_package(NanoTest REQUIRED)

include_directories(${PROJECT_SOURCE_DIR})

add_subdirectory(ML)
add_subdirectory(Loader)
add_subdirectory(TextEncoder)
add_subdirectory(Codec)
add_subdirectory(DiT)
add_subdirectory(Sampler)
add_subdirectory(Pipeline)
add_subdirectory(Http)

# Every kernel the app builds, emitted in all three dialects and compared with
# the text under ShaderGolden/. Device-free, so it runs on every lane that builds the app.
nano_add_executable(SA3ShaderGoldenTests
        SOURCES
            ShaderGoldenTests.cpp
        TARGETS sa3_codec sa3_dit sa3_sampler sa3_text_encoder)

# ShaderGolden.h is this repo's; CodegenCommon.h under it is still eacp's.
target_include_directories(SA3ShaderGoldenTests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${eacp_SOURCE_DIR}/Tests/GPU)

target_compile_definitions(SA3ShaderGoldenTests PRIVATE
        SA3_SHADER_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/ShaderGolden")

if (TARGET eacp-spirv)
    target_link_libraries(SA3ShaderGoldenTests PRIVATE eacp-spirv)
    target_compile_definitions(SA3ShaderGoldenTests PRIVATE EACP_HAS_SPIRV=1)
endif ()
