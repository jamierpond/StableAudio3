set(CMAKE_FOLDER Apps)

if (IOS)
    add_subdirectory(Sa3iOS)
    return()
endif ()

add_subdirectory(Sa3Cli)
add_subdirectory(Sa3Codec)
add_subdirectory(Sa3Http)
