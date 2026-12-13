cmake_minimum_required(VERSION 3.31)

if (APPLE)
    project(StableAudio3 VERSION 0.1.0 LANGUAGES C CXX OBJCXX)
else ()
    project(StableAudio3 VERSION 0.1.0 LANGUAGES C CXX)
endif ()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/CMake")

option(SA3_ENABLE_APPS "Build the Apps/ tree" ${PROJECT_IS_TOP_LEVEL})
option(SA3_ENABLE_TESTS "Build the Tests/ tree" ${PROJECT_IS_TOP_LEVEL})

find_package(Miro REQUIRED)
find_package(TamberTokenizers REQUIRED)
find_package(choc REQUIRED)
find_package(eacp REQUIRED)
eacp_default_setup()

# eacp_setup_apple takes the bundle templates from the calling project's CMake/
# directory, which here has none; they are eacp's.
if (IOS)
    set(EACP_IOS_PLIST "${eacp_SOURCE_DIR}/CMake/iOSBundleInfo.plist.in"
            CACHE INTERNAL "eacp iOS bundle Info.plist template")
endif ()

add_subdirectory(Lib)

if (SA3_ENABLE_APPS)
    add_subdirectory(Apps)
endif ()

if (SA3_ENABLE_TESTS AND NOT IOS)
    enable_testing()
    add_subdirectory(Tests)
endif ()
