include(CPM)

set(SA3_CHOC_SHA a08bfd84494921700703a8433b9d1a304edfafd2)

CPMAddPackage(
        NAME choc
        VERSION ${SA3_CHOC_SHA}
        URL https://github.com/Tracktion/choc/archive/${SA3_CHOC_SHA}.tar.gz
        URL_HASH SHA256=9e5fec006eacee8ec6d7b066d6d262d3fb6933d4914679713c82faad4698a717
        DOWNLOAD_ONLY YES)

if (NOT TARGET choc)
    add_library(choc INTERFACE)
    target_include_directories(choc SYSTEM INTERFACE ${choc_SOURCE_DIR})
    target_compile_features(choc INTERFACE cxx_std_17)
endif ()
