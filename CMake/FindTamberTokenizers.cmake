include(CPM)

# Tamber-Inc/tokenizers asks for Miro at main; find_package(Miro) runs first, so
# StableAudio3's pinned Miro is the one it gets.
CPMAddPackage(
        NAME TamberTokenizers
        GITHUB_REPOSITORY Tamber-Inc/tokenizers
        GIT_TAG c25bbdcd68ccaaf78af84b4bf09df9f34ec0d0d6
        OPTIONS
        "GPT2_TOKENIZER_BUILD_APPS OFF"
        "GPT2_TOKENIZER_BUILD_TESTS OFF"
)
