include(CPM)

# StableAudio3 reads JSON and loads checkpoints through Miro itself, so it pins
# Miro here. eacp asks for Miro too and gets this revision.
CPMAddPackage(
        NAME Miro
        GITHUB_REPOSITORY eyalamirmusic/Miro
        GIT_TAG 47dc6d5d34d1fc08a70e3bab7683d415e6f3fd77
)
