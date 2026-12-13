nano_add_executable(SA3SamplerFastTests
        SOURCES
            FastMathTests.cpp
            AnalyticFormulaTests.cpp
        TARGETS sa3_sampler)

nano_add_executable(SA3SamplerMediumVariesWithSeedTests
        SOURCES
            MediumVariesWithSeedTests.cpp
        TARGETS sa3_sampler sa3_checkpoints)
