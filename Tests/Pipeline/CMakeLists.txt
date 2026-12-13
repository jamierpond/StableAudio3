nano_add_executable(SA3PipelineBatcherTests
        TEST_PREFIX "SA3Pipeline/"
        SOURCES
            BatcherTests.cpp
        TARGETS sa3_pipeline)

nano_add_executable(SA3PipelineBatchGoldenTests
        TEST_PREFIX "SA3Pipeline/"
        SOURCES
            BatchGoldenTests.cpp
        TARGETS sa3_pipeline)
