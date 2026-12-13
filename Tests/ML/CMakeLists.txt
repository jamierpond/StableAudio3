nano_add_executable(SA3MLTests
        TEST_PREFIX "SA3ML/"
        SOURCES
            ActivationTests.cpp
            AttentionTests.cpp
            BandedAttentionTests.cpp
            LinearTests.cpp
            NormTests.cpp
            RoPETests.cpp
            SafetensorsFileTests.cpp
            SegmentedAttentionTests.cpp
            StorageReuseTests.cpp
            SwiGLUTests.cpp
            TensorOpsTests.cpp
            TensorTests.cpp
        TARGETS sa3_ml)
