add_library(sa3_ml STATIC)

target_include_directories(sa3_ml PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(sa3_ml PUBLIC eacp-gpu PRIVATE Miro)

target_sources(sa3_ml PRIVATE
        Tensor/Tensor.cpp
        Tensor/StorageReuse.cpp
        Loader/SafetensorsFile.cpp
        Kernels/Linear.cpp
        Kernels/Norm.cpp
        Kernels/Activation.cpp
        Kernels/RoPE.cpp
        Kernels/Attention.cpp
        Kernels/BandedAttention.cpp
        Kernels/SwiGLU.cpp
        Kernels/TensorOps.cpp)

set_default_target_setting(sa3_ml)
eacp_enable_unity_build(sa3_ml)
add_ide_sources(sa3_ml)
