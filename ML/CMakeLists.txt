add_library(eacp-sa3-ml STATIC)

target_include_directories(eacp-sa3-ml PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)

target_link_libraries(eacp-sa3-ml PUBLIC eacp-gpu PRIVATE Miro)

target_sources(eacp-sa3-ml PRIVATE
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

set_default_target_setting(eacp-sa3-ml)
eacp_enable_unity_build(eacp-sa3-ml)
add_ide_sources(eacp-sa3-ml)
