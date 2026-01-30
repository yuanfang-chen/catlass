
#include "kernel/padding_single_core_splitk_k_loop_outer_matmul_kernel.h"
void LaunchPaddingSingleCoreSplitkKLoopOuterMatmulKernelHalfLayout11Padding330(aclrtStream& stream, uint64_t fftsAddr,
    uint8_t* dA, uint8_t* dB, uint8_t* dC, uint8_t* dW, uint8_t* dTilingParams, TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr PaddingTag paddingTagA = PaddingTag::PADDING_NZ;
    constexpr PaddingTag paddingTagB = PaddingTag::PADDING_NZ;
    constexpr PaddingTag paddingTagC = PaddingTag::NO_PADDING;
    LaunchPaddingSingleCoreSplitkKLoopOuterMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
        paddingTagA, paddingTagB, paddingTagC>(
        stream, fftsAddr, dA, dB, dC, dW, dTilingParams, tilingParams);
}

size_t PaddingSingleCoreSplitkKLoopOuterMatmulKernelHalfLayout11Padding330GetWorkspaceSize(TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr PaddingTag paddingTagA = PaddingTag::PADDING_NZ;
    constexpr PaddingTag paddingTagB = PaddingTag::PADDING_NZ;
    constexpr PaddingTag paddingTagC = PaddingTag::NO_PADDING;
    return PaddingSingleCoreSplitkKLoopOuterMatmulKernelGetWorkspaceSize<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
        paddingTagA, paddingTagB, paddingTagC>(tilingParams);
}
