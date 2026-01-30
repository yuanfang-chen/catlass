
#include "kernel/padding_multi_core_splitk_matmul_kernel.h"
void LaunchPaddingMultiCoreSplitkMatmulKernelHalfLayout11Padding03(aclrtStream& stream, uint64_t fftsAddr,
    uint8_t* dA, uint8_t* dB, uint8_t* dC, uint8_t* dW, uint8_t* dTilingParams, TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr PaddingTag paddingTagA = PaddingTag::NO_PADDING;
    constexpr PaddingTag paddingTagB = PaddingTag::PADDING_NZ;
    LaunchPaddingMultiCoreSplitkMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
        paddingTagA, paddingTagB>(
        stream, fftsAddr, dA, dB, dC, dW, dTilingParams, tilingParams);
}

size_t PaddingMultiCoreSplitkMatmulKernelHalfLayout11Padding03GetWorkspaceSize(TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr PaddingTag paddingTagA = PaddingTag::NO_PADDING;
    constexpr PaddingTag paddingTagB = PaddingTag::PADDING_NZ;
    return PaddingMultiCoreSplitkMatmulKernelGetWorkspaceSize<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, 
        LayoutC, paddingTagA, paddingTagB>(tilingParams);
}
