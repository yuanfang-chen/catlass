
#include "kernel/local_padding_c_padding_common_matmul_kernel.h"
void LaunchLocalPaddingCPaddingCommonMatmulKernelHalfLayout11Padding000(aclrtStream& stream, uint64_t fftsAddr,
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
    constexpr PaddingTag paddingTagB = PaddingTag::NO_PADDING;
    constexpr PaddingTag paddingTagC = PaddingTag::NO_PADDING;
    LaunchLocalPaddingCPaddingCommonMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
        paddingTagA, paddingTagB, paddingTagC>(
        stream, fftsAddr, dA, dB, dC, dW, dTilingParams, tilingParams);
}

size_t LocalPaddingCPaddingCommonMatmulKernelHalfLayout11Padding000GetWorkspaceSize(TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr PaddingTag paddingTagA = PaddingTag::NO_PADDING;
    constexpr PaddingTag paddingTagB = PaddingTag::NO_PADDING;
    constexpr PaddingTag paddingTagC = PaddingTag::NO_PADDING;
    return LocalPaddingCPaddingCommonMatmulKernelGetWorkspaceSize<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC,
        paddingTagA, paddingTagB, paddingTagC>(tilingParams);
}
