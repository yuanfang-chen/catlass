
#include "kernel/single_core_splitk_for_small_k_matmul_kernel.h"
void LaunchSingleCoreSplitkForSmallKMatmulKernelHalfLayout10(aclrtStream& stream, uint64_t fftsAddr,
    uint8_t* dA, uint8_t* dB, uint8_t* dC, uint8_t* dW, uint8_t* dTilingParams, TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::RowMajor;
    using LayoutC = Catlass::layout::RowMajor;
    LaunchSingleCoreSplitkForSmallKMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC>(
        stream, fftsAddr, dA, dB, dC, dTilingParams, tilingParams);
}

size_t SingleCoreSplitkForSmallKMatmulKernelHalfLayout10GetWorkspaceSize(TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::ColumnMajor;
    using LayoutB = Catlass::layout::RowMajor;
    using LayoutC = Catlass::layout::RowMajor;
    return SingleCoreSplitkForSmallKMatmulKernelGetWorkspaceSize<
        ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC>(tilingParams);
}
