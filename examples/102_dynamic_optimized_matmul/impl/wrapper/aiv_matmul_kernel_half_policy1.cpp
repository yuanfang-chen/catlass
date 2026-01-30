
#include "kernel/aiv_matmul_kernel.h"
void LaunchAivMatmulKernelHalfPolicy1(aclrtStream& stream, uint64_t fftsAddr,
    uint8_t* dA, uint8_t* dB, uint8_t* dC, uint8_t* dW, uint8_t* dTilingParams, TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::VectorLayout;
    using LayoutB = Catlass::layout::VectorLayout;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr DispatchPolicyTag dispatchPolicyTag = DispatchPolicyTag::MATMUL_AIV_SIMPLE;
    LaunchAivMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, dispatchPolicyTag>(
        stream, fftsAddr, dA, dB, dC, dTilingParams, tilingParams);
}

size_t AivMatmulKernelHalfPolicy1GetWorkspaceSize(TilingParams& tilingParams)
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementA = half;
    using ElementB = half;
    using ElementC = half;
    using LayoutA = Catlass::layout::VectorLayout;
    using LayoutB = Catlass::layout::VectorLayout;
    using LayoutC = Catlass::layout::RowMajor;
    constexpr DispatchPolicyTag dispatchPolicyTag = DispatchPolicyTag::MATMUL_AIV_SIMPLE;
    return AivMatmulKernelGetWorkspaceSize<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, dispatchPolicyTag>(tilingParams);
}
