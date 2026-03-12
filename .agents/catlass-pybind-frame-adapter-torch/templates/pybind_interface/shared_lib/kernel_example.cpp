/**
 * 示例：matmul_add kernel（D = A×B + X）
 * 实际位置：examples/shared_lib/src/kernels/matmul_add.cpp
 * 从 03_matmul_add example 抽核心，使用 MatmulEpilogue + TileElemWiseAdd，与 example 的 Block/Kernel/Tiling 一致。
 */
namespace CatlassKernel {
using namespace Catlass;

template <bool M_GT_N>
void MatmulAddImpl(const uint32_t blockNum, aclrtStream stream, const KernelInfo &kernelInfo) {
    GemmCoord problemShape{kernelInfo.m, kernelInfo.n, kernelInfo.k};
    uint8_t *deviceA = kernelInfo.inputAddr.at(0);
    uint8_t *deviceB = kernelInfo.inputAddr.at(1);
    uint8_t *deviceD = kernelInfo.outputAddr.at(0);  // 调用前 wrapper 已将 add 拷入此缓冲

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    // 与 03_matmul_add 一致的 Arch / BlockMmad / BlockEpilogue / BlockScheduler
    using ArchTag = Arch::AtlasA2;
    using MmadDispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1TileShape = GemmShape<128, 256, 256>;
    using L0TileShape = GemmShape<128, 256, 64>;
    // ... AType, BType, CType, BlockMmad, TileElemWiseEpilogue, BlockEpilogue 等定义 ...

    using BlockScheduler = std::conditional_t<M_GT_N,
        Gemm::Block::GemmIdentityBlockSwizzle<3, 0>,
        Gemm::Block::GemmIdentityBlockSwizzle<3, 1>>;
    using MatmulKernel = Gemm::Kernel::MatmulEpilogue<BlockMmad, BlockEpilogue, BlockScheduler>;
    using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{problemShape, sizeof(half), deviceA, deviceB, deviceD};
    MatmulAdapter matmulOp;
    RunAdapter<MatmulAdapter>(matmulOp, arguments, stream, blockNum, fftsAddr);
}

void MatmulAdd(const uint32_t blockNum, aclrtStream stream, const KernelInfo &kernelInfo) {
    if (kernelInfo.inputDataType == ACL_FLOAT16 && kernelInfo.outputDataType == ACL_FLOAT16
        && !kernelInfo.transA && !kernelInfo.transB
        && kernelInfo.inputAddr.size() >= 2 && kernelInfo.outputAddr.size() >= 1) {
        if (kernelInfo.m > kernelInfo.n)
            MatmulAddImpl<true>(blockNum, stream, kernelInfo);
        else
            MatmulAddImpl<false>(blockNum, stream, kernelInfo);
    }
}
} // namespace CatlassKernel
