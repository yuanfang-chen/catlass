#ifndef CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_PRELOAD_HPP
#define CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_PRELOAD_HPP

#include <vector>

#include <acl/acl.h>

#include "catlass/catlass.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/golden/compare/compare.hpp"
#include "catlass/golden/compute/gemm.hpp"
#include "catlass/golden/fill/fill.hpp"
#include "catlass/tensor.hpp"

#include "common/test_bed_base.hpp"

// NPU 侧 kernel：调用 BlockMmad (MmadAtlasA2Preload) 的 operator()，当前只测试单 block 情况
// 为了满足接口要求，这里传入 gmNextBlockA/B 和 actualShapeNext，但 hasNextBlock=false，
// 不会真正走到预取下一 block 的路径。
template <typename BlockMmad>
CATLASS_GLOBAL void test_npu_func_block_mmad_preload(
    __gm__ typename BlockMmad::ElementA *ptrA,
    __gm__ typename BlockMmad::ElementB *ptrB,
    __gm__ typename BlockMmad::ElementC *ptrC
)
{
    using namespace Catlass;
    using ArchTag = typename BlockMmad::ArchTag;
    Arch::Resource<ArchTag> resource;
    BlockMmad blockMmad(resource);

    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer((__gm__ ElementA *)ptrA);
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer((__gm__ ElementB *)ptrB);
    AscendC::GlobalTensor<ElementC> gmC;
    gmC.SetGlobalBuffer((__gm__ ElementC *)ptrC);

    // 单 block 场景：next block 复用同一指针，hasNextBlock=false 保证不会访问 next block
    AscendC::GlobalTensor<ElementA> gmNextA;
    gmNextA.SetGlobalBuffer((__gm__ ElementA *)ptrA);
    AscendC::GlobalTensor<ElementB> gmNextB;
    gmNextB.SetGlobalBuffer((__gm__ ElementB *)ptrB);

    auto layoutA = LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
    auto layoutB = LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
    auto layoutC = LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N);

    GemmCoord actualShape(L1TileShape::ToCoord());
    GemmCoord actualShapeNext(0, 0, 0);

    bool isFirstBlock = true;
    bool hasNextBlock = false;

    AscendC::PipeBarrier<PIPE_ALL>();
    blockMmad(
        gmA, layoutA, gmB, layoutB, gmC, layoutC, gmNextA, gmNextB, actualShape, actualShapeNext, isFirstBlock,
        hasNextBlock
    );
    AscendC::PipeBarrier<PIPE_ALL>();
}

// NPU 侧 kernel：连续计算两个 block（沿 M 方向堆叠）以触发跨 block 预取路径。
//
// 关键点：
// - 使用同一个 BlockMmad 对象连续调用两次 operator()，让第一次在 k loop 结束时
//   将下一 block 的首个 tile 预取到 L1，第二次以 isFirstBlock=false 直接消费该预取数据。
// - 为简化，只测试 N 方向 1 个 block，M 方向 2 个 block，K 方向 1 个 tile。
template <typename BlockMmad>
CATLASS_GLOBAL void test_npu_func_block_mmad_preload_two_blocks_m(
    __gm__ typename BlockMmad::ElementA *ptrA,
    __gm__ typename BlockMmad::ElementB *ptrB,
    __gm__ typename BlockMmad::ElementC *ptrC
)
{
    using namespace Catlass;
    using ArchTag = typename BlockMmad::ArchTag;
    Arch::Resource<ArchTag> resource;
    BlockMmad blockMmad(resource);

    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    constexpr uint32_t M0 = L1TileShape::M;
    constexpr uint32_t N0 = L1TileShape::N;
    constexpr uint32_t K0 = L1TileShape::K;

    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer((__gm__ ElementB *)ptrB);
    auto layoutB = LayoutB::template MakeLayout<ElementB>(K0, N0);

    // block0 视图
    AscendC::GlobalTensor<ElementA> gmA0;
    gmA0.SetGlobalBuffer((__gm__ ElementA *)ptrA);
    AscendC::GlobalTensor<ElementC> gmC0;
    gmC0.SetGlobalBuffer((__gm__ ElementC *)ptrC);
    auto layoutA0 = LayoutA::template MakeLayout<ElementA>(M0, K0);
    auto layoutC0 = LayoutC::template MakeLayout<ElementC>(M0, N0);

    // block1 视图（沿 M 偏移一块）
    AscendC::GlobalTensor<ElementA> gmA1;
    gmA1.SetGlobalBuffer((__gm__ ElementA *)(ptrA + static_cast<size_t>(M0) * K0));
    AscendC::GlobalTensor<ElementC> gmC1;
    gmC1.SetGlobalBuffer((__gm__ ElementC *)(ptrC + static_cast<size_t>(M0) * N0));
    auto layoutA1 = layoutA0;
    auto layoutC1 = layoutC0;

    GemmCoord actualShape(M0, N0, K0);
    GemmCoord actualShapeNext(M0, N0, K0);

    // 第一次：hasNextBlock=true，触发预取下一 block 首 tile
    AscendC::PipeBarrier<PIPE_ALL>();
    blockMmad(
        gmA0, layoutA0, gmB, layoutB, gmC0, layoutC0, gmA1, gmB, actualShape, actualShapeNext,
        /*isFirstBlock*/ true,
        /*hasNextBlock*/ true
    );

    // 第二次：isFirstBlock=false，直接消费预取的数据
    blockMmad(
        gmA1, layoutA1, gmB, layoutB, gmC1, layoutC1, gmA1, gmB, actualShape, GemmCoord(0, 0, 0),
        /*isFirstBlock*/ false,
        /*hasNextBlock*/ false
    );
    AscendC::PipeBarrier<PIPE_ALL>();
}

namespace Catlass::test {

// Host 侧 TestBed：与 pingpong 版本类似，但调用 preload 版本的 kernel
// 当前仅覆盖单 block，主目的是验证接口正确、数值与 golden matmul 一致。
template <typename BlockMmad_>
struct TestBedBlockMmadPreload : TestBedBase {
    using BlockMmad = BlockMmad_;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    HostTensor<ElementA, LayoutA> A{LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K)};
    HostTensor<ElementB, LayoutB> B{LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N)};
    HostTensor<ElementC, LayoutC> C{LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N)};
    HostTensor<ElementC, LayoutC> GoldenC{LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N)};

    bool run(const golden::fill::FillType fillType = golden::fill::FillType::RANDOM_UNIFORM)
    {
        LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
        LayoutC layoutC = LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N);

        switch (fillType) {
        case golden::fill::FillType::ZEROS:
            golden::fill::Zeros(A);
            golden::fill::Zeros(B);
            break;
        case golden::fill::FillType::ONES:
            golden::fill::Ones(A);
            golden::fill::Ones(B);
            break;
        case golden::fill::FillType::RANDOM_UNIFORM:
            golden::fill::Uniform(A, -5, 5);
            golden::fill::Uniform(B, -5, 5);
            break;
        default:
            break;
        }

        golden::fill::Fill(C, 0);
        golden::fill::Fill(GoldenC, 0);

        PRINT_DATA(A.hostPtr, 10);
        PRINT_DATA(B.hostPtr, 10);

        A.syncToDevice();
        B.syncToDevice();
        C.syncToDevice();

        test_npu_func_block_mmad_preload<BlockMmad><<<1, nullptr, stream>>>(A.devicePtr, B.devicePtr, C.devicePtr);
        aclrtSynchronizeStream(stream);
        C.syncToHost();

        GemmCoord problemShape(L1TileShape::ToCoord());
        golden::compute::Matmul(problemShape, A, B, GoldenC);

        PRINT_DATA_WITH_EXPECT(C.hostPtr, GoldenC.hostPtr, 10);
        return golden::compare::Compare(C, GoldenC);
    }
};

// Host 侧 TestBed：两块（M 方向）连续计算，验证 preload 跨 block 预取路径与 golden 一致。
template <typename BlockMmad_>
struct TestBedBlockMmadPreloadTwoBlocksM : TestBedBase {
    using BlockMmad = BlockMmad_;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    static constexpr uint32_t M = L1TileShape::M * 2;
    static constexpr uint32_t N = L1TileShape::N;
    static constexpr uint32_t K = L1TileShape::K;

    HostTensor<ElementA, LayoutA> A{LayoutA::template MakeLayout<ElementA>(M, K)};
    HostTensor<ElementB, LayoutB> B{LayoutB::template MakeLayout<ElementB>(K, N)};
    HostTensor<ElementC, LayoutC> C{LayoutC::template MakeLayout<ElementC>(M, N)};
    HostTensor<ElementC, LayoutC> GoldenC{LayoutC::template MakeLayout<ElementC>(M, N)};

    bool run(const golden::fill::FillType fillType = golden::fill::FillType::RANDOM_UNIFORM)
    {
        switch (fillType) {
        case golden::fill::FillType::ZEROS:
            golden::fill::Zeros(A);
            golden::fill::Zeros(B);
            break;
        case golden::fill::FillType::ONES:
            golden::fill::Ones(A);
            golden::fill::Ones(B);
            break;
        case golden::fill::FillType::RANDOM_UNIFORM:
            golden::fill::Uniform(A, -5, 5);
            golden::fill::Uniform(B, -5, 5);
            break;
        default:
            break;
        }

        golden::fill::Fill(C, 0);
        golden::fill::Fill(GoldenC, 0);

        PRINT_DATA(A.hostPtr, 10);
        PRINT_DATA(B.hostPtr, 10);

        A.syncToDevice();
        B.syncToDevice();
        C.syncToDevice();

        test_npu_func_block_mmad_preload_two_blocks_m<BlockMmad>
            <<<1, nullptr, stream>>>(A.devicePtr, B.devicePtr, C.devicePtr);
        aclrtSynchronizeStream(stream);
        C.syncToHost();

        GemmCoord problemShape(M, N, K);
        golden::compute::Matmul(problemShape, A, B, GoldenC);

        PRINT_DATA_WITH_EXPECT(C.hostPtr, GoldenC.hostPtr, 10);
        return golden::compare::Compare(C, GoldenC);
    }
};

} // namespace Catlass::test

#endif // CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_PRELOAD_HPP
