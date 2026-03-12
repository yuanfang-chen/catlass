#ifndef CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP
#define CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP

#include <vector>

#include <acl/acl.h>

#include "catlass/catlass.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/golden/compare/compare.hpp"
#include "catlass/golden/compute/gemm.hpp"
#include "catlass/golden/fill/fill.hpp"
#include "catlass/tensor.hpp"

#include "common/test_bed_base.hpp"

template <typename BlockMmad>
CATLASS_GLOBAL void test_npu_func_block_mmad(
    __gm__ typename BlockMmad::ElementA *ptrA,
    __gm__ typename BlockMmad::ElementB *ptrB,
    __gm__ typename BlockMmad::ElementC *ptrC
)
{
    using namespace Catlass;
    Arch::Resource<Arch::AtlasA2> resource;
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
    AscendC::PipeBarrier<PIPE_ALL>();
    blockMmad(
        gmA, LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K), gmB,
        LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N), gmC,
        LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N), L1TileShape::ToCoord()
    );
    AscendC::PipeBarrier<PIPE_ALL>();
}
template <typename BlockMmad>
CATLASS_GLOBAL void test_npu_func_block_mmad_with_bias(
    __gm__ typename BlockMmad::ElementA *ptrA,
    __gm__ typename BlockMmad::ElementB *ptrB,
    __gm__ typename BlockMmad::ElementBias *ptrBias,
    __gm__ typename BlockMmad::ElementC *ptrC
)
{
    using namespace Catlass;
    Arch::Resource<Arch::AtlasA2> resource;
    BlockMmad blockMmad(resource);
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementBias = typename BlockMmad::ElementBias;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer((__gm__ ElementA *)ptrA);
    AscendC::GlobalTensor<ElementB> gmB;
    gmB.SetGlobalBuffer((__gm__ ElementB *)ptrB);
    AscendC::GlobalTensor<ElementBias> gmBias;
    gmBias.SetGlobalBuffer((__gm__ ElementBias *)ptrBias);
    AscendC::GlobalTensor<ElementC> gmC;
    gmC.SetGlobalBuffer((__gm__ ElementC *)ptrC);
    AscendC::PipeBarrier<PIPE_ALL>();

    blockMmad(
        gmA, LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K), gmB,
        LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N), gmC,
        LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N), gmBias, L1TileShape::ToCoord()
    );
    AscendC::PipeBarrier<PIPE_ALL>();
}
namespace Catlass::test {
template <typename BlockMmad_>
struct TestBedBlockMmad : TestBedBase {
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

        test_npu_func_block_mmad<BlockMmad_><<<1, nullptr, stream>>>(A.devicePtr, B.devicePtr, C.devicePtr);
        aclrtSynchronizeStream(stream);
        C.syncToHost();

        GemmCoord problemShape(L1TileShape::ToCoord());
        golden::compute::Matmul(problemShape, A, B, GoldenC);

        PRINT_DATA_WITH_EXPECT(C.hostPtr, GoldenC.hostPtr, 10);
        return golden::compare::Compare(C, GoldenC);
    }
};

template <typename BlockMmad_>
struct TestBedBlockMmadWithBias : TestBedBase {
    using BlockMmad = BlockMmad_;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using LayoutBias = typename BlockMmad::LayoutBias;
    using ElementBias = typename BlockMmad::ElementBias;

    HostTensor<ElementA, LayoutA> A{LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K)};
    HostTensor<ElementB, LayoutB> B{LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N)};
    HostTensor<ElementC, LayoutC> C{LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N)};
    HostTensor<ElementC, LayoutC> GoldenC{LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N)};
    HostTensor<ElementBias, LayoutBias> Bias{LayoutBias::template MakeLayout<ElementBias>(L1TileShape::N)};

    bool run(const golden::fill::FillType fillType = golden::fill::FillType::RANDOM_UNIFORM)
    {
        switch (fillType) {
        case golden::fill::FillType::ZEROS:
            golden::fill::Zeros(A);
            golden::fill::Zeros(B);
            golden::fill::Zeros(Bias);
            break;
        case golden::fill::FillType::ONES:
            golden::fill::Ones(A);
            golden::fill::Ones(B);
            golden::fill::Ones(Bias);
            break;
        case golden::fill::FillType::RANDOM_UNIFORM:
            golden::fill::Uniform(A, -5, 5);
            golden::fill::Uniform(B, -5, 5);
            golden::fill::Uniform(Bias, -5, 5);
            break;
        default:
            break;
        }

        golden::fill::Fill(C, 0);
        golden::fill::Fill(GoldenC, 0);

        PRINT_DATA(A.hostPtr, 10);
        PRINT_DATA(B.hostPtr, 10);
        PRINT_DATA(Bias.hostPtr, 10);

        A.syncToDevice();
        B.syncToDevice();
        Bias.syncToDevice();
        C.syncToDevice();

        test_npu_func_block_mmad_with_bias<BlockMmad_>
            <<<1, nullptr, stream>>>(A.devicePtr, B.devicePtr, Bias.devicePtr, C.devicePtr);
        aclrtSynchronizeStream(stream);
        C.syncToHost();

        GemmCoord problemShape(L1TileShape::ToCoord());
        golden::compute::MatmulBias(problemShape, A, B, GoldenC, Bias);

        PRINT_DATA_WITH_EXPECT(C.hostPtr, GoldenC.hostPtr, 10);
        return golden::compare::Compare(C, GoldenC);
    }
};
} // namespace Catlass::test

#endif // CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP
