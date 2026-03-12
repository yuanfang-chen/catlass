#ifndef CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP
#define CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP

#include <vector>

#include <acl/acl.h>

#include "catlass/catlass.hpp"
#include "catlass/gemm_coord.hpp"

#include "golden/compare/compare.hpp"
#include "golden/compute/gemm.hpp"
#include "golden/fill/fill.hpp"

namespace Catlass {

template <typename BlockMmad>
CATLASS_GLOBAL void test_npu_func_block_mmad(
    __gm__ typename BlockMmad::ElementA *ptrA,
    __gm__ typename BlockMmad::ElementB *ptrB,
    __gm__ typename BlockMmad::ElementBias *ptrBias,
    __gm__ typename BlockMmad::ElementC *ptrC
)
{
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

template <typename Element_, typename Layout_>
struct HostTensor {
    using Layout = Layout_;
    using Element = Element_;

    Element *hostPtr{nullptr};
    Element *devicePtr{nullptr};
    Layout layout;

    explicit HostTensor(Layout layout)
    {
        this->layout = layout;
        aclrtMallocHost(reinterpret_cast<void **>(&hostPtr), this->layout.Capacity() * sizeof(Element));
    }

    ~HostTensor()
    {
        if (devicePtr != nullptr) {
            aclrtFree(devicePtr);
            devicePtr = nullptr;
        }
    }

    HostTensor(HostTensor const &) = delete;
    HostTensor &operator=(HostTensor const &) = delete;

    aclError syncToDevice()
    {
        size_t bytes = layout.Capacity() * sizeof(Element);
        if (devicePtr == nullptr) {
            aclrtMalloc(reinterpret_cast<void **>(&devicePtr), bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        return aclrtMemcpy(devicePtr, bytes, hostPtr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    aclError syncToHost()
    {
        size_t bytes = layout.Capacity() * sizeof(Element);
        return aclrtMemcpy(hostPtr, bytes, devicePtr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }
};

template <typename BlockMmad_>
struct TestBed {

    using BlockMmad = BlockMmad_;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;

    // BlockMmad 可能有 LayoutBias，也可能没有：
    template <typename T, typename = void>
    struct HasLayoutBias : std::false_type {};
    template <typename T>
    struct HasLayoutBias<T, std::void_t<typename T::LayoutBias>> : std::true_type {};

    using HasLayoutBiasT = HasLayoutBias<BlockMmad>;
    using LayoutBias = std::conditional_t<HasLayoutBiasT::value, typename BlockMmad::LayoutBias, void>;
    using ElementBias = std::conditional_t<HasLayoutBiasT::value, typename BlockMmad::ElementBias, void>;

    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    aclrtStream stream{nullptr};

    TestBed()
    {
        aclrtCreateStream(&stream);
    }

    ~TestBed()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
    }

    TestBed(TestBed const &) = delete;
    TestBed &operator=(TestBed const &) = delete;

    bool run()
    {

        LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(L1TileShape::M, L1TileShape::K);
        LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(L1TileShape::K, L1TileShape::N);
        LayoutC layoutC = LayoutC::template MakeLayout<ElementC>(L1TileShape::M, L1TileShape::N);
        LayoutBias layoutBias = [] {
            if constexpr (HasLayoutBiasT::value) {
                return layout::VectorLayout(L1TileShape::N);
            } else {
                return LayoutBias{};
            }
        }();
        HostTensor<ElementA, LayoutA> A(layoutA);
        HostTensor<ElementB, LayoutB> B(layoutB);
        HostTensor<ElementBias, LayoutBias> Bias(layoutBias);
        HostTensor<ElementC, LayoutC> C(layoutC);
        HostTensor<ElementC, LayoutC> GoldenC(layoutC);

        golden::fill::Uniform<ElementA>(A.hostPtr, A.layout.Capacity(), -5, 5);
        golden::fill::Uniform<ElementB>(B.hostPtr, B.layout.Capacity(), -5, 5);
        golden::fill::Uniform<ElementBias>(
            Bias.hostPtr, L1TileShape::N, HasLayoutBiasT::value ? -5 : 0, HasLayoutBiasT::value ? 5 : 0
        );

        golden::fill::Fill<ElementC>(C.hostPtr, C.layout.Capacity(), 0);
        golden::fill::Fill<ElementC>(GoldenC.hostPtr, GoldenC.layout.Capacity(), 0);

        PRINT_DATA(A.hostPtr, 10);
        PRINT_DATA(B.hostPtr, 10);
        PRINT_DATA(Bias.hostPtr, 10);

        A.syncToDevice();
        B.syncToDevice();
        if constexpr (HasLayoutBiasT::value) {
            Bias.syncToDevice();
        }
        C.syncToDevice();

        GemmCoord problemShape(L1TileShape::ToCoord());
        test_npu_func_block_mmad<BlockMmad_>
            <<<20, nullptr, stream>>>(A.devicePtr, B.devicePtr, Bias.devicePtr, C.devicePtr);
        aclrtSynchronizeStream(stream);
        C.syncToHost();
        if constexpr (HasLayoutBiasT::value) {
            golden::compute::MatmulBias(
                problemShape, A.hostPtr, layoutA, B.hostPtr, layoutB, GoldenC.hostPtr, layoutC, Bias.hostPtr
            );
        } else {
            golden::compute::Matmul(problemShape, A.hostPtr, layoutA, B.hostPtr, layoutB, C.hostPtr, layoutC);
        }
        PRINT_DATA_WITH_EXPECT(C.hostPtr, GoldenC.hostPtr, 10);
        return golden::compare::Compare(C.hostPtr, GoldenC.hostPtr, L1TileShape::M * L1TileShape::N);
    }
};

} // namespace Catlass

#endif // CATLASS_UNITTEST_GEMM_BLOCK_TEST_BED_HPP
