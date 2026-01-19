/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM0_HPP
#define CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM0_HPP

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "catlass/gemm/tile/copy_l0c_to_l1.hpp"


namespace Catlass::Gemm {

// Block Mmad Policies
template <bool ENABLE_UNIT_FLAG_ = false, bool ENABLE_SHUFFLE_K_ = false>
struct MmadAtlasA2SuccessiveMatmulMm0 : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool ENABLE_SHUFFLE_K = ENABLE_SHUFFLE_K_;
};
}  // namespace Catlass::Gemm


////////////////////////////////////////////////////////////////////

namespace Catlass::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <
    bool PAGED_CACHE_FLAG_,
    bool ENABLE_UNIT_FLAG_,
    class L1TileShape_,
    class L0TileShape_,
    class AType_,
    class BType_,
    class CType_,
    class BiasType_,
    class TileCopy_,
    class TileMmad_>
struct BlockMmad<
    MmadAtlasA2SuccessiveMatmulMm0<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>,
    L1TileShape_,
    L0TileShape_,
    AType_,
    BType_,
    CType_,
    BiasType_,
    TileCopy_,
    TileMmad_> {
public:

    // Type Aliases
    using DispatchPolicy = MmadAtlasA2SuccessiveMatmulMm0<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;

    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;

    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;

    using CopyL0CToL1 = Gemm::Tile::CopyL0CToL1<ArchTag, ElementAccumulator, CType_>;

    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static_assert(std::is_same_v<LayoutC, layout::zN>, "LayoutC only support zN yet!");

    CATLASS_DEVICE
    BlockMmad(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart = 0)
    {
        // Allocate L1 memory space
        l1ATensor = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart);
        l1BTensor = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + 64 * 1024);
        l0ATensor = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
        l0BTensor = resource.l0BBuf.template GetBufferByByte<ElementB>(0);
        l0CTensor = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0);
    }

    CATLASS_DEVICE
    ~BlockMmad() {}

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> gmA,
                    AscendC::GlobalTensor<ElementB> gmB,
                    AscendC::LocalTensor<ElementC> l1C,
                    LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualShape)
    {
        uint32_t mActual = actualShape.m();
        uint32_t nActual = actualShape.n();
        uint32_t kActual = actualShape.k();

        // A GM -> L1
        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mActual, kActual);
        auto layoutATile = layoutA.GetTileLayout(MakeCoord(mActual, kActual));

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        copyGmToL1A(l1ATensor, gmA, layoutAInL1, layoutATile);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);

        // A L1 -> L0
        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mActual, kActual);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
        copyL1ToL0A(l0ATensor, l1ATensor, layoutAInL0, layoutAInL1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);

        // B GM -> L1
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
        auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
        copyGmToL1B(l1BTensor, gmB, layoutBInL1, layoutBTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);

        // B L1 -> L0
        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kActual, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);
        copyL1ToL0B(l0BTensor, l1BTensor, layoutBInL0, layoutBInL1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);

        // TileMmad
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        bool initMmad = 1;
        tileMmad(l0CTensor,
            l0ATensor,
            l0BTensor,
            mActual,
            nActual,
            kActual,
            initMmad);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);         
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);

        // L0C -> gm
        LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mActual, nActual));
        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mActual, nActual));

        #if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n\n ---- GM * GM => L1 \n");
        AscendC::printf("m = %d, n = %d, k = %d \n", mActual, nActual, kActual);
        AscendC::printf("layoutCTile shape %d, %d, %d, %d \n", layoutCTile.shape(0), layoutCTile.shape(1),layoutCTile.shape(2),layoutCTile.shape(3));
        #endif 

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        copyL0CToL1(l1C, l0CTensor, layoutCTile, layoutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n\n ---- GM * GM => L1 \n");
        AscendC::printf("A: m = %d, k = %d \n", mActual, kActual);
        AscendC::DumpTensor(gmA, 0, 32);
        AscendC::DumpTensor(l1ATensor, 0, 32);
        AscendC::DumpTensor(l0ATensor, 0, 32);

        AscendC::printf("B: k = %d, n = %d \n", kActual, nActual);
        AscendC::DumpTensor(gmB, 0, 32);
        AscendC::DumpTensor(l1BTensor, 0, 32);
        AscendC::DumpTensor(l0BTensor, 0, 32);

        AscendC::printf("C: m = %d, n = %d \n", mActual, nActual);
        AscendC::DumpTensor(l0CTensor, 0, 32);
        AscendC::DumpTensor(l1C, 0, 32);
#endif
    }

protected:
    /// Data members
    AscendC::LocalTensor<ElementA> l1ATensor;
    AscendC::LocalTensor<ElementB> l1BTensor;
    AscendC::LocalTensor<ElementA> l0ATensor;
    AscendC::LocalTensor<ElementB> l0BTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensor;

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToL1 copyL0CToL1;
};

////////////////////////////////////////////////////////////////////

}  // namespace Catlass::Gemm::Block

#endif  // CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM0_HPP
