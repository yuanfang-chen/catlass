/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM1_HPP
#define CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM1_HPP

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
struct MmadAtlasA2SuccessiveMatmulMm1 : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool ENABLE_SHUFFLE_K = ENABLE_SHUFFLE_K_;
};
}  // namespace Catlass::Gemm


namespace Catlass::Gemm::Tile {

template <
    /// Tag indicating architecture
    class ArchTag,
    /// GemmType for A matrix operand
    class AType,
    /// GemmType type for B matrix operand
    class BType,
    /// GemmType type for C matrix operand
    class CType,
    /// GemmType type for Bias operand
    class BiasType = void
>
struct TileCopyMm1 {
    using ElementA = typename AType::Element;
    using ElementB = typename BType::Element;

    using ElementL1A = ElementA;
    using ElementL1B = ElementB;

    using ElementL0A = ElementL1A;
    using ElementL0B = ElementL1B;

    using ElementL0C = typename Gemm::helper::ElementAccumulatorSelector<ElementL0A, ElementL0B>::ElementAccumulator;
    using ElementAccumulator = ElementL0C;

    using LayoutA = typename AType::Layout;
    using LayoutB = typename BType::Layout;

    using LayoutL1A = layout::zN;
    using LayoutL1B = layout::zN;

    using LayoutL0A = layout::zZ; 
    using LayoutL0B = layout::nZ;

    using LayoutL0C = layout::zN;

    // using CopyGmToL1A = Gemm::Tile::CopyGmToL1<ArchTag, AType>;
    using CopyGmToL1B = Gemm::Tile::CopyGmToL1<ArchTag, BType>;

    using CopyL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, typename helper::L1ATypeSelector<AType>::L1AType>;
    using CopyL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, typename helper::L1BTypeSelector<BType>::L1BType>;

    using CopyL0CToGm = Gemm::Tile::CopyL0CToGm<ArchTag, ElementAccumulator, CType>;
};
}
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
    MmadAtlasA2SuccessiveMatmulMm1<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>,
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
    using DispatchPolicy = MmadAtlasA2SuccessiveMatmulMm1<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    // using L1TileShape = L1TileShape_;
    // using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;

    using ElementAccumulator = typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;

    using TileMmad = TileMmad_;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;

    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;

    using LayoutTmpInL1 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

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
    void operator()(AscendC::LocalTensor<ElementA> l1A,
                    AscendC::GlobalTensor<ElementB> gmB,
                    AscendC::GlobalTensor<ElementC> gmC,
                    LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualShape)
    {
        uint32_t mActual = actualShape.m();
        uint32_t nActual = actualShape.n();
        uint32_t kActual = actualShape.k();

        // A L1 -> L0
        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mActual, kActual);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);
        copyL1ToL0A(l0ATensor, l1A, layoutAInL0, layoutA);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);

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

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        copyL0CToGm(gmC, l0CTensor, layoutCTile, layoutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n\n ---- L1 * GM => GM \n");
        AscendC::printf("A: m = %d, k = %d \n", mActual, kActual);
        // AscendC::DumpTensor(gmA, 0, 32);
        AscendC::DumpTensor(l1A, 0, 32);
        AscendC::DumpTensor(l0ATensor, 0, 32);

        AscendC::printf("B: k = %d, n = %d \n", kActual, nActual);
        AscendC::DumpTensor(gmB, 0, 32);
        AscendC::DumpTensor(l1BTensor, 0, 32);
        AscendC::DumpTensor(l0BTensor, 0, 32);

        AscendC::printf("C: m = %d, n = %d \n", mActual, nActual);
        AscendC::DumpTensor(l0CTensor, 0, 32);
        AscendC::DumpTensor(gmC, 0, 32);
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
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;   
};

////////////////////////////////////////////////////////////////////

}  // namespace Catlass::Gemm::Block

#endif  // CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_BLOCK_MM1_HPP
