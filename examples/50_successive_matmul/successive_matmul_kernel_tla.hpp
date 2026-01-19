/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_2_HPP
#define CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_2_HPP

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

using namespace Catlass;

namespace Catlass::Gemm::Block {

template <
    class DispatchPolicy,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType
>
struct BlockSuccMmad {
    static_assert(DEPENDENT_FALSE<DispatchPolicy>, "BlockSuccMmad is not implemented for this DispatchPolicy");
};

}

namespace Catlass::Gemm {
// Block Mmad Policies
template <bool ENABLE_UNIT_FLAG_ = false, bool ENABLE_SHUFFLE_K_ = false, bool IsBc = false, bool IsTla = false>
struct MmadAtlasA2SuccMatmul : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool ENABLE_SHUFFLE_K = ENABLE_SHUFFLE_K_;
    static constexpr bool IsBc_ = IsBc;
    static constexpr bool IsTla_ = IsTla;
};
}  // namespace Catlass::Gemm


////////////////////////////////////////////////////////////////////

namespace Catlass::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <
    bool PAGED_CACHE_FLAG_,
    bool ENABLE_UNIT_FLAG_,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType>
struct BlockSuccMmad<
    MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, IsBc_, IsTla_>,
    AType,
    BType,
    CType,
    BiasType,
    OType> {
public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using Mm0_L1TileShape = GemmShape<128, 128, 128>;
    using Mm0_L0TileShape = GemmShape<128, 128, 128>;

    using ElementA = typename AType::Element;
    using LayoutA = typename AType::Layout;

    using ElementB = typename BType::Element;
    using LayoutB = typename BType::Layout;

    using ElementC = typename CType::Element;
    using LayoutC = typename CType::Layout;

    using ElementO = typename OType::Element;
    using LayoutO = typename OType::Layout;

    using ElementAInL1A = ElementA;
    using LayoutAInL1A = layout::zN;
    using TypeAInL1A = Gemm::GemmType<ElementAInL1A, LayoutAInL1A, AscendC::TPosition::A1>;

    using ElementAInL0A = ElementA;
    using LayoutAInL0A = layout::zZ;
    using TypeAInL0A = Gemm::GemmType<ElementAInL0A, LayoutAInL0A, AscendC::TPosition::A2>;

    using ElementBInL1B = ElementB;
    using LayoutBInL1B = layout::zN;
    using TypeBInL1B = Gemm::GemmType<ElementBInL1B, LayoutBInL1B, AscendC::TPosition::B1>;

    using ElementBInL0B = ElementB;
    using LayoutBInL0B = layout::nZ;
    using TypeBInL0B = Gemm::GemmType<ElementBInL0B, LayoutBInL0B, AscendC::TPosition::B2>;

    using ElementMm0OutInL0C = typename Gemm::helper::ElementAccumulatorSelector<ElementAInL0A, ElementBInL0B>::ElementAccumulator;
    using LayoutMm0OutInL0C = layout::zN;
    using TypeMm0OutInL0C = Gemm::GemmType<ElementMm0OutInL0C, LayoutMm0OutInL0C, AscendC::TPosition::CO1>;

    using ElementMm0OutInL1A = half;
    using LayoutMm0OutInL1A = layout::zN;
    using TypeMm0OutInL1A = Gemm::GemmType<ElementMm0OutInL1A, LayoutMm0OutInL1A, AscendC::TPosition::A1>;

    using ElementMm0OutInL0A = half;
    using LayoutMm0OutInL0A = layout::zZ;
    using TypeMm0OutInL0A = Gemm::GemmType<ElementMm0OutInL0A, LayoutMm0OutInL0A, AscendC::TPosition::A2>;

    using ElementCInL1B = ElementC;
    using LayoutCInL1B = layout::zN;
    using TypeCInL1B = Gemm::GemmType<ElementCInL1B, LayoutCInL1B, AscendC::TPosition::B1>;

    using ElementCInL0B = ElementC;
    using LayoutCInL0B = layout::nZ;
    using TypeCInL0B = Gemm::GemmType<ElementCInL0B, LayoutCInL0B, AscendC::TPosition::B2>;

    using ElementMm1OutInL0C = typename Gemm::helper::ElementAccumulatorSelector<ElementMm0OutInL0A, ElementCInL0B>::ElementAccumulator;
    using LayoutMm1OutInL0C = layout::zN;
    using TypeMm1OutInL0C = Gemm::GemmType<ElementMm1OutInL0C, LayoutMm1OutInL0C, AscendC::TPosition::CO1>;

    using CopyAFromGmToL1A = Gemm::Tile::CopyGmToL1<ArchTag, AType, TypeAInL1A>;
    using CopyAFromL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, TypeAInL1A, TypeAInL0A>;

    using CopyBFromGmToL1B = Gemm::Tile::CopyGmToL1<ArchTag, BType, TypeBInL1B>;
    using CopyBFromL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, TypeBInL1B, TypeBInL0B>;

    using CopyCFromGmToL1B = Gemm::Tile::CopyGmToL1<ArchTag, CType, TypeCInL1B>;
    using CopyCFromL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, TypeCInL1B, TypeCInL0B>;

    // using CopyMm0OutFromL0CToL1A = Gemm::Tile::CopyL0CToL1<ArchTag, ElementMm0OutInL0C, TypeMm0OutInL1A>;
    using CopyMm0OutFromL0CToL1A = Gemm::Tile::CopyL0CToL1<ArchTag, TypeMm0OutInL0C, TypeMm0OutInL1A>;

    using CopyMm0OutFromL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, TypeMm0OutInL1A, TypeMm0OutInL0A>;

    using CopyMm1OutFromL0CToGm = Gemm::Tile::CopyL0CToGm<ArchTag, ElementMm1OutInL0C, OType>;

    using TileMmad0 = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, TypeAInL0A, TypeBInL0B, BiasType>;
    using TileMmad1 = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, TypeMm0OutInL0A, TypeCInL0B, BiasType>;

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    CATLASS_DEVICE
    BlockSuccMmad(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart = 0)
    {
        // Allocate L1 memory space
        tensorAInL1A = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart);
        tensorBInL1B = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + 64 * 1024);
        tensorCInL1B = resource.l1Buf.template GetBufferByByte<ElementC>(l1BufAddrStart + 64 * 1024 * 2);
        tensorMm0OutInL1A = resource.l1Buf.template GetBufferByByte<ElementMm0OutInL1A>(l1BufAddrStart + 64 * 1024 * 3);

        tensorAInL0A = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
        tensorMm0OutInL0A = resource.l0ABuf.template GetBufferByByte<ElementMm0OutInL0A>(0);

        tensorBInL0B = resource.l0BBuf.template GetBufferByByte<ElementB>(0);
        tensorCInL0B = resource.l0BBuf.template GetBufferByByte<ElementC>(0);

        tensorMm0OutInL0C = resource.l0CBuf.template GetBufferByByte<ElementMm0OutInL0C>(0);
        tensorMm1OutInL0C = resource.l0CBuf.template GetBufferByByte<ElementMm1OutInL0C>(0);
    }

    CATLASS_DEVICE
    ~BlockSuccMmad() {}

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> gmA,
                    AscendC::GlobalTensor<ElementB> gmB,
                    AscendC::GlobalTensor<ElementC> gmC,
                    AscendC::GlobalTensor<ElementC> gmO,
                    LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, LayoutO layoutO, 
                    uint32_t mActual, uint32_t n1Actual, uint32_t nActual, uint32_t kActual)
    {
        // uint32_t mActual = actualShape.m();
        // uint32_t n1Actual = actualShape.n1();
        // uint32_t nActual = actualShape.n();
        // uint32_t kActual = actualShape.k();
#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n\n ---- SUCCESSIVE  \n");
        AscendC::printf("m = %d, n1 = %d, n = %d, k = %d \n", mActual, n1Actual, nActual, kActual);
#endif

        // A GM -> L1
        LayoutAInL1A layoutAInL1A = LayoutAInL1A::template MakeLayout<ElementA>(mActual, kActual);
        auto layoutAInGm = layoutA.GetTileLayout(MakeCoord(mActual, kActual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);        // wait output ready: AInL1 BufferId = 0
        copyAFromGmToL1A(tensorAInL1A, gmA, layoutAInL1A, layoutAInGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);         // notify mte1: AInL1 BufferId = 0

        // A L1 -> L0
        LayoutAInL0A layoutAInL0A = LayoutAInL0A::template MakeLayout<ElementA>(mActual, kActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);        // wait input ready: AInL1 BufferId = 0
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);           // wait output ready: AInL0 BufferId = 0
        copyAFromL1ToL0A(tensorAInL0A, tensorAInL1A, layoutAInL0A, layoutAInL1A);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);            // notify mm: AInL0 BufferId = 0
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);         // notify mte2: AInL1 BufferId = 0

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- A --------------\n");
        AscendC::printf("A: m = %d, k = %d \n", mActual, kActual);
        AscendC::DumpTensor(gmA, 0, 32);
        AscendC::DumpTensor(tensorAInL1A, 0, 32);
        AscendC::DumpTensor(tensorAInL0A, 0, 32);
#endif
        // B GM -> L1
        LayoutBInL1B layoutBInL1B = LayoutBInL1B::template MakeLayout<ElementB>(kActual, nActual);
        auto layoutBInGm = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);        // wait output ready: BInL1 BufferId = 1
        copyBFromGmToL1B(tensorBInL1B, gmB, layoutBInL1B, layoutBInGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);         // notify mte1: BInL1 BufferId = 1

        // B L1 -> L0
        LayoutBInL0B layoutBInL0B = LayoutBInL0B::template MakeLayout<ElementB>(kActual, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);        // wait input ready: BInL1 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);           // wait output ready: BInL0 BufferId = 1
        copyBFromL1ToL0B(tensorBInL0B, tensorBInL1B, layoutBInL0B, layoutBInL1B);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);            // notify mm: BInL0 BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);         // notify mte2: BInL1 BufferId = 1

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- B --------------\n");
        AscendC::printf("B: k = %d, n = %d \n", kActual, nActual);
        AscendC::DumpTensor(gmB, 0, 32);
        AscendC::DumpTensor(tensorBInL1B, 0, 32);
        AscendC::DumpTensor(tensorBInL0B, 0, 32);
#endif
        // TileMmad
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);           // wait input ready: AInL0 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);           // wait input ready: BInL0 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);            // wait output ready: Mm0OutInL0C BufferId = 0
        bool initMmad0 = 1;
        tileMmad0(tensorMm0OutInL0C, tensorAInL0A, tensorBInL0B, mActual, nActual, kActual, initMmad0);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);             // notify fix: Mm0OutInL0C BufferId = 0
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);            // notify mte1: AInL0 BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);            // notify mte1: BInL0 BufferId = 1        
        
        // mm0out loc -> l1
        LayoutMm0OutInL1A layoutMm0OutInL1A = LayoutMm0OutInL1A::template MakeLayout<ElementMm0OutInL1A>(mActual, nActual);
        LayoutMm0OutInL0C layoutMm0OutInL0C = LayoutMm0OutInL0C::template MakeLayout<ElementMm0OutInL0C>(mActual, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);            // wait input ready: Mm0OutInL0C BufferId = 0
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(2);         // wait output ready: Mm0OutInL1 BufferId = 2
        copyMm0OutFromL0CToL1A(tensorMm0OutInL1A, tensorMm0OutInL0C, layoutMm0OutInL1A, layoutMm0OutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2);          // notify mte1: Mm0OutInL1 BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);             // notify m: Mm0OutInL0C BufferId = 0

        // mm0out L1 -> L0
        LayoutMm0OutInL0A layoutMm0OutInL0A = LayoutMm0OutInL0A::template MakeLayout<ElementMm0OutInL0A>(mActual, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2);         // wait input ready: Mm0OutInL1 BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);           // wait output ready:  Mm0OutInL0A BufferId = 2
        copyMm0OutFromL1ToL0A(tensorMm0OutInL0A, tensorMm0OutInL1A, layoutMm0OutInL0A, layoutMm0OutInL1A);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);            // notify mm: Mm0OutInL0A BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(2);          // notify fix: Mm0OutInL1 BufferId = 2

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- Mm0Out --------------\n");
        AscendC::printf("Mm0Out: m = %d, n = %d \n", mActual, nActual);
        AscendC::DumpTensor(tensorMm0OutInL0C, 0, 32);
        AscendC::DumpTensor(tensorMm0OutInL1A, 0, 32);
        AscendC::DumpTensor(tensorMm0OutInL0A, 0, 32);
#endif
        // C gm -> l1
        LayoutCInL1B layoutCInL1B = LayoutCInL1B::template MakeLayout<ElementC>(nActual, n1Actual);
        auto layoutCTile = layoutC.GetTileLayout(MakeCoord(nActual, n1Actual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);        // wait output ready:  CInL1 BufferId = 3
        copyCFromGmToL1B(tensorCInL1B, gmC, layoutCInL1B, layoutCTile);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3);         // notify mte1: CInL1 BufferId = 3

        // C l1 -> l0
        LayoutCInL0B layoutCInL0B = LayoutCInL0B::template MakeLayout<ElementC>(nActual, n1Actual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3);        // wait input ready:  CInL1 BufferId = 3
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);           // wait output ready:  CInL0 BufferId = 3
        copyCFromL1ToL0B(tensorCInL0B, tensorCInL1B, layoutCInL0B, layoutCInL1B);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(3);            // notify mm: CInL0 BufferId = 3
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3);         // notify mte2: CInL1 BufferId = 3

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- C --------------\n");
        AscendC::printf("C: n = %d, n1 = %d \n", nActual, n1Actual);
        AscendC::DumpTensor(gmC, 0, 32);
        AscendC::DumpTensor(tensorCInL1B, 0, 32);
        AscendC::DumpTensor(tensorCInL0B, 0, 32);
#endif
        // TileMmad
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);           // wait input ready: Mm0OutInL0A BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(3);           // wait input ready: CInL0 BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);            // wait output ready: Mm1OutInL0C BufferId = 1
        bool initMmad1 = 1;
        tileMmad1(tensorMm1OutInL0C, tensorMm0OutInL0A, tensorCInL0B, mActual, n1Actual, nActual, initMmad1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);            // notify fix: Mm1OutInL0C BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);           // notify mte1: Mm0OutInL0A BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);           // notify mte1: CInL0 BufferId = 3
        
        // L0C -> gm
        LayoutC layoutOTile = layoutO.GetTileLayout(MakeCoord(mActual, nActual));
        auto layoutMm1OutInL0C = LayoutMm1OutInL0C::MakeLayoutInL0C(MakeCoord(mActual, nActual));

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);           // wait input ready: Mm1OutInL0C BufferId = 1
        copyMm1OutFromL0CToGm(gmO, tensorMm1OutInL0C, layoutOTile, layoutMm1OutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);            // notify mm: Mm1OutInL0C BufferId = 1

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- O --------------\n");
        AscendC::printf("O: m = %d, n1 = %d \n", mActual, n1Actual);
        AscendC::DumpTensor(tensorMm1OutInL0C, 0, 32);
        AscendC::DumpTensor(gmO, 0, 32);
#endif

    }

protected:
    /// Data members
    AscendC::LocalTensor<ElementA> tensorAInL1A;
    AscendC::LocalTensor<ElementA> tensorAInL0A;

    AscendC::LocalTensor<ElementB> tensorBInL1B;
    AscendC::LocalTensor<ElementB> tensorBInL0B;

    AscendC::LocalTensor<ElementMm0OutInL0C> tensorMm0OutInL0C;
    AscendC::LocalTensor<ElementMm0OutInL1A> tensorMm0OutInL1A;
    AscendC::LocalTensor<ElementMm0OutInL0A> tensorMm0OutInL0A;

    AscendC::LocalTensor<ElementC> tensorCInL1B;
    AscendC::LocalTensor<ElementC> tensorCInL0B;

    AscendC::LocalTensor<ElementMm1OutInL0C> tensorMm1OutInL0C;

    TileMmad0 tileMmad0;
    TileMmad1 tileMmad1;

    CopyAFromGmToL1A copyAFromGmToL1A;
    CopyBFromGmToL1B copyBFromGmToL1B;
    CopyCFromGmToL1B copyCFromGmToL1B;

    CopyAFromL1ToL0A copyAFromL1ToL0A;
    CopyBFromL1ToL0B copyBFromL1ToL0B;
    CopyCFromL1ToL0B copyCFromL1ToL0B;

    CopyMm0OutFromL0CToL1A copyMm0OutFromL0CToL1A;
    CopyMm0OutFromL1ToL0A copyMm0OutFromL1ToL0A;

    CopyMm1OutFromL0CToGm copyMm1OutFromL0CToGm;
};

////////////////////////////////////////////////////////////////////

template <
    bool PAGED_CACHE_FLAG_,
    bool ENABLE_UNIT_FLAG_,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType>
struct BlockSuccMmad<
    MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, true>,
    AType,
    BType,
    CType,
    BiasType,
    OType> {
public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, true>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using Mm0_L1TileShape = GemmShape<128, 128, 128>;
    using Mm0_L0TileShape = GemmShape<128, 128, 128>;

    using ElementA = typename AType::Element;
    using LayoutA = typename AType::Layout;

    using ElementB = typename BType::Element;
    using LayoutB = typename BType::Layout;

    using ElementC = typename CType::Element;
    using LayoutC = typename CType::Layout;

    using ElementO = typename OType::Element;
    using LayoutO = typename OType::Layout;

    using ElementAInL1A = ElementA;
    using LayoutAInL1A = layout::zN;
    using TypeAInL1A = Gemm::GemmType<ElementAInL1A, LayoutAInL1A, AscendC::TPosition::A1>;

    using ElementAInL0A = ElementA;
    using LayoutAInL0A = layout::zZ;
    using TypeAInL0A = Gemm::GemmType<ElementAInL0A, LayoutAInL0A, AscendC::TPosition::A2>;

    using ElementBInL1A = ElementB;
    using LayoutBInL1A = layout::zN;
    using TypeBInL1A = Gemm::GemmType<ElementBInL1A, LayoutBInL1A, AscendC::TPosition::A1>;

    using ElementBInL0A = ElementB;
    using LayoutBInL0A = layout::zZ;
    using TypeBInL0A = Gemm::GemmType<ElementBInL0A, LayoutBInL0A, AscendC::TPosition::A2>;

    using ElementCInL1B = ElementC;
    using LayoutCInL1B = layout::zN;
    using TypeCInL1B = Gemm::GemmType<ElementCInL1B, LayoutCInL1B, AscendC::TPosition::B1>;

    using ElementCInL0B = ElementC;
    using LayoutCInL0B = layout::nZ;
    using TypeCInL0B = Gemm::GemmType<ElementCInL0B, LayoutCInL0B, AscendC::TPosition::B2>;

    using ElementMm0OutInL0C = typename Gemm::helper::ElementAccumulatorSelector<ElementBInL0A, ElementCInL0B>::ElementAccumulator;
    using LayoutMm0OutInL0C = layout::zN;
    using TypeMm0OutInL0C = Gemm::GemmType<ElementMm0OutInL0C, LayoutMm0OutInL0C, AscendC::TPosition::CO1>;

    using ElementMm0OutInL1B = half;
    using LayoutMm0OutInL1B = layout::zN;
    using TypeMm0OutInL1B = Gemm::GemmType<ElementMm0OutInL1B, LayoutMm0OutInL1B, AscendC::TPosition::B1>;

    using ElementMm0OutInL0B = half;
    using LayoutMm0OutInL0B = layout::nZ;
    using TypeMm0OutInL0B = Gemm::GemmType<ElementMm0OutInL0B, LayoutMm0OutInL0B, AscendC::TPosition::B2>;

    using ElementMm1OutInL0C = typename Gemm::helper::ElementAccumulatorSelector<ElementAInL0A, ElementMm0OutInL0B>::ElementAccumulator;
    using LayoutMm1OutInL0C = layout::zN;
    using TypeMm1OutInL0C = Gemm::GemmType<ElementMm1OutInL0C, LayoutMm1OutInL0C, AscendC::TPosition::CO1>;

    using CopyAFromGmToL1A = Gemm::Tile::CopyGmToL1<ArchTag, AType, TypeAInL1A>;
    using CopyAFromL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, TypeAInL1A, TypeAInL0A>;

    using CopyBFromGmToL1A = Gemm::Tile::CopyGmToL1<ArchTag, BType, TypeBInL1A>;
    using CopyBFromL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, TypeBInL1A, TypeBInL0A>;

    using CopyCFromGmToL1B = Gemm::Tile::CopyGmToL1<ArchTag, CType, TypeCInL1B>;
    using CopyCFromL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, TypeCInL1B, TypeCInL0B>;

    using CopyMm0OutFromL0CToL1B = Gemm::Tile::CopyL0CToL1<ArchTag, TypeMm0OutInL0C, TypeMm0OutInL1B>;
    using CopyMm0OutFromL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, TypeMm0OutInL1B, TypeMm0OutInL0B>;

    using CopyMm1OutFromL0CToGm = Gemm::Tile::CopyL0CToGm<ArchTag, ElementMm1OutInL0C, OType>;

    using TileMmad0 = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, TypeBInL0A, TypeCInL0B, BiasType>;
    using TileMmad1 = Gemm::Tile::TileMmad<typename DispatchPolicy::ArchTag, TypeAInL0A, TypeMm0OutInL0B, BiasType>;

    static_assert(std::is_same_v<LayoutO, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    CATLASS_DEVICE
    BlockSuccMmad(Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart = 0)
    {
        // Allocate L1 memory space
        tensorAInL1A = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart);
        tensorBInL1A = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + 64 * 1024);
        tensorCInL1B = resource.l1Buf.template GetBufferByByte<ElementC>(l1BufAddrStart + 64 * 1024 * 2);
        tensorMm0OutInL1B = resource.l1Buf.template GetBufferByByte<ElementMm0OutInL1B>(l1BufAddrStart + 64 * 1024 * 3);

        tensorAInL0A = resource.l0ABuf.template GetBufferByByte<ElementA>(0);
        tensorBInL0A = resource.l0ABuf.template GetBufferByByte<ElementB>(0);
        
        tensorMm0OutInL0B = resource.l0BBuf.template GetBufferByByte<ElementMm0OutInL0B>(0);
        tensorCInL0B = resource.l0BBuf.template GetBufferByByte<ElementC>(0);

        tensorMm0OutInL0C = resource.l0CBuf.template GetBufferByByte<ElementMm0OutInL0C>(0);
        tensorMm1OutInL0C = resource.l0CBuf.template GetBufferByByte<ElementMm1OutInL0C>(0);
    }

    CATLASS_DEVICE
    ~BlockSuccMmad() {}

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementA> gmA,
                    AscendC::GlobalTensor<ElementB> gmB,
                    AscendC::GlobalTensor<ElementC> gmC,
                    AscendC::GlobalTensor<ElementC> gmO,
                    LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, LayoutO layoutO, 
                    uint32_t mActual, uint32_t n1Actual, uint32_t nActual, uint32_t kActual)
    {
        // uint32_t mActual = actualShape.m();
        // uint32_t n1Actual = actualShape.n1();
        // uint32_t nActual = actualShape.n();
        // uint32_t kActual = actualShape.k();
#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n\n ---- SUCCESSIVE  \n");
        AscendC::printf("m = %d, n1 = %d, n = %d, k = %d \n", mActual, n1Actual, nActual, kActual);
#endif

        // B GM -> L1
        LayoutBInL1A layoutBInL1A = LayoutBInL1A::template MakeLayout<ElementB>(kActual, nActual);
        auto layoutBInGm = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);        // wait output ready: BInL1 BufferId = 0
        copyBFromGmToL1A(tensorBInL1A, gmB, layoutBInL1A, layoutBInGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);         // notify mte1: BInL1 BufferId = 0

        // B L1 -> L0
        LayoutBInL0A layoutBInL0A = LayoutBInL0A::template MakeLayout<ElementB>(mActual, kActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);        // wait input ready: BInL1 BufferId = 0
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);           // wait output ready: BInL0 BufferId = 0
        copyBFromL1ToL0A(tensorBInL0A, tensorBInL1A, layoutBInL0A, layoutBInL1A);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);            // notify mm: BInL0 BufferId = 0
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);         // notify mte2: BInL1 BufferId = 0

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- B --------------\n");
        AscendC::printf("B: k = %d, n = %d \n", kActual, nActual);
        AscendC::DumpTensor(gmB, 0, 32);
        AscendC::DumpTensor(tensorBInL1A, 0, 32);
        AscendC::DumpTensor(tensorBInL0A, 0, 32);
#endif
        // C GM -> L1
        LayoutCInL1B layoutCInL1B = LayoutCInL1B::template MakeLayout<ElementC>(nActual, n1Actual);
        auto layoutCInGm = layoutC.GetTileLayout(MakeCoord(nActual, n1Actual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);        // wait output ready: CInL1 BufferId = 1
        copyCFromGmToL1B(tensorCInL1B, gmC, layoutCInL1B, layoutCInGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(1);         // notify mte1: CInL1 BufferId = 1

        // C L1 -> L0
        LayoutCInL0B layoutCInL0B = LayoutCInL0B::template MakeLayout<ElementC>(kActual, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(1);        // wait input ready: CInL1 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);           // wait output ready: CInL0 BufferId = 1
        copyCFromL1ToL0B(tensorCInL0B, tensorCInL1B, layoutCInL0B, layoutCInL1B);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(1);            // notify mm: CInL0 BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);         // notify mte2: CInL1 BufferId = 1

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- C --------------\n");
        AscendC::printf("C: n = %d, n1 = %d \n", nActual, n1Actual);
        AscendC::DumpTensor(gmC, 0, 32);
        AscendC::DumpTensor(tensorCInL1B, 0, 32);
        AscendC::DumpTensor(tensorCInL0B, 0, 32);
#endif
        // TileMmad
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);           // wait input ready: BInL0 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(1);           // wait input ready: CInL0 BufferId = 1
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);            // wait output ready: Mm0OutInL0C BufferId = 0
        bool initMmad0 = 1;
        tileMmad0(tensorMm0OutInL0C, tensorBInL0A, tensorCInL0B, kActual, n1Actual, nActual, initMmad0);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);             // notify fix: Mm0OutInL0C BufferId = 0
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);            // notify mte1: BInL0 BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);            // notify mte1: CInL0 BufferId = 1        
        
        // mm0out loc -> l1
        LayoutMm0OutInL1B layoutMm0OutInL1B = LayoutMm0OutInL1B::template MakeLayout<ElementMm0OutInL1B>(kActual, n1Actual);
        LayoutMm0OutInL0C layoutMm0OutInL0C = LayoutMm0OutInL0C::template MakeLayout<ElementMm0OutInL0C>(kActual, n1Actual);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);            // wait input ready: Mm0OutInL0C BufferId = 0
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(2);         // wait output ready: Mm0OutInL1 BufferId = 2
        copyMm0OutFromL0CToL1B(tensorMm0OutInL1B, tensorMm0OutInL0C, layoutMm0OutInL1B, layoutMm0OutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(2);          // notify mte1: Mm0OutInL1 BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);             // notify m: Mm0OutInL0C BufferId = 0

        // mm0out L1 -> L0
        LayoutMm0OutInL0B layoutMm0OutInL0B = LayoutMm0OutInL0B::template MakeLayout<ElementMm0OutInL0B>(kActual, n1Actual);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(2);         // wait input ready: Mm0OutInL1 BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(2);           // wait output ready:  Mm0OutInL0A BufferId = 2
        copyMm0OutFromL1ToL0B(tensorMm0OutInL0B, tensorMm0OutInL1B, layoutMm0OutInL0B, layoutMm0OutInL1B);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);            // notify mm: Mm0OutInL0B BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(2);          // notify fix: Mm0OutInL1 BufferId = 2

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- Mm0Out --------------\n");
        AscendC::printf("Mm0Out: k = %d, n1 = %d \n", kActual, n1Actual);
        AscendC::DumpTensor(tensorMm0OutInL0C, 0, 32);
        AscendC::DumpTensor(tensorMm0OutInL1B, 0, 32);
        AscendC::DumpTensor(tensorMm0OutInL0B, 0, 32);
#endif
        // A gm -> l1
        LayoutAInL1A layoutAInL1A = LayoutAInL1A::template MakeLayout<ElementA>(mActual, kActual);
        auto layoutATile = layoutA.GetTileLayout(MakeCoord(mActual, kActual));
        // gm ready， no wait
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);        // wait output ready:  AInL1 BufferId = 3
        copyAFromGmToL1A(tensorAInL1A, gmA, layoutAInL1A, layoutATile);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3);         // notify mte1: AInL1 BufferId = 3

        // A l1 -> l0
        LayoutAInL0A layoutAInL0A = LayoutAInL0A::template MakeLayout<ElementA>(mActual, kActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3);        // wait input ready:  AInL1 BufferId = 3
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(3);           // wait output ready:  AInL0 BufferId = 3
        copyAFromL1ToL0A(tensorAInL0A, tensorAInL1A, layoutAInL0A, layoutAInL1A);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(3);            // notify mm: AInL0 BufferId = 3
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3);         // notify mte2: AInL1 BufferId = 3

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- A --------------\n");
        AscendC::printf("A: m = %d, k = %d \n", mActual, kActual);
        AscendC::DumpTensor(gmA, 0, 32);
        AscendC::DumpTensor(tensorAInL1A, 0, 32);
        AscendC::DumpTensor(tensorAInL0A, 0, 32);
#endif
        // TileMmad
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);           // wait input ready: Mm0OutInL0B BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(3);           // wait input ready: CInL0 BufferId = 2
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);            // wait output ready: Mm1OutInL0C BufferId = 1
        bool initMmad1 = 1;
        tileMmad1(tensorMm1OutInL0C, tensorAInL0A, tensorMm0OutInL0B, mActual, n1Actual, kActual, initMmad1);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(1);            // notify fix: Mm1OutInL0C BufferId = 1
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(2);           // notify mte1: Mm0OutInL0B BufferId = 2
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(3);           // notify mte1: CInL0 BufferId = 3
        
        // L0C -> gm
        LayoutC layoutOTile = layoutO.GetTileLayout(MakeCoord(mActual, nActual));
        auto layoutMm1OutInL0C = LayoutMm1OutInL0C::MakeLayoutInL0C(MakeCoord(mActual, nActual));

        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(1);           // wait input ready: Mm1OutInL0C BufferId = 1
        copyMm1OutFromL0CToGm(gmO, tensorMm1OutInL0C, layoutOTile, layoutMm1OutInL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);            // notify mm: Mm1OutInL0C BufferId = 1

#if defined(ENABLE_ASCENDC_DUMP)
        AscendC::printf("\n\n ---------------- O --------------\n");
        AscendC::printf("O: m = %d, n1 = %d \n", mActual, n1Actual);
        AscendC::DumpTensor(tensorMm1OutInL0C, 0, 32);
        AscendC::DumpTensor(gmO, 0, 32);
#endif

    }

protected:
    /// Data members
    AscendC::LocalTensor<ElementA> tensorAInL1A;
    AscendC::LocalTensor<ElementA> tensorAInL0A;

    AscendC::LocalTensor<ElementB> tensorBInL1A;
    AscendC::LocalTensor<ElementB> tensorBInL0A;

    AscendC::LocalTensor<ElementMm0OutInL0C> tensorMm0OutInL0C;
    AscendC::LocalTensor<ElementMm0OutInL1B> tensorMm0OutInL1B;
    AscendC::LocalTensor<ElementMm0OutInL0B> tensorMm0OutInL0B;

    AscendC::LocalTensor<ElementC> tensorCInL1B;
    AscendC::LocalTensor<ElementC> tensorCInL0B;

    AscendC::LocalTensor<ElementMm1OutInL0C> tensorMm1OutInL0C;

    TileMmad0 tileMmad0;
    TileMmad1 tileMmad1;

    CopyAFromGmToL1A copyAFromGmToL1A;
    CopyBFromGmToL1A copyBFromGmToL1A;
    CopyCFromGmToL1B copyCFromGmToL1B;

    CopyAFromL1ToL0A copyAFromL1ToL0A;
    CopyBFromL1ToL0A copyBFromL1ToL0A;
    CopyCFromL1ToL0B copyCFromL1ToL0B;

    CopyMm0OutFromL0CToL1B copyMm0OutFromL0CToL1B;
    CopyMm0OutFromL1ToL0B copyMm0OutFromL1ToL0B;

    CopyMm1OutFromL0CToGm copyMm1OutFromL0CToGm;
};


}  // namespace Catlass::Gemm::Block


template <
    bool PAGED_CACHE_FLAG_,
    bool ENABLE_UNIT_FLAG_,
    bool IsBc_,
    class ArchTag_,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType>
class SuccMatmulKernelTla {
public:
    using ArchTag = ArchTag_;

    using ElementA = typename AType::Element;
    using LayoutA = typename AType::Layout;
    using ElementB = typename BType::Element;
    using LayoutB = typename BType::Layout;
    using ElementC = typename CType::Element;
    using LayoutC = typename CType::Layout;
    using ElementBiasType = typename BiasType::Element;
    using LayoutBias = typename BiasType::Layout;
    using ElementO = typename OType::Element;
    using LayoutO = typename OType::Layout;

    // Methods
    CATLASS_DEVICE
    SuccMatmulKernelTla() {}

    CATLASS_DEVICE void operator()(SuccessiveMatmulKernelParams const &params)
    {
        __gm__ SuccessiveMatmulTilingData *succMatmulTilingData = reinterpret_cast<__gm__ SuccessiveMatmulTilingData *>(params.tiling);
        uint32_t m = succMatmulTilingData->m;
        uint32_t n1 = succMatmulTilingData->n1;
        uint32_t n = succMatmulTilingData->n;
        uint32_t k = succMatmulTilingData->k;
    
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA *)params.a);
        // auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB *)params.b);
        // auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC *)params.c);
        // auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        AscendC::GlobalTensor<ElementO> gmO;
        gmO.SetGlobalBuffer((__gm__ ElementO *)params.o);
        // auto tensorO = tla::MakeTensor(gmO, params.layoutO, Arch::PositionGM{});
        
        using DispatchPolicy = Gemm::MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, IsBc_>;
        using BlockSuccMmad = Gemm::Block::BlockSuccMmad<DispatchPolicy, AType, BType, CType, BiasType, OType>;

        BlockSuccMmad blockSuccMmad(resource);

// #define __DAV_C220_CUBE__
#ifdef __DAV_C220_CUBE__
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        if (coreIdx != 0) {
            return;
        }

        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID3);
        
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID3);

        AscendC::LocalTensor<ElementO> l1Mm0OutTmp;
        l1Mm0OutTmp = resource.l1Buf.template GetBufferByByte<ElementO>(128*1024);

        GemmCoord mm0_actualOriShape(m, n, k);
        LayoutA layoutA(m, k);
        LayoutB layoutB(k, n);
        LayoutC layoutC(n, n1);
        LayoutO layoutO(m, n1);

        blockSuccMmad(gmA, gmB, gmC, gmO,
                      layoutA, layoutB, layoutC, layoutO, 
                    m, n1, n, k);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID3);
    
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_FIX>(EVENT_ID3);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};


template <class ElementA_, class ElementB_, class ElementC_, class ElementO_>
CATLASS_GLOBAL void SuccessiveMatmul_tla(uint64_t fftsAddr, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR o,
    GM_ADDR tiling, GM_ADDR workspace
#if defined(ENABLE_ASCENDC_DUMP)
    ,
    GM_ADDR gmDump)
#else
    )
#endif
{
#if defined(ENABLE_ASCENDC_DUMP)
    AscendC::InitDump(false, gmDump, ALL_DUMPSIZE);
#endif
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;

    using ElementA = ElementA_;
    using LayoutA = layout::RowMajor;
    using ElementB = ElementB_;
    using LayoutB = layout::RowMajor;
    using ElementC = ElementC_;
    using LayoutC = layout::RowMajor;
    using ElementBias = half;
    using LayoutBias = layout::RowMajor;
    using ElementO = ElementO_;
    using LayoutO = layout::RowMajor;

    using Mm0_L1TileShape = GemmShape<128, 128, 128>;
    using Mm0_L0TileShape = GemmShape<128, 128, 128>;

    using AType = Gemm::GemmType<ElementA, LayoutA, AscendC::TPosition::GM>;
    using BType = Gemm::GemmType<ElementB, LayoutB, AscendC::TPosition::GM>;
    using CType = Gemm::GemmType<ElementC, LayoutC, AscendC::TPosition::GM>;
    using BiasType = Gemm::GemmType<ElementBias, LayoutBias, AscendC::TPosition::GM>;
    using OType = Gemm::GemmType<ElementO, LayoutO, AscendC::TPosition::GM>;

    using SuccessiveMatmulKernel = SuccMatmulKernelTla<false, false, false, ArchTag, AType, BType, CType, BiasType, OType>;  // A * B * C
    // using SuccessiveMatmulKernel = SuccMatmulKernel<false, false, true, ArchTag, AType, BType, CType, BiasType, OType>;  // A * (B * C)


    SuccessiveMatmulKernelParams params{a, b, c, o, tiling, workspace};

    // call kernel
    SuccessiveMatmulKernel succMatmulKernelFunc;
    succMatmulKernelFunc(params);
}


#endif  // CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_2_HPP
