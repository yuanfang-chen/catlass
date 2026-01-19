/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/debug.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

// #include "successive_matmul_block.hpp"
#include "successive_matmul_block_mm0.hpp"
#include "successive_matmul_block_mm1.hpp"
#include "kernel_common.hpp"
#include "kernel_operator.h"

using namespace Catlass;

template <class BlockMmadMm0, class BlockMmadMm1>
class SuccessiveMatmulKernel {
public:
    using ArchTag = typename BlockMmadMm0::ArchTag;

    using Mm0_L1TileShape = typename BlockMmadMm0::L1TileShape;
    using Mm0_ElementA = typename BlockMmadMm0::ElementA;
    using Mm0_LayoutA = typename BlockMmadMm0::LayoutA;
    using Mm0_ElementB = typename BlockMmadMm0::ElementB;
    using Mm0_LayoutB = typename BlockMmadMm0::LayoutB;
    using Mm0_ElementO = typename BlockMmadMm0::ElementC;
    using Mm0_LayoutO = typename BlockMmadMm0::LayoutC;
    using Mm0_LayoutTmp = typename BlockMmadMm0::LayoutTmpInL1;

    using Mm1_ElementA = typename BlockMmadMm1::ElementA;
    using Mm1_LayoutA = typename BlockMmadMm1::LayoutA;
    using Mm1_ElementB = typename BlockMmadMm1::ElementB;
    using Mm1_LayoutB = typename BlockMmadMm1::LayoutB;
    using Mm1_ElementO = typename BlockMmadMm1::ElementC;
    using Mm1_LayoutO = typename BlockMmadMm1::LayoutC;


    // Methods
    CATLASS_DEVICE
    SuccessiveMatmulKernel() {}

    CATLASS_DEVICE void operator()(SuccessiveMatmulKernelParams const &params)
    {
        __gm__ SuccessiveMatmulTilingData *succMatmulTilingData = reinterpret_cast<__gm__ SuccessiveMatmulTilingData *>(params.tiling);
        uint32_t m = succMatmulTilingData->m;
        uint32_t n1 = succMatmulTilingData->n1;
        uint32_t n = succMatmulTilingData->n;
        uint32_t k = succMatmulTilingData->k;
    
        AscendC::GlobalTensor<Mm0_ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ Mm0_ElementA *)params.a);
        // auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm0_ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ Mm0_ElementB *)params.b);
        // auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm1_ElementB> gmC;
        gmC.SetGlobalBuffer((__gm__ Mm1_ElementB *)params.c);
        // auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm1_ElementO> gmO;
        gmO.SetGlobalBuffer((__gm__ Mm1_ElementO *)params.o);
        // auto tensorO = tla::MakeTensor(gmO, params.layoutO, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm0_ElementO> gmMm0Out;
        gmMm0Out.SetGlobalBuffer((__gm__ Mm0_ElementO *)params.workspace);
        // auto tensorMm0Out = tla::MakeTensor(gmMm0Out, params.layoutMm0Out, Arch::PositionGM{});

        BlockMmadMm0 blockMmadMm0(resource);
        BlockMmadMm1 blockMmadMm1(resource);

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

        GemmCoord mm0_actualOriShape(m, n, k);
        Mm0_LayoutA mm0_layoutA(m, k);
        Mm0_LayoutB mm0_layoutB(k, n);
        Mm0_LayoutO mm0_layoutO(m, n);
        blockMmadMm0(gmA, gmB, gmMm0Out, mm0_layoutA, mm0_layoutB, mm0_layoutO, mm0_actualOriShape);

        GemmCoord mm1_actualOriShape(m, n1, n);
        Mm1_LayoutA mm1_layoutA(m, n);
        Mm1_LayoutB mm1_layoutB(n, n1);
        Mm1_LayoutO mm1_layoutO(m, n1);
        blockMmadMm1(gmMm0Out, gmC, gmO, mm1_layoutA, mm1_layoutB, mm1_layoutO, mm1_actualOriShape);

        // AscendC::LocalTensor<Mm0_ElementO> l1Mm0OutTmp;
        // l1Mm0OutTmp = resource.l1Buf.template GetBufferByByte<Mm0_ElementO>(0);

        // GemmCoord mm0_actualOriShape(m, n, k);
        // Mm0_LayoutA mm0_layoutA(m, k);
        // Mm0_LayoutB mm0_layoutB(k, n);
        // Mm0_LayoutTmp mm0_layoutO(m, n);
        // blockMmadMm0.mmad0(gmA, gmB, l1Mm0OutTmp, mm0_layoutA, mm0_layoutB, mm0_layoutO, mm0_actualOriShape);

        // GemmCoord mm1_actualOriShape(m, n1, n);
        // Mm0_LayoutTmp mm1_layoutA(m, n);
        // Mm1_LayoutB mm1_layoutB(n, n1);
        // Mm1_LayoutO mm1_layoutO(m, n1);
        // blockMmadMm1.mmad1(l1Mm0OutTmp, gmC, gmO, mm1_layoutA, mm1_layoutB, mm1_layoutO, mm1_actualOriShape);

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
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};



template <class BlockMmadMm0, class BlockMmadMm1>
class SuccessiveMatmulKernelL1 {
public:
    using ArchTag = typename BlockMmadMm0::ArchTag;

    using Mm0_L1TileShape = typename BlockMmadMm0::L1TileShape;
    using Mm0_ElementA = typename BlockMmadMm0::ElementA;
    using Mm0_LayoutA = typename BlockMmadMm0::LayoutA;
    using Mm0_ElementB = typename BlockMmadMm0::ElementB;
    using Mm0_LayoutB = typename BlockMmadMm0::LayoutB;
    using Mm0_ElementO = typename BlockMmadMm0::ElementC;
    using Mm0_LayoutO = typename BlockMmadMm0::LayoutC;

    
    using Mm1_ElementA = typename BlockMmadMm1::ElementA;
    using Mm1_LayoutA = typename BlockMmadMm1::LayoutA;
    using Mm1_ElementB = typename BlockMmadMm1::ElementB;
    using Mm1_LayoutB = typename BlockMmadMm1::LayoutB;
    using Mm1_ElementO = typename BlockMmadMm1::ElementC;
    using Mm1_LayoutO = typename BlockMmadMm1::LayoutC;

    // Methods
    CATLASS_DEVICE
    SuccessiveMatmulKernelL1() {}

    CATLASS_DEVICE void operator()(SuccessiveMatmulKernelParams const &params)
    {
        __gm__ SuccessiveMatmulTilingData *succMatmulTilingData = reinterpret_cast<__gm__ SuccessiveMatmulTilingData *>(params.tiling);
        uint32_t m = succMatmulTilingData->m;
        uint32_t n1 = succMatmulTilingData->n1;
        uint32_t n = succMatmulTilingData->n;
        uint32_t k = succMatmulTilingData->k;
    
        AscendC::GlobalTensor<Mm0_ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ Mm0_ElementA *)params.a);
        // auto tensorA = tla::MakeTensor(gmA, params.layoutA, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm0_ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ Mm0_ElementB *)params.b);
        // auto tensorB = tla::MakeTensor(gmB, params.layoutB, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm1_ElementB> gmC;
        gmC.SetGlobalBuffer((__gm__ Mm1_ElementB *)params.c);
        // auto tensorC = tla::MakeTensor(gmC, params.layoutC, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm1_ElementO> gmO;
        gmO.SetGlobalBuffer((__gm__ Mm1_ElementO *)params.o);
        // auto tensorO = tla::MakeTensor(gmO, params.layoutO, Arch::PositionGM{});

        AscendC::GlobalTensor<Mm0_ElementO> gmMm0Out;
        gmMm0Out.SetGlobalBuffer((__gm__ Mm0_ElementO *)params.workspace);
        // auto tensorMm0Out = tla::MakeTensor(gmMm0Out, params.layoutMm0Out, Arch::PositionGM{});

        BlockMmadMm0 blockMmadMm0(resource);
        BlockMmadMm1 blockMmadMm1(resource);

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

        AscendC::LocalTensor<Mm0_ElementO> l1Mm0OutTmp;
        l1Mm0OutTmp = resource.l1Buf.template GetBufferByByte<Mm0_ElementO>(128*1024);

        GemmCoord mm0_actualOriShape(m, n, k);
        Mm0_LayoutA mm0_layoutA(m, k);
        Mm0_LayoutB mm0_layoutB(k, n);
        // Mm0_LayoutO mm0_layoutO(m, n);
        Mm0_LayoutO mm0_layoutO = Mm0_LayoutO::MakeLayoutInL0C(MakeCoord(m, n));
        blockMmadMm0(gmA, gmB, l1Mm0OutTmp, mm0_layoutA, mm0_layoutB, mm0_layoutO, mm0_actualOriShape);

        GemmCoord mm1_actualOriShape(m, n1, n);
        // Mm1_LayoutA mm1_layoutA(m, n);
        Mm1_LayoutA mm1_layoutA = Mm0_LayoutO::MakeLayoutInL0C(MakeCoord(m, n));
        Mm1_LayoutB mm1_layoutB(n, n1);
        Mm1_LayoutO mm1_layoutO(m, n1);
        blockMmadMm1(l1Mm0OutTmp, gmC, gmO, mm1_layoutA, mm1_layoutB, mm1_layoutO, mm1_actualOriShape);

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
#endif
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    Arch::Resource<ArchTag> resource;
};

template <class ElementA_, class ElementB_, class ElementC_, class ElementO_>
CATLASS_GLOBAL void SuccessiveMatmul(uint64_t fftsAddr, GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR o,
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
    
    using ElementO = ElementO_;
    using LayoutO = layout::RowMajor;

    using ElementTmp = half;
    // using LayoutTmp = layout::RowMajor;
    using LayoutTmp = layout::zN;
    // using PostionTmp = AscendC::TPosition::GM;

    static constexpr AscendC::TPosition PostionTmp = AscendC::TPosition::A1;


    // Matmul 0
    using Mm0_ElementA = ElementA;
    using Mm0_LayoutA = LayoutA;
    using Mm0_ElementB = ElementB;
    using Mm0_LayoutB = LayoutB;
    using Mm0_ElementO = ElementTmp;
    using Mm0_LayoutO = LayoutTmp;

    using Mm0_L1TileShape = GemmShape<128, 128, 128>;
    using Mm0_L0TileShape = GemmShape<128, 128, 128>;

    // using Mm0_DispatchPolicy = Gemm::MmadAtlasA2SuccessiveMatmul<false, false>;
    using Mm0_DispatchPolicy = Gemm::MmadAtlasA2SuccessiveMatmulMm0<false, false>;
    using Mm0_AType = Gemm::GemmType<Mm0_ElementA, Mm0_LayoutA, AscendC::TPosition::GM>;
    using Mm0_BType = Gemm::GemmType<Mm0_ElementB, Mm0_LayoutB, AscendC::TPosition::GM>;
    using Mm0_OType = Gemm::GemmType<Mm0_ElementO, Mm0_LayoutO, PostionTmp>;
    
    using Mm0_TileCopy = Gemm::Tile::TileCopy<ArchTag, Mm0_AType, Mm0_BType, Mm0_OType>;
    using Mm0_BlockMmad = Gemm::Block::BlockMmad<Mm0_DispatchPolicy, Mm0_L1TileShape, Mm0_L0TileShape, Mm0_AType, Mm0_BType, Mm0_OType, void, Mm0_TileCopy>;

    // Matmul 2
    using Mm1_ElementA = ElementTmp;
    using Mm1_LayoutA = LayoutTmp;
    using Mm1_ElementB = ElementC;
    using Mm1_LayoutB = LayoutC;
    using Mm1_ElementO = ElementO;
    using Mm1_LayoutO = LayoutO;

    using Mm1_L1TileShape = GemmShape<128, 128, 128>;
    using Mm1_L0TileShape = GemmShape<128, 128, 128>;

    // using Mm1_DispatchPolicy = Gemm::MmadAtlasA2SuccessiveMatmul<false, false>;
    using Mm1_DispatchPolicy = Gemm::MmadAtlasA2SuccessiveMatmulMm1<false, false>;
    using Mm1_AType = Gemm::GemmType<Mm1_ElementA, Mm1_LayoutA, PostionTmp>;
    using Mm1_BType = Gemm::GemmType<Mm1_ElementB, Mm1_LayoutB, AscendC::TPosition::GM>;
    using Mm1_OType = Gemm::GemmType<Mm1_ElementO, Mm1_LayoutO, AscendC::TPosition::GM>;
    // using Mm1_TileCopy = Gemm::Tile::TileCopy<ArchTag, Mm1_AType, Mm1_BType, Mm1_OType>;
    using Mm1_TileCopy = Gemm::Tile::TileCopyMm1<ArchTag, Mm1_AType, Mm1_BType, Mm1_OType>;
    using Mm1_BlockMmad = Gemm::Block::BlockMmad<Mm1_DispatchPolicy, Mm1_L1TileShape, Mm1_L0TileShape, Mm1_AType, Mm1_BType, Mm1_OType, void, Mm1_TileCopy>;

    // Kernel level
    // using SuccessiveMatmulKernel = SuccessiveMatmulKernel<Mm0_BlockMmad, Mm1_BlockMmad>;
    using SuccessiveMatmulKernel = SuccessiveMatmulKernelL1<Mm0_BlockMmad, Mm1_BlockMmad>;
    SuccessiveMatmulKernelParams params{a, b, c, o, tiling, workspace};

    // call kernel
    SuccessiveMatmulKernel succMatmulKernelFunc;
    succMatmulKernelFunc(params);
}
