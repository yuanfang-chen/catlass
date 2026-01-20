/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_KERNEL_HPP
#define CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_KERNEL_HPP

#include "catlass/debug.hpp"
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
#include "successive_matmul_block_ab_c.hpp"
#include "kernel_common.hpp"

using namespace Catlass;

namespace Catlass::Gemm::Kernel {

namespace Custom {

template <
    bool PAGED_CACHE_FLAG_,
    bool ENABLE_UNIT_FLAG_,
    bool IsCalcBcFirst_,
    bool ENABLE_PER_CHANNEL_SCALE_,
    class ArchTag_,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType>
class SuccMatmulKernel {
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

    using DispatchPolicy = Gemm::Custom::MmadAtlasA2SuccMatmul<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, IsCalcBcFirst_, ENABLE_PER_CHANNEL_SCALE_>;
    using BlockSuccMmad = Gemm::Block::Custom::BlockSuccMmad<DispatchPolicy, AType, BType, CType, BiasType, OType>;

    struct KernelParams {
        GM_ADDR a;
        GM_ADDR b;
        GM_ADDR c;
        GM_ADDR o;
        float mm0Scale = 1.0f;
        float mm1Scale = 1.0f;
        GM_ADDR scale0PerChannel;
        GM_ADDR tiling;
        GM_ADDR workspace;

        // Methods
        CATLASS_DEVICE
        KernelParams()
        {}
        CATLASS_DEVICE
        KernelParams(GM_ADDR a_, GM_ADDR b_, GM_ADDR c_, float mm0Scale_, float mm1Scale_, GM_ADDR scale0PerChannel_, GM_ADDR o_, GM_ADDR tiling_, GM_ADDR workspace_)
            : a(a_), b(b_), c(c_), mm0Scale(mm0Scale_), mm1Scale(mm1Scale_), scale0PerChannel(scale0PerChannel_), o(o_), tiling(tiling_), workspace(workspace_)
        {
        }
    };
    // Methods
    CATLASS_DEVICE
    SuccMatmulKernel() {}

    CATLASS_DEVICE void operator()(KernelParams const &params)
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

        using ElementScale = uint64_t;
        AscendC::GlobalTensor<ElementScale> gmScale0PerChannel;
        gmScale0PerChannel.SetGlobalBuffer((__gm__ ElementScale *)params.scale0PerChannel);

        BlockSuccMmad blockSuccMmad(resource, params.mm0Scale, params.mm1Scale);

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

        using LayoutScalePerChannel = layout::VectorLayout;
        LayoutScalePerChannel layoutScale0PerChannel(n1);
        LayoutScalePerChannel layoutScale1PerChannel(n);

        blockSuccMmad(gmA, gmB, gmC, gmO, params.mm0Scale, params.mm1Scale, gmScale0PerChannel, 
                      layoutA, layoutB, layoutC, layoutO, layoutScale0PerChannel,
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
    KernelParams params;
};



template <class ElementA_, class ElementB_, class ElementC_, class ElementO_>
CATLASS_GLOBAL void SuccessiveMatmul(uint64_t fftsAddr, GM_ADDR a, GM_ADDR b, GM_ADDR c, float mm0Scale, float oScale, GM_ADDR scale0PerChannel, GM_ADDR o,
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

    __gm__ SuccessiveMatmulTilingData *succMatmulTilingData = reinterpret_cast<__gm__ SuccessiveMatmulTilingData *>(tiling);

    if constexpr (std::is_same_v<ElementA, int8_t>) {
        if (succMatmulTilingData->isPerChannel) {
            static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = true;
            using SuccessiveMatmulKernel = SuccMatmulKernel<false, false, false, ENABLE_PER_CHANNEL_SCALE_, ArchTag, AType, BType, CType, BiasType, OType>;
            using KernelParams = typename SuccessiveMatmulKernel::KernelParams;
            KernelParams params{a, b, c, mm0Scale, oScale, scale0PerChannel, o, tiling, workspace};
            SuccessiveMatmulKernel succMatmulKernelFunc;
            succMatmulKernelFunc(params);
        } else {
            static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = false;
            using SuccessiveMatmulKernel = SuccMatmulKernel<false, false, false, ENABLE_PER_CHANNEL_SCALE_, ArchTag, AType, BType, CType, BiasType, OType>;
            using KernelParams = typename SuccessiveMatmulKernel::KernelParams;
            KernelParams params{a, b, c, mm0Scale, oScale, scale0PerChannel, o, tiling, workspace};
            SuccessiveMatmulKernel succMatmulKernelFunc;
            succMatmulKernelFunc(params);
        }
    } else {
        static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = false;
        using SuccessiveMatmulKernel = SuccMatmulKernel<false, false, false, ENABLE_PER_CHANNEL_SCALE_, ArchTag, AType, BType, CType, BiasType, OType>;
        using KernelParams = typename SuccessiveMatmulKernel::KernelParams;
        KernelParams params{a, b, c, mm0Scale, oScale, scale0PerChannel, o, tiling, workspace};
        SuccessiveMatmulKernel succMatmulKernelFunc;
        succMatmulKernelFunc(params);
    }
}

}  // namespace Custom
}  // namespace Catlass::Gemm::Kernel

#endif  // CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_KERNEL_HPP
