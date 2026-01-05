/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #ifndef CATLASS_SYMMGEMM_KERNEL_GEMM_HPP
 #define CATLASS_SYMMGEMM_KERNEL_GEMM_HPP

#include "catlass/catlass.hpp"
#include "catlass/gemm/kernel/gemm.hpp"

namespace Catlass::Gemm::Kernel{

template<
    class BlockGemm_,
    class BlockEpilogue_ ,
    class BlockScheduler_
>
class SymmGemm : public KernelGemm<BlockGemm_, BlockEpilogue_, BlockScheduler_> {
public:
    using Base = KernelGemm<BlockGemm_, BlockEpilogue_, BlockScheduler_>;
    using BlockGemm = BlockGemm_;
    using ArchTag = typename BlockGemm::ArchTag;
    using L1TileShape = typename BlockGemm::L1TileShape;
    using ElementA = typename BlockGemm::ElementA;
    using LayoutA = typename BlockGemm::LayoutA;
    using LayoutWA = typename BlockGemm::LayoutA;
    using ElementB = typename BlockGemm::ElementB;
    using LayoutB = typename BlockGemm::LayoutB;
    using LayoutWB = typename BlockGemm::LayoutB;
    using ElementC = typename BlockGemm::ElementC;
    using LayoutC = typename BlockGemm::LayoutC;
    using ElementAccumulator = typename BlockGemm::ElementAccumulator;
    using BlockEpilogue = BlockEpilogue_;
    using EpilogueParams = typename BlockEpilogue::Params;
    using BlockScheduler = BlockScheduler_;
    using Params = typename Base::Params;
    using Arguments = typename Base::Arguments;

    CATLASS_DEVICE
    SymmGemm() : Base() {}

    CATLASS_DEVICE
    ~SymmGemm() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params &params) {
        Base::template operator()<CORE_TYPE>(params);
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params &params)
    {
        if (!this->IsSameStride(params.layoutWA, params.layoutA) || !this->IsSameStride(params.layoutWB, params.layoutB)) {
            Arch::CrossCoreWaitFlag(this->flagAivFinishPadding);
        }
        Arch::Resource<ArchTag> resource;
        BlockGemm blockGemm(resource);
        // Represent the full gm
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA *)params.ptrWA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB *)params.ptrWB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC *)params.gmWorkspace);
        uint32_t K = params.problemShape.k();
        const uint32_t cSize = L1TileShape::M * L1TileShape::N * sizeof(ElementAccumulator);
        const uint32_t l0CBlockNum = ArchTag::L0C_SIZE / cSize;
        #pragma unroll
        for (uint32_t i = 0; i < l0CBlockNum; i++) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>((int32_t)i);
        }
        uint32_t singleIdx = 0;
        LayoutC layoutC(params.problemShape.m(), params.problemShape.n());

        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();
        
        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            if(blockCoord.m()>blockCoord.n()) continue;

            bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
            bool hasNextBlock = false;

            GemmCoord nextBlockIdCoord;
            GemmCoord nextActualShape;
            if (loopIdx + AscendC::GetBlockNum() < coreLoops) {
                hasNextBlock = true;
                uint32_t nextLoopIdx = loopIdx + AscendC::GetBlockNum();
                nextBlockIdCoord = matmulBlockScheduler.GetBlockCoord(nextLoopIdx);
                nextActualShape = matmulBlockScheduler.GetActualBlockShape(nextBlockIdCoord);
            }
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((int32_t)singleIdx);
            MatrixCoord gmTileAOffset{blockCoord.m() * L1TileShape::M, 0};
            auto gmTileA = gmA[params.layoutWA.GetOffset(gmTileAOffset)];
            MatrixCoord gmTileBOffset{0, blockCoord.n() * L1TileShape::N};
            auto gmTileB = gmB[params.layoutWB.GetOffset(gmTileBOffset)];
            MatrixCoord gmTileCOffset{blockCoord.m() * L1TileShape::M, blockCoord.n() * L1TileShape::N};
            auto gmTileC = gmC[layoutC.GetOffset(gmTileCOffset)];
            MatrixCoord gmTileNextAOffset{nextBlockIdCoord.m() * L1TileShape::M, 0};
            auto gmTileNextA = gmA[params.layoutWA.GetOffset(gmTileNextAOffset)];
            MatrixCoord gmTileNextBOffset{0, nextBlockIdCoord.n() * L1TileShape::N};
            auto gmTileNextB = gmB[params.layoutWB.GetOffset(gmTileNextBOffset)];
            
            blockGemm(
                gmTileA, params.layoutWA,
                gmTileB, params.layoutWB,
                gmTileC, layoutC,
                gmTileNextA, gmTileNextB,
                actualShape, nextActualShape, isFirstBlock, hasNextBlock, singleIdx
            );
            Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>(this->flagAicFinishStore);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>((int32_t)singleIdx);
            singleIdx = (singleIdx + 1) % l0CBlockNum;
        }
        #pragma unroll
        for (uint32_t i = 0; i < l0CBlockNum; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>((int32_t)i);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params &params)
    {
        Arch::Resource<ArchTag> resource;
        uint64_t inGroupOffsetWorkspace = 0; // TODO:未用到,待删除
        if (!this->IsSameStride(params.layoutWA, params.layoutA)) {
            AscendC::GlobalTensor<ElementA> gmA;
            AscendC::GlobalTensor<ElementA> gmWA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
            gmWA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrWA));
            typename Base::PaddingA paddingA(resource);
            paddingA(gmWA, gmA, params.layoutWA, params.layoutA);
        }

        if (!this->IsSameStride(params.layoutWB, params.layoutB)) {
            AscendC::GlobalTensor<ElementB> gmB;
            AscendC::GlobalTensor<ElementB> gmWB;
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
            gmWB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWB));
            typename Base::PaddingB paddingB(resource);
            paddingB(gmWB, gmB, params.layoutWB, params.layoutB);
            // 0x0 synchronization control between AI Core
        }
        if (!this->IsSameStride(params.layoutWA, params.layoutA) || !this->IsSameStride(params.layoutWB, params.layoutB)) {
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(this->flagAivFinishPadding);
        }
        GemmCoord blockShape = L1TileShape::ToCoord();
        BlockEpilogue blockEpilogue(resource, blockShape, params.epilogueParams);

        uint32_t K = params.problemShape.k();
        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        uint32_t aivNum = AscendC::GetSubBlockNum();
        uint32_t aivIndex = AscendC::GetBlockIdx();
        uint32_t aicoreIndex = aivIndex / aivNum;
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC *)params.gmWorkspace);
        for (uint32_t loopIdx = aicoreIndex; loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            if(blockCoord.m()>blockCoord.n()) continue;
            LayoutC layoutC(params.problemShape.m(), params.problemShape.n());
            Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE3>(this->flagAicFinishStore);
            
            blockEpilogue(actualShape, blockCoord, gmC, layoutC, inGroupOffsetWorkspace);
        }
        inGroupOffsetWorkspace += params.problemShape.m() * params.problemShape.n();
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIC_FINISH_STORE = 0;
    static constexpr Arch::FlagID RV_FLAG_AIC_FINISH_STORE = 1;
    Arch::CrossCoreFlagWithReverse<> flagAicFinishStore{FLAG_AIC_FINISH_STORE, RV_FLAG_AIC_FINISH_STORE};
    static constexpr Arch::FlagID FLAG_AIV_FINISH_STORE = 0;
    Arch::CrossCoreFlag flagAivFinishPadding{FLAG_AIV_FINISH_STORE};
};
}

#endif // CATLASS_SYMMGEMM_KERNEL_GEMM_HPP