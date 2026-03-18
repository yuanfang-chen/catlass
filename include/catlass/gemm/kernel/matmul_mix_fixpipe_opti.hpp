/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_MATMUL_MIX_FIXPIPE_OPTI_HPP
#define CATLASS_GEMM_KERNEL_MATMUL_MIX_FIXPIPE_OPTI_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_
>
class KernelMatmulMixFixpipeOpti {
public:
    CATLASS_DEVICE 
    KernelMatmulMixFixpipeOpti()
    {
        // Init UbTensor
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            ubTensorList_[i] = resource.ubBuf.template GetBufferByByte<ElementC>(UB_TILE_SIZE * i);
        }
        if ASCEND_IS_AIV {
            for (uint32_t i = 0; i < UB_STAGES; ++i) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + i);
            }
        }
    }
    CATLASS_DEVICE
    ~KernelMatmulMixFixpipeOpti()
    {
        if ASCEND_IS_AIC {
            for (uint32_t i = 0; i < UB_STAGES; ++i) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + i);
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + FLAG_ID_MAX + i);
            }
        }
    }

    using BlockMmad = BlockMmad_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementB = typename BlockMmad::ElementB;
    using ElementC = typename BlockMmad::ElementC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using LayoutTagA = typename BlockMmad::LayoutTagA;
    using LayoutTagB = typename BlockMmad::LayoutTagB;
    using LayoutTagC = typename BlockMmad::LayoutTagC;

    using BlockMNShape = typename BlockMmad::BlockMNShape;
    
    AscendC::GlobalTensor<ElementA> aGlobal_;
    AscendC::GlobalTensor<ElementB> bGlobal_;
    AscendC::GlobalTensor<ElementC> cGlobal_;

    constexpr static uint32_t ML1_ = BlockMmad::ML1_;
    constexpr static uint32_t NL1_ = BlockMmad::NL1_;
    constexpr static uint32_t KL1_ = BlockMmad::KL1_;

    constexpr static uint32_t ML0_ = BlockMmad::ML0_;
    constexpr static uint32_t NL0_ = BlockMmad::NL0_;
    constexpr static uint32_t KL0_ = BlockMmad::KL0_;

    constexpr static uint32_t UB_STAGES = 2;
    constexpr static uint32_t UB_TILE_SIZE = ArchTag::UB_SIZE / UB_STAGES;

    struct Arguments {
        GemmCoord problemShape;
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        Arguments() = default;
    };

    struct Params {
        GemmCoord problemShape;
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        Params() = default;
    };

    CATLASS_DEVICE 
    void operator()(Params const &params)
    {
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        m_ = params.problemShape.m();
        n_ = params.problemShape.n();
        k_ = params.problemShape.k();

        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(params.aGmAddr), m_ * k_);
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(params.bGmAddr), k_ * n_);
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(params.cGmAddr), m_ * n_);

        auto layoutA = tla::MakeLayout<ElementA, LayoutTagA>(m_, k_);
        auto aTlaTensor = tla::MakeTensor(aGlobal_, layoutA, Arch::PositionGM{});

        auto layoutB = tla::MakeLayout<ElementB, LayoutTagB>(k_, n_);
        auto bTlaTensor = tla::MakeTensor(bGlobal_, layoutB, Arch::PositionGM{});

        auto layoutC = tla::MakeLayout<ElementC, LayoutTagC>(m_, n_);
        auto cTlaTensor = tla::MakeTensor(cGlobal_, layoutC, Arch::PositionGM{});

        bool enableDualDst = (AscendC::IsSameType<ElementC, float>::value);
        if ASCEND_IS_AIV {
            if (!enableDualDst && AscendC::GetSubBlockIdx() > 0) {
                return;
            }
            curBlockIdx /= AscendC::GetTaskRation();
        }
        // Instantiate
        BlockMmad blockMmadOp(resource, params.problemShape);
        BlockEpilogue epilogueOp;
        BlockScheduler bs(curBlockIdx, blockNum, params.problemShape);

        if (bs.endBlockIdx_ + 1 <= blockNum / 2) {
            bs.UpdateTailTile();
        }

        uint32_t coreLoops = bs.round_;
        for (uint32_t loopIdx = 0; loopIdx < coreLoops; ++loopIdx) {
            bool isLastLoop = (loopIdx == coreLoops - 1 && curBlockIdx <= bs.endBlockIdx_);
            bs.UpdateMNTileIdx(loopIdx, isLastLoop);
            bs.UpdateBlockShape(loopIdx, isLastLoop);

            auto blockShape = bs.GetBlockShape();
            auto blockCoord = bs.GetBlockCoord();
            uint32_t blockML1 = blockShape.m();
            uint32_t blockNL1 = blockShape.n();
            // mIter
            for (uint32_t mOffset = 0; mOffset < blockML1; mOffset += ML0_) {
                // nIter
                for (uint32_t nOffset = 0; nOffset < blockNL1; nOffset += NL0_) {                    
                    uint32_t mCoord = blockCoord.m() + mOffset;
                    uint32_t nCoord = blockCoord.n() + nOffset;
                    uint32_t kCoord = blockCoord.k();

                    uint32_t blockML0 = AscendC::Std::min(ML0_, blockML1 - mOffset);
                    uint32_t blockNL0 = AscendC::Std::min(NL0_, blockNL1 - nOffset);

                    BlockMNShape blockMNShape{blockML1, blockNL1, blockML0, blockNL0};

                    auto aTileTensor = GetTile(
                        aTlaTensor,
                        tla::MakeCoord(mCoord, kCoord),
                        tla::MakeShape(blockML0, k_)
                    );

                    auto bTileTensor = GetTile(
                        bTlaTensor,
                        tla::MakeCoord(kCoord, nCoord),
                        tla::MakeShape(k_, blockNL0)
                    );

                    auto cTileTensor = GetTile(
                        cTlaTensor,
                        tla::MakeCoord(mCoord, nCoord),
                        tla::MakeShape(blockML0, blockNL0)
                    );
                                 
                    int64_t alignNL0 = RoundUp(blockNL0, static_cast<int64_t>(Catlass::BYTE_PER_BLK / sizeof(ElementC)));
                    auto ubLayout = tla::MakeLayout<ElementC, LayoutTagC>(blockML0, alignNL0);
                    auto cLocalTensor = tla::MakeTensor(ubTensorList_[ubListId_], ubLayout, Arch::PositionUB{});

                    if ASCEND_IS_AIC {
                        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + (ubListId_));
                        if (enableDualDst) {
                            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(
                                AIV_SYNC_AIC_FLAG + (ubListId_) + FLAG_ID_MAX);
                        }
                    
                        blockMmadOp(
                            cLocalTensor,
                            aTileTensor,
                            bTileTensor,
                            blockMNShape,
                            loopIdx == 0);
                        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + (ubListId_));
                        if (enableDualDst) {
                            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(
                                AIC_SYNC_AIV_FLAG + (ubListId_) + FLAG_ID_MAX);
                        }
                    }
                    if ASCEND_IS_AIV {
                        // Synchronize with aic
                        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + (ubListId_));
                        // Calulate epilogue
                        epilogueOp(cTileTensor, cLocalTensor, enableDualDst);
                        // Notify aic
                        AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + (ubListId_));
                    }
                    ubListId_ = (ubListId_ + 1 < UB_STAGES) ? (ubListId_ + 1) : 0;
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CATLASS_HOST_DEVICE 
    static bool CanImplement(Arguments const &args)
    { 
        return true;
    }

    CATLASS_HOST_DEVICE 
    static size_t GetWorkspaceSize(const Arguments &args)
    {
        return 0;
    }

    CATLASS_HOST_DEVICE 
    static Params ToUnderlyingArguments(Arguments const &args, GM_ADDR workspace)
    {
        return {args.problemShape, args.aGmAddr, args.bGmAddr, args.cGmAddr};
    }

private:
    Arch::Resource<ArchTag> resource;
    AscendC::LocalTensor<ElementC> ubTensorList_[UB_STAGES];
    uint32_t ubListId_{0};
    constexpr static uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint32_t MATRIX_INNER_DIM_LIMIT_SIZE = 65536;
    constexpr static int32_t MATMUL_MNK_ALIGN = 16;
    constexpr static int16_t FLAG_ID_MAX = 16;
    int64_t m_{1};
    int64_t n_{1};
    int64_t k_{1};
};

}  // namespace Catlass::Gemm::Kernel
#endif //CATLASS_GEMM_KERNEL_MATMUL_MIX_FIXPIPE_OPTI_HPP