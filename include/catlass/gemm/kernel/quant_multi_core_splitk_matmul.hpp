/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */


#ifndef CATLASS_GEMM_KERNEL_QUANT_MULTI_CORE_SPLITK_MATMUL_TLA_HPP
#define CATLASS_GEMM_KERNEL_QUANT_MULTI_CORE_SPLITK_MATMUL_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/gemm/kernel/splitk_matmul.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace Catlass::Gemm::Kernel {

template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_
>
class QuantMultiCoreSplitkMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;

    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using BlockEpilogue = BlockEpilogue_;
    using ElementScale = typename BlockEpilogue::ElementScale;
    using LayoutScale = typename BlockEpilogue::LayoutScale;
    using ElementPerTokenScale = typename BlockEpilogue::ElementPerTokenScale;
    using LayoutPerTokenScale = typename BlockEpilogue::LayoutPerTokenScale;
    using ElementD = typename BlockEpilogue::ElementD;
    using LayoutD = typename BlockEpilogue::LayoutD;
    using EpilogueParams = typename BlockEpilogue::Params;

    using SplitkScheduler = BlockScheduler_;
    using EpilogueScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    static constexpr uint32_t computeLength = 192 * 1024 / sizeof(ElementAccumulator);
    using ReduceAdd = Catlass::Gemm::Kernel::SplitkReduceAdd<
        ArchTag, ElementAccumulator, ElementC, 1, computeLength>;

    friend struct AicFinishSync;
    friend struct AivWaitSync;

    struct AicFinishSync {
        using MatmulKernel = QuantMultiCoreSplitkMatmulTla<BlockMmad_, BlockEpilogue_, BlockScheduler_>;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>(ptr->flagAicFinishStore);
        }

        MatmulKernel *ptr;
    };

    struct AivWaitSync {
        using MatmulKernel = QuantMultiCoreSplitkMatmulTla<BlockMmad_, BlockEpilogue_, BlockScheduler_>;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE3>(ptr->flagAicFinishStore);
        }

        MatmulKernel *ptr;
    };
    static constexpr uint32_t L1_TILE_M = L1TileShape::M;
    static constexpr uint32_t L1_TILE_N = L1TileShape::N;
    static constexpr uint32_t L1_TILE_K = L1TileShape::K;

    struct Params {
        GemmCoord problemShape;

        __gm__ ElementA *ptrA;
        LayoutA layoutA;

        __gm__ ElementB *ptrB;
        LayoutB layoutB;

        __gm__ ElementScale *ptrScale;
        LayoutScale layoutScale;

        __gm__ ElementPerTokenScale *ptrPerTokenScale;
        LayoutPerTokenScale layoutPerTokenScale;

        __gm__ ElementD *ptrD;
        LayoutD layoutD;

        GM_ADDR ptrWorkspace;
        uint32_t splitkFactor = 1;

        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord problemShape_,
            GM_ADDR ptrA_, LayoutA layoutA_,
            GM_ADDR ptrB_, LayoutB layoutB_,
            GM_ADDR ptrScale_, LayoutScale layoutScale_,
            GM_ADDR ptrPerTokenScale_, LayoutPerTokenScale layoutPerTokenScale_,
            GM_ADDR ptrD_, LayoutD layoutD_,
            GM_ADDR ptrWorkspace_,
            uint32_t splitkFactor_)
            : problemShape(problemShape_),
              ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
              ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
              ptrScale(reinterpret_cast<__gm__ ElementScale *>(ptrScale_)), layoutScale(layoutScale_),
              ptrPerTokenScale(reinterpret_cast<__gm__ ElementPerTokenScale *>(ptrPerTokenScale_)),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrD(reinterpret_cast<__gm__ ElementD *>(ptrD_)), layoutD(layoutD_),
              ptrWorkspace(ptrWorkspace_),
              splitkFactor(splitkFactor_) {}
    };

    struct Arguments {
        GemmCoord problemShape;
        uint32_t aicCoreNum;

        GM_ADDR ptrA;
        GM_ADDR ptrB;
        GM_ADDR ptrScale;
        GM_ADDR ptrPerTokenScale;
        GM_ADDR ptrD;

        LayoutA layoutA;
        LayoutB layoutB;
        LayoutScale layoutScale;
        LayoutPerTokenScale layoutPerTokenScale;
        LayoutD layoutD;
    };

    static uint32_t GetSplitkFactor(uint32_t m, uint32_t n, uint32_t k, uint32_t aicCoreNum)
    {
        uint32_t splitkFactor = 2;
        uint32_t blockNum = CeilDiv(m, L1_TILE_M) * CeilDiv(n, L1_TILE_N);
        uint32_t kTileNum = CeilDiv(k, L1_TILE_K);

        if (blockNum > 0 && aicCoreNum / blockNum > 0) {
            splitkFactor = aicCoreNum / blockNum;
        }
        splitkFactor = std::min(splitkFactor, kTileNum);
        splitkFactor = std::max(splitkFactor, 1u);
        return splitkFactor;
        // return 1;
    }

    static bool CanImplement(const Arguments &args)
    {
        (void)args;
        return true;
    }

    // workspace layout:
    // [ partial workspace ][ reduced workspace ]
    static size_t GetWorkspaceSize(const Arguments &args)
    {
        uint32_t m = args.problemShape.m();
        uint32_t n = args.problemShape.n();
        uint32_t k = args.problemShape.k();
        uint32_t splitkFactor = GetSplitkFactor(m, n, k, args.aicCoreNum);

        size_t partialSize = static_cast<size_t>(m) * n * sizeof(ElementAccumulator) * splitkFactor;
        size_t reducedSize = static_cast<size_t>(m) * n * sizeof(ElementC);
        size_t totalSize = partialSize + reducedSize;

        size_t minSpaceSize = 2 * 1024 * 1024;
        return totalSize > minSpaceSize ? totalSize : minSpaceSize;
    }

    static Params ToUnderlyingArguments(const Arguments &args, uint8_t *workspace)
    {
        uint32_t splitkFactor = GetSplitkFactor(
            args.problemShape.m(), args.problemShape.n(), args.problemShape.k(), args.aicCoreNum);

        return Params{
            args.problemShape,
            args.ptrA, args.layoutA,
            args.ptrB, args.layoutB,
            args.ptrScale, args.layoutScale,
            args.ptrPerTokenScale, args.layoutPerTokenScale,
            args.ptrD, args.layoutD,
            workspace,
            splitkFactor
        };
    }

    CATLASS_DEVICE
    QuantMultiCoreSplitkMatmulTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    // ---------------- AIC: split-k partial matmul ----------------
    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        SplitkScheduler matmulBlockScheduler(
            params.problemShape,
            GemmCoord(L1_TILE_M, L1_TILE_N, L1_TILE_K),
            params.splitkFactor
        );
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(params.ptrB);

        AscendC::GlobalTensor<ElementAccumulator> gmPartial;
        gmPartial.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator *>(GetPartialWorkspace(params)));

        LayoutC layoutPartial(params.problemShape.m(), params.problemShape.n());

        if (CeilDiv(params.problemShape.m(), L1_TILE_M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (CeilDiv(params.problemShape.n(), L1_TILE_N) == 1) {
            gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            uint32_t splitkSliceIdx = matmulBlockScheduler.GetSplitkSliceIdx(loopIdx);
            GemmCoord actualBlockShape =
                matmulBlockScheduler.GetActualBlockShape(blockCoord, splitkSliceIdx);

            MatrixCoord offsetA{blockCoord.m() * L1_TILE_M, blockCoord.k() * L1_TILE_K};
            MatrixCoord offsetB{blockCoord.k() * L1_TILE_K, blockCoord.n() * L1_TILE_N};
            MatrixCoord offsetC{blockCoord.m() * L1_TILE_M, blockCoord.n() * L1_TILE_N};

            int64_t gmOffsetA = params.layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = params.layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutPartial.GetOffset(offsetC);

            size_t lenMN = static_cast<size_t>(params.problemShape.m()) * params.problemShape.n();
            gmOffsetC += static_cast<int64_t>(lenMN) * static_cast<int64_t>(splitkSliceIdx);

            blockMmad(
                gmA[gmOffsetA], params.layoutA,
                gmB[gmOffsetB], params.layoutB,
                gmPartial[gmOffsetC], layoutPartial,
                actualBlockShape
            );
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }
        // Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // ---------------- AIV: reduce + epilogue ----------------

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params)
    {
            // (void)params;
            // return;
        Catlass::Arch::CrossCoreWaitFlag(flagAicFinish);
        Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();

        // phase 1: reduce partial -> reduced
        AscendC::GlobalTensor<ElementC> gmReduced;
        AscendC::GlobalTensor<ElementAccumulator> gmWorkspacePartial;

        gmReduced.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(GetReducedWorkspace(params)));
        gmWorkspacePartial.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator *>(GetPartialWorkspace(params)));

        ReduceAdd reduceAdd(resource);
        reduceAdd(
            gmReduced,
            gmWorkspacePartial,
            static_cast<uint64_t>(params.problemShape.m()) * static_cast<uint64_t>(params.problemShape.n()),
            params.splitkFactor
        );

        AscendC::PipeBarrier<PIPE_ALL>();

        // phase 2: epilogue with normal scheduler
        EpilogueScheduler blockScheduler;
        BlockEpilogue blockEpilogue(resource);

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        LayoutC layoutC(params.problemShape.m(), params.problemShape.n());
        LayoutScale layoutScale = params.layoutScale;
        LayoutPerTokenScale layoutPerTokenScale =
            params.layoutPerTokenScale.GetTileLayout(params.problemShape.template GetCoordByAxis<0>());
        LayoutD layoutD = params.layoutD.GetTileLayout(params.problemShape.GetCoordMN());

        EpilogueParams epilogueParams{
            params.ptrScale, layoutScale,
            params.ptrPerTokenScale, layoutPerTokenScale,
            params.ptrD, layoutD
        };

        blockScheduler.Update(params.problemShape, L1TileShape::ToCoordMN());
        blockEpilogue.UpdateParams(epilogueParams);
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        GemmCoord blockShapeMNK = L1TileShape::ToCoord();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);

            auto gmBlockC = gmReduced[
                layoutC.GetOffset(blockCoordMNK.GetCoordMN() * blockShapeMNK.GetCoordMN())
            ];
            auto layoutBlockC = layoutC.GetTileLayout(actualBlockShapeMNK.GetCoordMN());

            blockEpilogue(
                blockShapeMNK,
                blockCoordMNK,
                actualBlockShapeMNK,
                gmBlockC,
                layoutBlockC
            );
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    CATLASS_HOST_DEVICE
    static size_t GetLenMN(GemmCoord const &problemShape)
    {
        return static_cast<size_t>(problemShape.m()) * problemShape.n();
    }

    CATLASS_HOST_DEVICE
    static GM_ADDR GetPartialWorkspace(Params const &params)
    {
        return params.ptrWorkspace;
    }

    CATLASS_HOST_DEVICE
    static GM_ADDR GetReducedWorkspace(Params const &params)
    {
        size_t partialBytes = GetLenMN(params.problemShape) * params.splitkFactor * sizeof(ElementAccumulator);
        return params.ptrWorkspace + partialBytes;
    }

private:
    // static constexpr Arch::FlagID FLAG_AIC_FINISH = 0;
    // Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
    // Arch::Resource<ArchTag> resource;
    static constexpr Arch::FlagID FLAG_AIC_FINISH_STORE = 0;
    static constexpr Arch::FlagID RV_FLAG_AIC_FINISH_STORE = 1;
    Arch::CrossCoreFlagWithReverse<> flagAicFinishStore{
        FLAG_AIC_FINISH_STORE, RV_FLAG_AIC_FINISH_STORE
    };
    Arch::Resource<ArchTag> resource;
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_QUANT_MULTI_CORE_SPLITK_MATMUL_TLA_HPP
