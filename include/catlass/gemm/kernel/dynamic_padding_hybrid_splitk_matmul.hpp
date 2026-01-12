/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_HYBRID_SPLITK_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_HYBRID_SPLITK_MATMUL_HPP

#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/kernel/padding_matmul.hpp"
#include "catlass/gemm/kernel/splitk_matmul.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Gemm::Kernel {

template <
    class PrologueA_,
    class PrologueB_,
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    class RemovePaddingNDReduceAddC_>
class DynamicPaddingHybridSplitkMatmul {
public:
    using PrologueA = PrologueA_;
    using PrologueB = PrologueB_;
    using RemovePaddingNDReduceAddC = RemovePaddingNDReduceAddC_;

    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using ElementA = typename BlockMmad::ElementA;
    using ElementB = typename BlockMmad::ElementB;

    template <class T>
    struct LayoutHelper {
        using type = typename T::LayoutIn;
    };
    template <>
    struct LayoutHelper<void> {
        using type = void;
    };

    using LayoutA = std::
        conditional_t<std::is_void_v<PrologueA>, typename BlockMmad::LayoutA, typename LayoutHelper<PrologueA>::type>;
    using LayoutB = std::
        conditional_t<std::is_void_v<PrologueB>, typename BlockMmad::LayoutB, typename LayoutHelper<PrologueB>::type>;

    template <class T>
    struct ElementHelper {
        using ElementC = typename T::ElementOut;
    };
    template <>
    struct ElementHelper<void> {
        using ElementC = typename BlockMmad::ElementC;
    };
    using ElementAccumulator = typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using ElementC = typename ElementHelper<RemovePaddingNDReduceAddC>::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    using BlockScheduler = BlockScheduler_;

    /// Parameters structure
    struct Params {
        // Data members
        GemmCoord problemShape;
        GemmCoord l1TileShape;
        GemmCoord l0TileShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrC;
        LayoutC layoutC;
        GM_ADDR ptrWA;
        GM_ADDR ptrWB;
        GM_ADDR ptrWC;
        uint32_t swizzleOffset;
        uint32_t swizzleDirection;
        uint32_t splitkFactor;
        uint32_t m1Factor;
        uint32_t n1Factor;

        // Methods
        CATLASS_HOST_DEVICE
        Params()
        {
        }

        CATLASS_HOST_DEVICE
        Params(
            GemmCoord const &problemShape_,
            GemmCoord const &l1TileShape_,
            GemmCoord const &l0TileShape_,
            GM_ADDR ptrA_,
            LayoutA &layoutA_,
            GM_ADDR ptrB_,
            LayoutB &layoutB_,
            GM_ADDR ptrC_,
            LayoutC &layoutC_,
            GM_ADDR ptrWA_,
            GM_ADDR ptrWB_,
            GM_ADDR ptrWC_,
            uint32_t swizzleOffset_,
            uint32_t swizzleDirection_,
            uint32_t splitkFactor_,
            uint32_t m1Factor_,
            uint32_t n1Factor_
        )
            : problemShape(problemShape_)
            , l1TileShape(l1TileShape_)
            , l0TileShape(l0TileShape_)
            , ptrA(ptrA_)
            , layoutA(layoutA_)
            , ptrB(ptrB_)
            , layoutB(layoutB_)
            , ptrC(ptrC_)
            , layoutC(layoutC_)
            , ptrWA(ptrWA_)
            , ptrWB(ptrWB_)
            , ptrWC(ptrWC_)
            , swizzleOffset(swizzleOffset_)
            , swizzleDirection(swizzleDirection_)
            , splitkFactor(splitkFactor_)
            , m1Factor(m1Factor_)
            , n1Factor(n1Factor_)
        {}
    };

    // Methods
    CATLASS_DEVICE
    DynamicPaddingHybridSplitkMatmul() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
    {
        uint32_t aiCoreIdx;
        if ASCEND_IS_AIC {
            aiCoreIdx = AscendC::GetBlockIdx(); // cube:0-23
        } else if ASCEND_IS_AIV {
            aiCoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum(); // vec:0-47 -> 0-23
        }

        typename BlockMmad::LayoutA layoutA;
        typename BlockMmad::LayoutB layoutB;
        typename BlockMmad::LayoutC layoutWC;

        // AIV padding matrix A/B
        AscendC::GlobalTensor<ElementA> gmA, gmWA;
        AscendC::GlobalTensor<ElementB> gmB, gmWB;
        if constexpr (std::is_void_v<PrologueA>) {
            layoutA = params.layoutA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
        } else {
            typename BlockMmad::LayoutA layoutWA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
            gmWA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrWA));
            if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
                layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA, 512 / sizeof(ElementA));
            } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
                layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA, params.l1TileShape.m(), params.l1TileShape.k());
            } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
                layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA);
            }

            if ASCEND_IS_AIV {
                PrologueA prologueA(resource);
                prologueA(gmWA, gmA, layoutWA, params.layoutA);
            } else if ASCEND_IS_AIC {
                layoutA = layoutWA;
                gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrWA)); // after padding set gmA to gmWA
            }
        }
        if constexpr (std::is_void_v<PrologueB>) {
            layoutB = params.layoutB;
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
        } else {
            typename BlockMmad::LayoutB layoutWB;
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
            gmWB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWB));
            if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
                layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB, 512 / sizeof(ElementB));
            } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
                layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB, params.l1TileShape.k(), params.l1TileShape.n());
            } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
                layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB);
            }

            if ASCEND_IS_AIV {
                PrologueB prologueB(resource);
                prologueB(gmWB, gmB, layoutWB, params.layoutB);
            } else if ASCEND_IS_AIC {
                gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWB)); // after padding set gmB to gmWB
                layoutB = layoutWB;
            }
        }
        // matrix C
        AscendC::GlobalTensor<ElementAccumulator> gmWC;
        AscendC::GlobalTensor<ElementC> gmC;
        gmWC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementAccumulator *>(params.ptrWC));
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
        if constexpr (RemovePaddingNDReduceAddC::paddingTag == Catlass::Gemm::Kernel::PaddingTag::NO_PADDING) {
            layoutWC = params.layoutC;
        } else if constexpr (RemovePaddingNDReduceAddC::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
            layoutWC = RemovePaddingNDReduceAddC::GetWorkspaceLayout(params.layoutC, 512 / sizeof(ElementAccumulator));
        }
        uint64_t gmWcSliceSize = layoutWC.Capacity();

        // wait padding A/B finished
        if constexpr (!std::is_void_v<PrologueA> || !std::is_void_v<PrologueB>) {
            if ASCEND_IS_AIV {
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishPadding);
            } else if ASCEND_IS_AIC {
                Catlass::Arch::CrossCoreWaitFlag(flagAivFinishPadding);
            }
        }

        BlockMmad blockMmad(params.l1TileShape, params.l0TileShape, resource);

        uint32_t k1Cnt = CeilDiv(params.problemShape.k(), params.l1TileShape.k());
        // actual splitkFactor, WARN: user should ensure valid input splitkFactor <= k1Cnt
        uint32_t splitkFactor = (params.splitkFactor >= k1Cnt) ? k1Cnt : params.splitkFactor;

        GemmCoord logicTile{params.l1TileShape.m() * params.m1Factor, params.l1TileShape.n() * params.n1Factor, params.l1TileShape.k()};
        BlockScheduler matmulBlockScheduler(params.problemShape, logicTile, splitkFactor, params.swizzleOffset, params.swizzleDirection);
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        GemmCoord logicBlockCoord, nextLogicBlockCoord;
        GemmCoord logicBlockShape, nextLogicBlockShape;
        GemmCoord offsetCoord, nextOffsetCoord;

        if ASCEND_IS_AIC {
            for (uint32_t loopIdx = aiCoreIdx; loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
                bool isFirstLogicBlock = (loopIdx == aiCoreIdx);
                uint32_t splitkSliceIdx = matmulBlockScheduler.GetSplitkSliceIdx(loopIdx);
                if (isFirstLogicBlock) {
                    logicBlockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
                    logicBlockShape = matmulBlockScheduler.GetActualBlockShape(logicBlockCoord, splitkSliceIdx);
                    offsetCoord = GemmCoord{
                        logicBlockCoord.m() * params.m1Factor, logicBlockCoord.n() * params.n1Factor,
                        matmulBlockScheduler.GetKIdxBySplitkSliceIdx(splitkSliceIdx)};
                } else {
                    logicBlockCoord = nextLogicBlockCoord;
                    logicBlockShape = nextLogicBlockShape;
                    offsetCoord = nextOffsetCoord;
                }

                bool hasNextLogicBlock = (loopIdx + AscendC::GetBlockNum() < coreLoops);
                if (hasNextLogicBlock) {
                    nextLogicBlockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx + AscendC::GetBlockNum());
                    uint32_t nextSplitkSliceIdx = matmulBlockScheduler.GetSplitkSliceIdx(loopIdx + AscendC::GetBlockNum());
                    nextLogicBlockShape = matmulBlockScheduler.GetActualBlockShape(nextLogicBlockCoord, nextSplitkSliceIdx);
                    nextOffsetCoord = GemmCoord{
                        nextLogicBlockCoord.m() * params.m1Factor, nextLogicBlockCoord.n() * params.n1Factor,
                        matmulBlockScheduler.GetKIdxBySplitkSliceIdx(nextSplitkSliceIdx)};
                }

                GemmCoord innerLoopsMNK = CeilDiv(logicBlockShape, params.l1TileShape);
                uint32_t innerLoops = innerLoopsMNK.m() * innerLoopsMNK.n() * innerLoopsMNK.k();

                GemmCoord innerCoord;
                GemmCoord blockCoord, nextBlockCoord; // actual blockCoord for mmad
                GemmCoord actualBlockShape, nextActualBlockShape; // actual blockShape for mmad

                bool reuseL1A = (params.m1Factor <= params.n1Factor);
                auto GetInnerCoord = [](const GemmCoord &innerLoopsMNK, uint32_t innerLoopIdx, bool reuseL1A) {
                    uint32_t mIdx, nIdx, kIdx;
                    if (reuseL1A) {
                        nIdx = innerLoopIdx % innerLoopsMNK.n();
                        kIdx = (innerLoopIdx / innerLoopsMNK.n()) % innerLoopsMNK.k();
                        mIdx = innerLoopIdx / (innerLoopsMNK.n() * innerLoopsMNK.k());
                    } else {
                        mIdx = innerLoopIdx % innerLoopsMNK.m();
                        kIdx = (innerLoopIdx / innerLoopsMNK.m()) % innerLoopsMNK.k();
                        nIdx = innerLoopIdx / (innerLoopsMNK.m() * innerLoopsMNK.k());
                    }
                    return GemmCoord {mIdx, nIdx, kIdx};
                };
                // Get actual block shape for mmad
                auto GetActualBlockShape = [](const GemmCoord &problemShape, const GemmCoord &l1TileShape, const GemmCoord &blockCoord) {
                    GemmCoord loopsMNK = CeilDiv(problemShape, l1TileShape);
                    uint32_t mActual = (blockCoord.m() == (loopsMNK.m() - 1)) ? 
                        (problemShape.m() - blockCoord.m() * l1TileShape.m()) : l1TileShape.m();
                    uint32_t nActual = (blockCoord.n() == (loopsMNK.n() - 1)) ? 
                        (problemShape.n() - blockCoord.n() * l1TileShape.n()) : l1TileShape.n();
                    uint32_t kActual = (blockCoord.k() == (loopsMNK.k() - 1)) ? 
                        (problemShape.k() - blockCoord.k() * l1TileShape.k()) : l1TileShape.k();
                    return GemmCoord{mActual, nActual, kActual};
                };

                for (uint32_t innerLoopIdx = 0; innerLoopIdx < innerLoops; innerLoopIdx++) {
                    innerCoord = GetInnerCoord(innerLoopsMNK, innerLoopIdx, reuseL1A);
                    blockCoord = offsetCoord + innerCoord;
                    actualBlockShape = GetActualBlockShape(params.problemShape, params.l1TileShape, blockCoord);

                    if (innerLoopIdx < innerLoops - 1) {
                        nextBlockCoord = offsetCoord + GetInnerCoord(innerLoopsMNK, innerLoopIdx + 1, reuseL1A);
                    } else {
                        nextBlockCoord = nextOffsetCoord;
                    }
                    nextActualBlockShape = GetActualBlockShape(params.problemShape, params.l1TileShape, nextBlockCoord);

                    bool needLoadNextA = false, needLoadNextB = false;
                    if (hasNextLogicBlock || (innerLoopIdx < innerLoops - 1)) {
                        needLoadNextA = (blockCoord.k() != nextBlockCoord.k()) || (blockCoord.m() != nextBlockCoord.m());
                        needLoadNextB = (blockCoord.k() != nextBlockCoord.k()) || (blockCoord.n() != nextBlockCoord.n());
                    }

                    // Compute initial location in logical coordinates
                    MatrixCoord coordA{blockCoord.m() * params.l1TileShape.m(), blockCoord.k() * params.l1TileShape.k()};
                    MatrixCoord coordB{blockCoord.k() * params.l1TileShape.k(), blockCoord.n() * params.l1TileShape.n()};
                    MatrixCoord coordC{blockCoord.m() * params.l1TileShape.m(), blockCoord.n() * params.l1TileShape.n()};
                    int64_t gmOffsetA = layoutA.GetOffset(coordA);
                    int64_t gmOffsetB = layoutB.GetOffset(coordB);
                    int64_t gmOffsetWC = layoutWC.GetOffset(coordC) + splitkSliceIdx * gmWcSliceSize;

                    MatrixCoord coordNextA{nextBlockCoord.m() * params.l1TileShape.m(), nextBlockCoord.k() * params.l1TileShape.k()};
                    MatrixCoord coordNextB{nextBlockCoord.k() * params.l1TileShape.k(), nextBlockCoord.n() * params.l1TileShape.n()};
                    int64_t gmOffsetNextA = layoutA.GetOffset(coordNextA);
                    int64_t gmOffsetNextB = layoutB.GetOffset(coordNextB);

                    bool isAtomicAdd = (innerCoord.k() > 0);

                    // Compute block-scoped matrix multiply-add
                    blockMmad(gmA[gmOffsetA],
                        layoutA,
                        gmB[gmOffsetB],
                        layoutB,
                        gmWC[gmOffsetWC],
                        layoutWC,
                        gmA[gmOffsetNextA],
                        gmB[gmOffsetNextB],
                        actualBlockShape,
                        nextActualBlockShape,
                        needLoadNextA,
                        needLoadNextB,
                        isAtomicAdd);
                } // end inner loop
            } // end logic block loop

            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
            AscendC::SetAtomicNone();
        } else if ASCEND_IS_AIV {
            Catlass::Arch::CrossCoreWaitFlag(flagAicFinish);
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();

            RemovePaddingNDReduceAddC removePaddingNDReduceAddC(resource);
            removePaddingNDReduceAddC(gmC, gmWC, params.layoutC, layoutWC, params.splitkFactor);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr Arch::FlagID FLAG_AIV_FINISH_STORE = 0;
    Arch::CrossCoreFlag flagAivFinishPadding{FLAG_AIV_FINISH_STORE};
    static constexpr Arch::FlagID FLAG_AIC_FINISH = 1;
    Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_HYBRID_SPLITK_MATMUL_HPP