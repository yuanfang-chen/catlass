// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP
// #define CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP

// #include "catlass/catlass.hpp"
// #include "catlass/coord.hpp"
// #include "catlass/gemm_coord.hpp"
// #include "catlass/matrix_coord.hpp"
// #include "catlass/arch/resource.hpp"
// #include "catlass/arch/cross_core_sync.hpp"
// #include "catlass/gemm/kernel/padding_matmul.hpp"

// namespace Catlass::Gemm::Kernel {

// template <class PrologueA_, class PrologueB_, class BlockMmad_, 
//     class BlockEpilogue_, class BlockScheduler_, class RemovePaddingC_>
// class DynamicPaddingPerTokenMatmul {
// public:
//     using PrologueA = PrologueA_;
//     using PrologueB = PrologueB_;
//     using RemovePaddingC = RemovePaddingC_;

//     using BlockMmad = BlockMmad_;
//     using ArchTag = typename BlockMmad::ArchTag;
//     using ElementA = typename BlockMmad::ElementA;
//     using ElementB = typename BlockMmad::ElementB;
//     using ElementC = typename BlockMmad::ElementC;

//     using LayoutC = typename BlockMmad::LayoutC;

//     template<class T>
//     struct LayoutHelper {
//         using type = typename T::LayoutIn;
//     };
//     template<>
//     struct LayoutHelper<void> {
//         using type = void;
//     };

//     using LayoutA = std::conditional_t<
//         std::is_void_v<PrologueA>, typename BlockMmad::LayoutA, typename LayoutHelper<PrologueA>::type>;
//     using LayoutB = std::conditional_t<
//         std::is_void_v<PrologueB>, typename BlockMmad::LayoutB, typename LayoutHelper<PrologueB>::type>;

//     using BlockEpilogue = BlockEpilogue_;
//     using ElementScale = typename BlockEpilogue::ElementScale;
//     using LayoutScale = typename BlockEpilogue::LayoutScale;
//     using LayoutPerTokenScale = typename BlockEpilogue::LayoutPerTokenScale;

//     using BlockScheduler = BlockScheduler_;

//     /// Parameters structure
//     struct Params {
//         // Data members
//         GemmCoord problemShape;
//         GemmCoord l1TileShape;
//         GM_ADDR ptrA;
//         LayoutA layoutA;
//         GM_ADDR ptrB;
//         LayoutB layoutB;
//         GM_ADDR ptrC;
//         LayoutC layoutC;
//         GM_ADDR ptrWA;
//         GM_ADDR ptrWB;
//         GM_ADDR ptrWC;
//         GM_ADDR ptrScale;
//         LayoutScale layoutScale;
//         GM_ADDR ptrPerTokenScale;
//         LayoutPerTokenScale layoutPerTokenScale;
//         uint32_t swizzleOffset;
//         uint32_t swizzleDirection;

//         // Methods
//         CATLASS_HOST_DEVICE
//         Params()
//         {}

//         CATLASS_HOST_DEVICE
//         Params(GemmCoord const &problemShape_, GemmCoord const &l1TileShape_, GM_ADDR ptrA_, LayoutA& layoutA_,
//             GM_ADDR ptrB_, LayoutB& layoutB_, GM_ADDR ptrC_, LayoutC& layoutC_, GM_ADDR ptrWA_, GM_ADDR ptrWB_,
//             GM_ADDR ptrWC_, GM_ADDR ptrScale_, LayoutScale& layoutScale_, GM_ADDR ptrPerTokenScale_, LayoutPerTokenScale& layoutPerTokenScale_, uint32_t swizzleOffset_, uint32_t swizzleDirection_)
//             : problemShape(problemShape_), l1TileShape(l1TileShape_), ptrA(ptrA_), layoutA(layoutA_), ptrB(ptrB_),
//               layoutB(layoutB_), ptrC(ptrC_), layoutC(layoutC_), ptrWA(ptrWA_), ptrWB(ptrWB_), ptrWC(ptrWC_),
//               ptrScale(ptrScale_), layoutScale(layoutScale_), ptrPerTokenScale(ptrPerTokenScale_), layoutPerTokenScale(layoutPerTokenScale_),
//               swizzleOffset(swizzleOffset_), swizzleDirection(swizzleDirection_)
//         {}
//     };

//     // Methods
//     CATLASS_DEVICE
//     DynamicPaddingPerTokenMatmul()
//     {}

//     template <int32_t CORE_TYPE = g_coreType>
//     CATLASS_DEVICE
//     void operator()(Params const &params, Catlass::Arch::Resource<ArchTag> &resource);

//     template<>
//     CATLASS_DEVICE
//     void operator()<AscendC::AIV>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
//     {
//          if constexpr (!std::is_void_v<PrologueA>) {
//             AscendC::GlobalTensor<ElementA> gmA;
//             AscendC::GlobalTensor<ElementA> gmWA;
//             gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrA));
//             gmWA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(params.ptrWA));
//             typename BlockMmad::LayoutA layoutWA;
//             if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
//                 layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA, 512 / sizeof(ElementA));
//             } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
//                 layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA, params.l1TileShape.m(), params.l1TileShape.k());
//             } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
//                 layoutWA = PrologueA::GetWorkspaceLayout(params.layoutA);
//             }
//             PrologueA prologueA(resource);
//             prologueA(gmWA, gmA, layoutWA, params.layoutA);
//         }

//         if constexpr (!std::is_void_v<PrologueB>) {
//             AscendC::GlobalTensor<ElementB> gmB;
//             AscendC::GlobalTensor<ElementB> gmWB;
//             gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrB));
//             gmWB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(params.ptrWB));
//             typename BlockMmad::LayoutB layoutWB;
//             if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
//                 layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB, 512 / sizeof(ElementB));
//             } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
//                 layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB, params.l1TileShape.k(), params.l1TileShape.n());
//             } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
//                 layoutWB = PrologueB::GetWorkspaceLayout(params.layoutB);
//             }
//             PrologueB prologueB(resource);
//             prologueB(gmWB, gmB, layoutWB, params.layoutB);
//             // 0x0 synchronization control between AI Core
//         }
//         if constexpr (!std::is_void_v<PrologueA> || !std::is_void_v<PrologueB>) {
//             Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
//             Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishPadding);
//         }

//         if constexpr (!std::is_void_v<RemovePaddingC>) {
//             Catlass::Arch::CrossCoreWaitFlag(flagAicFinish);
//             Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
//             AscendC::GlobalTensor<ElementC> gmC;
//             AscendC::GlobalTensor<ElementC> gmWC;
//             gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrC));
//             gmWC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrWC));
//             LayoutC layoutWC = RemovePaddingC::GetWorkspaceLayout(params.layoutC, 512 / sizeof(ElementC));
//             RemovePaddingC removePaddingC(resource);
//             removePaddingC(gmC, gmWC, params.layoutC, layoutWC);
//         }

//         AscendC::PipeBarrier<PIPE_ALL>();
//     }

//     /// Executes matmul
//     template<>
//     CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params, Catlass::Arch::Resource<ArchTag> &resource)
//     {
//         if constexpr (!std::is_void_v<PrologueA> || !std::is_void_v<PrologueB>) {
//             Catlass::Arch::CrossCoreWaitFlag(flagAivFinishPadding);
//         }

//         BlockScheduler matmulBlockScheduler(params.problemShape,
//             MakeCoord(params.l1TileShape.m(), params.l1TileShape.n()), params.swizzleOffset, params.swizzleDirection);
//         uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

//         typename BlockMmad::LayoutA layoutA;
//         typename BlockMmad::LayoutB layoutB;
//         typename BlockMmad::LayoutC layoutC;

//         // Represent the full gm
//         AscendC::GlobalTensor<ElementScale> gmScale;
//         gmScale.SetGlobalBuffer((__gm__ ElementScale *)params.ptrScale);
//         LayoutScale layoutScale = params.layoutScale;

//         AscendC::GlobalTensor<ElementA> gmA;
//         if constexpr (std::is_void_v<PrologueA>) {
//             gmA.SetGlobalBuffer((__gm__ ElementA *)params.ptrA);
//             layoutA = params.layoutA;
//         } else {
//             gmA.SetGlobalBuffer((__gm__ ElementA *)params.ptrWA);
//             if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
//                 layoutA = PrologueA::GetWorkspaceLayout(params.layoutA, 512 / sizeof(ElementA));
//             } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
//                 layoutA = PrologueA::GetWorkspaceLayout(params.layoutA, params.l1TileShape.m(), params.l1TileShape.k());
//             } else if constexpr (PrologueA::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
//                 layoutA = PrologueA::GetWorkspaceLayout(params.layoutA);
//             }
//         }
//         AscendC::GlobalTensor<ElementB> gmB;
//         if constexpr (std::is_void_v<PrologueB>) {
//             gmB.SetGlobalBuffer((__gm__ ElementB *)params.ptrB);
//             layoutB = params.layoutB;
//         } else {
//             gmB.SetGlobalBuffer((__gm__ ElementB *)params.ptrWB);
//             if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_ND) {
//                 layoutB = PrologueB::GetWorkspaceLayout(params.layoutB, 512 / sizeof(ElementB));
//             } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_BLOCK_ND) {
//                 layoutB = PrologueB::GetWorkspaceLayout(params.layoutB, params.l1TileShape.k(), params.l1TileShape.n());
//             } else if constexpr (PrologueB::paddingTag == Catlass::Gemm::Kernel::PaddingTag::PADDING_NZ) {
//                 layoutB = PrologueB::GetWorkspaceLayout(params.layoutB);
//             }
//         }
//         AscendC::GlobalTensor<ElementC> gmC;
//         if constexpr (std::is_void_v<RemovePaddingC>) {
//             gmC.SetGlobalBuffer((__gm__ ElementC *)params.ptrC);
//             layoutC = params.layoutC;
//         } else {
//             gmC.SetGlobalBuffer((__gm__ ElementC *)params.ptrWC);
//             layoutC = RemovePaddingC::GetWorkspaceLayout(params.layoutC, 512 / sizeof(ElementC));
//         }

//         BlockMmad blockMmad(params.l1TileShape, resource);

//         GemmCoord blockCoord;
//         GemmCoord actualBlockShape;
//         GemmCoord nextBlockCoord;
//         GemmCoord actualBlockShapeNext;

//         for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {

//             bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
//             if (isFirstBlock) {
//                 blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
//                 actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);
//             } else {
//                 blockCoord = nextBlockCoord;
//                 actualBlockShape = actualBlockShapeNext;
//             }

//             bool hasNextBlock = false;
//             if (loopIdx + AscendC::GetBlockNum() < coreLoops) {
//                 hasNextBlock = true;
//                 nextBlockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx + AscendC::GetBlockNum());
//                 actualBlockShapeNext = matmulBlockScheduler.GetActualBlockShape(nextBlockCoord);
//             }

//             // Compute initial location in logical coordinates
//             MatrixCoord coordA{blockCoord.m() * params.l1TileShape.m(), blockCoord.k() * params.l1TileShape.k()};
//             MatrixCoord coordB{blockCoord.k() * params.l1TileShape.k(), blockCoord.n() * params.l1TileShape.n()};
//             MatrixCoord coordC{blockCoord.m() * params.l1TileShape.m(), blockCoord.n() * params.l1TileShape.n()};
//             int64_t gmOffsetScale = static_cast<int64_t>(blockCoord.n() * params.l1TileShape.n());
//             int64_t gmOffsetA = layoutA.GetOffset(coordA);
//             int64_t gmOffsetB = layoutB.GetOffset(coordB);
//             int64_t gmOffsetC = layoutC.GetOffset(coordC);

//             MatrixCoord coordNextA{
//                 nextBlockCoord.m() * params.l1TileShape.m(), nextBlockCoord.k() * params.l1TileShape.k()};
//             MatrixCoord coordNextB{
//                 nextBlockCoord.k() * params.l1TileShape.k(), nextBlockCoord.n() * params.l1TileShape.n()};
//             int64_t gmOffsetNextA = layoutA.GetOffset(coordNextA);
//             int64_t gmOffsetNextB = layoutB.GetOffset(coordNextB);

//             // Compute block-scoped matrix multiply-add
//             blockMmad(
//                 gmScale[gmOffsetScale], layoutScale, 
//                 gmA[gmOffsetA], layoutA,
//                 gmB[gmOffsetB], layoutB,
//                 gmC[gmOffsetC], layoutC,
//                 gmA[gmOffsetNextA],
//                 gmB[gmOffsetNextB],
//                 actualBlockShape,
//                 actualBlockShapeNext, 
//                 isFirstBlock,
//                 hasNextBlock
//             );
//         }
//         if constexpr (!std::is_void_v<RemovePaddingC>) {
//             Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinish);
//         }
//         AscendC::PipeBarrier<PIPE_ALL>();
//     }
// private:
//     static constexpr Arch::FlagID FLAG_AIV_FINISH_STORE = 0;
//     Arch::CrossCoreFlag flagAivFinishPadding{FLAG_AIV_FINISH_STORE};
//     static constexpr Arch::FlagID FLAG_AIC_FINISH = 1;
//     Arch::CrossCoreFlag flagAicFinish{FLAG_AIC_FINISH};
// };

// }  // namespace Catlass::Gemm::Kernel

// #endif  // CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP

/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP
#define CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP

#include <iostream>

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg{Catlass::L2_OFFSET};

namespace Catlass::Gemm::Kernel {

template <
    class BlockMmad_,
    class BlockEpilogue_,
    class BlockScheduler_,
    uint32_t WORKSPACE_STAGES_,
    class ElementScale_,
    class LayoutScale_
>
class DynamicPaddingPerTokenMatmul {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementScale = ElementScale_;
    using LayoutScale = LayoutScale_;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;
    using ElementAccumulator = typename BlockMmad::ElementAccumulator;

    using BlockEpilogue = BlockEpilogue_;
    using ElementPerTokenScale = typename BlockEpilogue::ElementPerTokenScale;
    using LayoutPerTokenScale = typename BlockEpilogue::LayoutPerTokenScale;
    using ElementD = typename BlockEpilogue::ElementD;
    using LayoutD = typename BlockEpilogue::LayoutD;
    using EpilogueParams = typename BlockEpilogue::Params;

    using BlockScheduler = BlockScheduler_;

    using EpilogueTileShape = typename BlockEpilogue::TileShape;
    static_assert(
        L1TileShape::N == EpilogueTileShape::COLUMN,
        "l1TileShape::N must be equal to EpilogueTileShape::COLUMN"
    );
    
    static constexpr uint32_t WORKSPACE_STAGES = WORKSPACE_STAGES_;

    /// Parameters structure
    struct Params {
        // Data members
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

        // Methods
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
            GM_ADDR ptrWorkspace_
        ) : problemShape(problemShape_),
            ptrA(reinterpret_cast<__gm__ ElementA *>(ptrA_)), layoutA(layoutA_),
            ptrB(reinterpret_cast<__gm__ ElementB *>(ptrB_)), layoutB(layoutB_),
            ptrScale(reinterpret_cast<__gm__ ElementScale *>(ptrScale_)), layoutScale(layoutScale_),
            ptrPerTokenScale(reinterpret_cast<__gm__ ElementPerTokenScale *>(ptrPerTokenScale_)),
            layoutPerTokenScale(layoutPerTokenScale_),
            ptrD(reinterpret_cast<__gm__ ElementD *>(ptrD_)), layoutD(layoutD_),
            ptrWorkspace(ptrWorkspace_)
        {
        }
    };

    struct Arguments {
        GemmCoord problemShape;
        uint32_t aicCoreNum;
        uint8_t *ptrA;
        LayoutA layoutA;
        uint8_t *ptrB;
        LayoutB layoutB;
        uint8_t *ptrScale;
        LayoutScale layoutScale;
        uint8_t *ptrPerTokenScale;
        LayoutPerTokenScale layoutPerTokenScale;
        uint8_t *ptrD;
        LayoutD layoutD;
    };

    static bool CanImplement(const Arguments &args)
    {
        uint32_t n = args.problemShape.n();
        uint32_t k = args.problemShape.k();

        bool isValid = true;
        if constexpr (std::is_same_v<LayoutB, layout::zN>) {
            isValid = (k % 16 == 0 && n % 64 == 0);
            if (!isValid) {
                std::cerr << "matmulOp cannot be implemented, " <<
                    "please mind that n must be divisible by 64 " << 
                    "while k must be divisible by 16" << std::endl; 
            }
        }

        if constexpr (std::is_same_v<LayoutB, layout::nZ>) {
            isValid = (k % 64 == 0 && n % 16 == 0);
            if (!isValid) {
                std::cerr << "matmulOp cannot be implemented, " <<
                    "please mind that k must be divisible by 64 " << 
                    "while n must be divisible by 16" << std::endl;
            }
        }

        return isValid;
    }

    static size_t GetWorkspaceSize(const Arguments &args)
    {
        size_t lenWorkspace = static_cast<size_t>(L1TileShape::M) * L1TileShape::N *
            args.aicCoreNum * WORKSPACE_STAGES;
        size_t sizeWorkspace = lenWorkspace * sizeof(ElementC);
        return sizeWorkspace;
    }

    static Params ToUnderlyingArguments(const Arguments &args, uint8_t *workspace)
    {
        Params params{args.problemShape,
            args.ptrA, args.layoutA,
            args.ptrB, args.layoutB,
            args.ptrScale, args.layoutScale,
            args.ptrPerTokenScale, args.layoutPerTokenScale,
            args.ptrD, args.layoutD, workspace};
        return params;
    }

    // Methods
    CATLASS_DEVICE
    DynamicPaddingPerTokenMatmul()
    {
        Arch::FlagID flagId = 0;
        for (uint32_t stageId = 0; stageId < WORKSPACE_STAGES; ++stageId) {
            flagAicFinishStoreList[stageId] = Arch::CrossCoreFlag(flagId++);
            flagAivFinishComputeList[stageId] = Arch::CrossCoreFlag(flagId++);
            aicWaitFuncList[stageId] = {this, stageId};
            aicSetFuncList[stageId] = {this, stageId};
        }
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE
    void operator()(Params const &params);

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIC>(Params const &params)
    {
        BlockScheduler blockScheduler;
        BlockMmad blockMmad(resource);

        AscendC::GlobalTensor<ElementScale> gmScale;
        gmScale.SetGlobalBuffer(params.ptrScale);
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(params.ptrB);
        AscendC::GlobalTensor<ElementC> gmC;

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrWorkspace));
        auto layoutC = layout::RowMajor{L1TileShape::M * coreNum * WORKSPACE_STAGES, L1TileShape::N};

        uint32_t stageId = 0;
        uint32_t stageUsed = 0;
        uint32_t currentM = params.problemShape.m();
        GemmCoord inProblemShape{currentM, params.problemShape.n(), params.problemShape.k()};

        LayoutScale layoutScale = params.layoutScale;
        LayoutA layoutA = params.layoutA.GetTileLayout(inProblemShape.GetCoordMK());
        LayoutB layoutB = params.layoutB;

        blockScheduler.Update(inProblemShape, MakeCoord(L1TileShape::M, L1TileShape::N));
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        if (CeilDiv(currentM, L1TileShape::M) == 1) {
            gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        // Loop through the matmul of each groupIdx
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            // Compute block location
            GemmCoord blockCoord = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = blockScheduler.GetActualBlockShape(blockCoord);

            Callback callbackBeforeFixpipe{};
            if (stageUsed == WORKSPACE_STAGES) {
                callbackBeforeFixpipe = MakeCallback(&aicWaitFuncList[stageId]);
            } else {
                ++stageUsed;
            }
            Callback callbackAfterFixpipe = MakeCallback(&aicSetFuncList[stageId]);

            // Compute initial location in logical coordinates
            MatrixCoord offsetA{blockCoord.m() * L1TileShape::M, blockCoord.k() * L1TileShape::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape::K, blockCoord.n() * L1TileShape::N};
            MatrixCoord offsetC{(stageId * coreNum + coreIdx) * L1TileShape::M, 0};
            int64_t gmOffsetScale = static_cast<int64_t>(blockCoord.n() * L1TileShape::N);
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);

            // Compute block-scoped matrix multiply-add
            if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
                blockMmad(
                    gmScale[gmOffsetScale], layoutScale,
                    gmA[gmOffsetA], layoutA,
                    gmB[gmOffsetB], layoutB,
                    gmC[gmOffsetC], layoutC,
                    actualBlockShape,
                    callbackBeforeFixpipe, callbackAfterFixpipe
                );
            } else {
                callbackBeforeFixpipe();
                blockMmad(
                    gmScale[gmOffsetScale], layoutScale,
                    gmA[gmOffsetA], layoutA,
                    gmB[gmOffsetB], layoutB,
                    gmC[gmOffsetC], layoutC,
                    actualBlockShape
                );
                callbackAfterFixpipe();
            }

            stageId = (stageId + 1 < WORKSPACE_STAGES) ? (stageId + 1) : 0;
        }

        if constexpr (BlockMmad::DispatchPolicy::ASYNC) {
            blockMmad.SynchronizeBlock();
        }

        while (stageUsed > 0) {
            uint32_t aivComputeStageId = (stageId >= stageUsed) ?
                (stageId - stageUsed) : (stageId + WORKSPACE_STAGES - stageUsed);
            Arch::CrossCoreWaitFlag(flagAivFinishComputeList[aivComputeStageId]);
            --stageUsed;
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE
    void operator()<AscendC::AIV>(Params const &params)
    {
        BlockScheduler blockScheduler;
        BlockEpilogue blockEpilogue(resource);

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();

        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(params.ptrWorkspace));
        auto layoutC = layout::RowMajor{L1TileShape::M * coreNum * WORKSPACE_STAGES, L1TileShape::N};

        uint32_t stageId = 0;
        uint32_t startCoreIdx = 0;

        GemmCoord problemShape{params.problemShape.m(), params.problemShape.n(), params.problemShape.k()};

        LayoutPerTokenScale layoutPerTokenScale =
            params.layoutPerTokenScale.GetTileLayout(problemShape.template GetCoordByAxis<0>());
        LayoutD layoutD = params.layoutD.GetTileLayout(problemShape.GetCoordMN());

        EpilogueParams epilogueParams{
            params.ptrPerTokenScale, layoutPerTokenScale,
            params.ptrD, layoutD
        };

        blockScheduler.Update(problemShape, L1TileShape::ToCoordMN());
        blockEpilogue.UpdateParams(epilogueParams);
        uint32_t coreLoops = blockScheduler.GetCoreLoops();

        GemmCoord blockShapeMNK = L1TileShape::ToCoord();
        for (uint32_t loopIdx = coreIdx; loopIdx < coreLoops; loopIdx += coreNum) {
            GemmCoord blockCoordMNK = blockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShapeMNK = blockScheduler.GetActualBlockShape(blockCoordMNK);

            MatrixCoord offsetC{(stageId * coreNum + coreIdx) * L1TileShape::M, 0};
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);
            auto gmBlockC = gmC[gmOffsetC];
            auto layoutBlockC = layoutC.GetTileLayout(actualBlockShapeMNK.GetCoordMN());

            Arch::CrossCoreWaitFlag(flagAicFinishStoreList[stageId]);
            blockEpilogue(blockShapeMNK, blockCoordMNK, actualBlockShapeMNK, gmBlockC, layoutBlockC);
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishComputeList[stageId]);

            stageId = (stageId + 1 < WORKSPACE_STAGES) ? (stageId + 1) : 0;
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    friend struct AicWaitFunc;
    friend struct AicSetFunc;

    struct AicWaitFunc {
        using MatmulKernel = DynamicPaddingPerTokenMatmul<BlockMmad, BlockEpilogue, BlockScheduler,
            WORKSPACE_STAGES, ElementScale, LayoutScale>;

        CATLASS_DEVICE
        AicWaitFunc() = default;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreWaitFlag(ptr->flagAivFinishComputeList[stageId]);
        }

        MatmulKernel *ptr{nullptr};
        uint32_t stageId;
    };

    struct AicSetFunc {
        using MatmulKernel = DynamicPaddingPerTokenMatmul<BlockMmad, BlockEpilogue, BlockScheduler,
            WORKSPACE_STAGES, ElementScale, LayoutScale>;

        CATLASS_DEVICE
        AicSetFunc() = default;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(ptr->flagAicFinishStoreList[stageId]);
        }

        MatmulKernel *ptr{nullptr};
        uint32_t stageId;
    };

    Arch::CrossCoreFlag flagAicFinishStoreList[WORKSPACE_STAGES];
    Arch::CrossCoreFlag flagAivFinishComputeList[WORKSPACE_STAGES];

    AicWaitFunc aicWaitFuncList[WORKSPACE_STAGES];
    AicSetFunc aicSetFuncList[WORKSPACE_STAGES];
    Arch::Resource<ArchTag> resource;
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_DYNAMIC_PADDING_PER_TOKEN_MATMUL_HPP