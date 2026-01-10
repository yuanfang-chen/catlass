/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"

#include "kernel_common.hpp"

using namespace Catlass;

/*
This example demonstrates how to compute mla.
*/
template <
    class ArchTag_,
    class L1TileShape_,
    class ElementQ_,
    class LayoutQ_,
    class ElementK_,
    class LayoutK_,
    class ElementS_,
    class LayoutS_,
    class ElementP_,
    class LayoutP_,
    class ElementV_,
    class LayoutV_,
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
public:
    using ArchTag = ArchTag_;
    using L1TileShape = L1TileShape_;
    using ElementQ = ElementQ_;
    using LayoutQ = LayoutQ_;
    using ElementK = ElementK_;
    using LayoutK = LayoutK_;
    using ElementS = ElementS_;
    using LayoutS = LayoutS_;
    using ElementP = ElementP_;
    using LayoutP = LayoutP_;
    using ElementV = ElementV_;
    using LayoutV = LayoutV_;

    using ElementMask = half;

    using ElementO = typename EpilogueMLARescaleO::ElementOutput;
    using LayoutO = typename EpilogueMLARescaleO::LayoutOutput;

    using ElementOTmp = typename EpilogueMLARescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueMLARescaleO::LayoutInput;

    using ElementUpdate = typename EpilogueMLARescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueMLARescaleO::LayoutUpdate;

    static constexpr uint32_t KV_SPLIT_MAX = EpilogueMLAFDRescaleO::KV_SPLIT_MAX;
    static constexpr uint32_t HEADS_PROCESS_MAX = EpilogueMLAFDRescaleO::HEADS_PROCESS_MAX;
    static constexpr uint32_t COMPUTE_ELE_NUM = EpilogueMLAFDRescaleO::COMPUTE_ELE_NUM;

    // Tile API types for BlockMmadQK (opened)
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using TileCopyQK = Gemm::Tile::TileCopy<ArchTag, QType, KType, SType>;
    using TileMmadQK = Gemm::Tile::TileMmad<ArchTag, QType, KType, void>;  // BiasType is void for QK
    
    //  copy操作类型
    using CopyGmToL1AQK = typename TileCopyQK::CopyGmToL1A;
    using CopyGmToL1BQK = typename TileCopyQK::CopyGmToL1B;
    using CopyL1ToL0AQK = typename TileCopyQK::CopyL1ToL0A;
    using CopyL1ToL0BQK = typename TileCopyQK::CopyL1ToL0B;
    using CopyL0CToGmQK = typename TileCopyQK::CopyL0CToGm;
    
    // 累加器类型和layout类型
    using ElementAccumulatorQK =
        typename Gemm::helper::ElementAccumulatorSelector<ElementQ, ElementK>::ElementAccumulator;
    using LayoutAInL1QK = typename CopyL1ToL0AQK::LayoutSrc;
    using LayoutBInL1QK = typename CopyL1ToL0BQK::LayoutSrc;
    using LayoutAInL0QK = typename CopyL1ToL0AQK::LayoutDst;
    using LayoutBInL0QK = typename CopyL1ToL0BQK::LayoutDst;
    using LayoutCInL0QK = layout::zN;

    // 辅助类
    using L1AAlignHelperQK = Gemm::helper::L1AlignHelper<ElementQ, LayoutQ>;
    using L1BAlignHelperQK = Gemm::helper::L1AlignHelper<ElementK, LayoutK>;
    
    // 避免冲突
    static constexpr uint32_t STAGES_QK = 2;
    static constexpr uint32_t L1A_SIZE_QK = L1TileShape::M * L1TileShape::K * sizeof(ElementQ);
    static constexpr uint32_t L1B_SIZE_QK = L1TileShape::N * L1TileShape::K * sizeof(ElementK);
    static constexpr uint32_t L0A_SIZE_QK = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE_QK = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE_QK = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE_QK = L0A_SIZE_QK / STAGES_QK;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE_QK = L0B_SIZE_QK / STAGES_QK;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE_QK = L0C_SIZE_QK / STAGES_QK;
    static constexpr uint32_t EMBED_SPLIT_SIZE_QK = 128;
    static constexpr uint32_t EMBED_SPLIT_LOOP_QK = 5;

    // Tile API types for BlockMmadPV (opened)
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using TileCopyPV = Gemm::Tile::TileCopy<ArchTag, PType, VType, OTmpType>;
    using TileMmadPV = Gemm::Tile::TileMmad<ArchTag, PType, VType, void>;  // BiasType is void for PV
    
    // Copy操作类型
    using CopyGmToL1APV = typename TileCopyPV::CopyGmToL1A;
    using CopyGmToL1BPV = typename TileCopyPV::CopyGmToL1B;
    using CopyL1ToL0APV = typename TileCopyPV::CopyL1ToL0A;
    using CopyL1ToL0BPV = typename TileCopyPV::CopyL1ToL0B;
    using CopyL0CToGmPV = typename TileCopyPV::CopyL0CToGm;
    
    // 累加器类型和layout类型
    using ElementAccumulatorPV =
        typename Gemm::helper::ElementAccumulatorSelector<ElementP, ElementV>::ElementAccumulator;
    using LayoutAInL1PV = typename CopyL1ToL0APV::LayoutSrc;
    using LayoutBInL1PV = typename CopyL1ToL0BPV::LayoutSrc;
    using LayoutAInL0PV = typename CopyL1ToL0APV::LayoutDst;
    using LayoutBInL0PV = typename CopyL1ToL0BPV::LayoutDst;
    using LayoutCInL0PV = layout::zN;
    
    // 辅助类
    using L1AAlignHelperPV = Gemm::helper::L1AlignHelper<ElementP, LayoutP>;
    using L1BAlignHelperPV = Gemm::helper::L1AlignHelper<ElementV, LayoutV>;
    
    // 避免冲突
    static constexpr uint32_t STAGES_PV = 2;
    static constexpr uint32_t L1A_SIZE_PV = L1TileShape::M * L1TileShape::K * sizeof(ElementP);
    static constexpr uint32_t L1B_SIZE_PV = L1TileShape::N * L1TileShape::K * sizeof(ElementV);
    static constexpr uint32_t L0A_SIZE_PV = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE_PV = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE_PV = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE_PV = L0A_SIZE_PV / STAGES_PV;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE_PV = L0B_SIZE_PV / STAGES_PV;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE_PV = L0C_SIZE_PV / STAGES_PV;
    static constexpr uint32_t EMBED_SPLIT_SIZE_PV = 128;
    static constexpr uint32_t EMBED_SPLIT_LOOP_PV = 4;

    // Tile API types for EpilogueMLASoftmax (opened)
    using STypeSoftmax = Gemm::GemmType<ElementS, LayoutS>;
    using TileCopySoftmax = Epilogue::Tile::TileCopy<ArchTag, STypeSoftmax, PType>;
    
    // Copy操作类型
    using CopyGmToUbS = typename TileCopySoftmax::CopyGmToUbC;
    using CopyUbToGmP = typename TileCopySoftmax::CopyUbToGmD;
    
    // Softmax相关常量
    static constexpr uint32_t HALF_ELENUM_PER_BLK_SOFTMAX = 16;
    static constexpr uint32_t FLOAT_BLOCK_SIZE_SOFTMAX = 8;
    static constexpr uint32_t HALF_ELENUM_PER_VECCALC_SOFTMAX = 128;
    static constexpr uint32_t FLOAT_VECTOR_SIZE_SOFTMAX = 64;
    static constexpr uint32_t UB_TILE_SIZE_SOFTMAX = 16384;        // 64 * 128 * 2B
    static constexpr uint32_t UB_LINE_SIZE_SOFTMAX = 512;          // 128 * 2 * 2B
    static constexpr uint32_t HALF_ELENUM_PER_LINE_SOFTMAX = 256;  // 128 * 2
    static constexpr uint32_t FLOAT_ELENUM_PER_LINE_SOFTMAX = 128; // 128
    static constexpr uint32_t MULTIPLIER_SOFTMAX = 2;
    static constexpr uint32_t HALF_VECTOR_SIZE_SOFTMAX = 128;
    static constexpr uint32_t T_BLOCK_SIZE_SOFTMAX = 32 / 2;
    static constexpr uint32_t UB_UINT8_LINE_SIZE_SOFTMAX = 512;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX = 16384;
    static constexpr uint32_t HALF_DM_UB_SIZE_SOFTMAX = 128;
    static constexpr uint32_t VECTOR_SIZE_SOFTMAX = 128;
    static constexpr uint32_t HALF_LL_UB_SIZE_SOFTMAX = 256;

    /// Parameters structure
    struct Params {
        // Data members
        GM_ADDR q;
        GM_ADDR qRope;
        GM_ADDR k;
        GM_ADDR kRope;
        GM_ADDR blockTables;
        GM_ADDR o;
        GM_ADDR s;
        GM_ADDR p;
        GM_ADDR oTmp;
        GM_ADDR oUpdate;
        GM_ADDR oCoreTmp;
        GM_ADDR l;
        GM_ADDR tiling;

        // Methods
        CATLASS_DEVICE
        Params() {
        }

        CATLASS_DEVICE
        Params(
            GM_ADDR q_,
            GM_ADDR qRope_,
            GM_ADDR k_,
            GM_ADDR kRope_,
            GM_ADDR blockTables_,
            GM_ADDR o_,
            GM_ADDR s_,
            GM_ADDR p_,
            GM_ADDR oTmp_,
            GM_ADDR oUpdate_,
            GM_ADDR oCoreTmp_,
            GM_ADDR l_,
            GM_ADDR tiling_
        )
            : q(q_)
            , qRope(qRope_)
            , k(k_)
            , kRope(kRope_)
            , blockTables(blockTables_)
            , o(o_)
            , s(s_)
            , p(p_)
            , oTmp(oTmp_)
            , oUpdate(oUpdate_)
            , oCoreTmp(oCoreTmp_)
            , l(l_)
            , tiling(tiling_) {
        }
    };

    // Methods
    CATLASS_DEVICE
    MLAKernel() {
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const &params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params) {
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
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(EVENT_ID0);

        // Get the memory offset address of the input on Global Memory
        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ *)params.q);

        AscendC::GlobalTensor<ElementQ> gQRope;
        gQRope.SetGlobalBuffer((__gm__ ElementQ *)params.qRope);

        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK *)params.k);

        AscendC::GlobalTensor<ElementK> gKRope;
        gKRope.SetGlobalBuffer((__gm__ ElementK *)params.kRope);

        AscendC::GlobalTensor<int32_t> gblockTable;
        gblockTable.SetGlobalBuffer((__gm__ int32_t *)(params.blockTables));

        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS *)params.s);
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP *)params.p);
        // V和K使用相同的地址（都是kv的一部分）
        AscendC::GlobalTensor<ElementV> gV;
        gV.SetGlobalBuffer((__gm__ ElementV *)params.k);
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer((__gm__ ElementOTmp *)params.oTmp);
        AscendC::GlobalTensor<uint32_t> gTiling;
        gTiling.SetGlobalBuffer((__gm__ uint32_t *)params.tiling);

        // 双缓冲Buffer分配
        auto l1ATensorQK = resource.l1Buf.template GetBufferByByte<ElementQ>(0);
        AscendC::LocalTensor<ElementK> l1BTensorQK[STAGES_QK];
        AscendC::LocalTensor<ElementQ> l0ATensorQK[STAGES_QK];
        AscendC::LocalTensor<ElementK> l0BTensorQK[STAGES_QK];
        AscendC::LocalTensor<ElementAccumulatorQK> l0CTensorQK[STAGES_QK];
        
        for (uint32_t i = 0; i < STAGES_QK; i++) {
            l1BTensorQK[i] = resource.l1Buf.template GetBufferByByte<ElementK>(
                L1A_SIZE_QK + L1B_SIZE_QK * i);
            l0ATensorQK[i] = resource.l0ABuf.template GetBufferByByte<ElementQ>(
                L0A_PINGPONG_BUF_SIZE_QK * i);
            l0BTensorQK[i] = resource.l0BBuf.template GetBufferByByte<ElementK>(
                L0B_PINGPONG_BUF_SIZE_QK * i);
            l0CTensorQK[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulatorQK>(
                L0C_PINGPONG_BUF_SIZE_QK * i);
        }
        
        // 创建搬运对象
        CopyGmToL1AQK copyGmToL1AQK;
        CopyGmToL1BQK copyGmToL1BQK;
        CopyL1ToL0AQK copyL1ToL0AQK;
        CopyL1ToL0BQK copyL1ToL0BQK;
        CopyL0CToGmQK copyL0CToGmQK;
        TileMmadQK tileMmadQK;

        // BlockMmadPV is opened - allocate L1 and L0 buffers directly
        // PV的L1 buffer需要从QK buffer之后开始，避免地址冲突
        uint32_t l1BufAddrStartPV = L1A_SIZE_QK + L1B_SIZE_QK * STAGES_QK;
        auto l1ATensorPV = resource.l1Buf.template GetBufferByByte<ElementP>(
            l1BufAddrStartPV + L1A_SIZE_PV + L1B_SIZE_PV * STAGES_PV);
        AscendC::LocalTensor<ElementV> l1BTensorPV[STAGES_PV];
        AscendC::LocalTensor<ElementP> l0ATensorPV[STAGES_PV];
        AscendC::LocalTensor<ElementV> l0BTensorPV[STAGES_PV];
        AscendC::LocalTensor<ElementAccumulatorPV> l0CTensorPV[STAGES_PV];
        
        for (uint32_t i = 0; i < STAGES_PV; i++) {
            l1BTensorPV[i] = resource.l1Buf.template GetBufferByByte<ElementV>(
                l1BufAddrStartPV + L1A_SIZE_PV + L1B_SIZE_PV * i);
            l0ATensorPV[i] = resource.l0ABuf.template GetBufferByByte<ElementP>(
                L0A_PINGPONG_BUF_SIZE_PV * i);
            l0BTensorPV[i] = resource.l0BBuf.template GetBufferByByte<ElementV>(
                L0B_PINGPONG_BUF_SIZE_PV * i);
            l0CTensorPV[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulatorPV>(
                L0C_PINGPONG_BUF_SIZE_PV * i);
        }
        
        // Create Tile API objects for PV
        CopyGmToL1APV copyGmToL1APV;
        CopyGmToL1BPV copyGmToL1BPV;
        CopyL1ToL0APV copyL1ToL0APV;
        CopyL1ToL0BPV copyL1ToL0BPV;
        CopyL0CToGmPV copyL0CToGmPV;
        TileMmadPV tileMmadPV;

        // Get tiling parameters
        uint32_t batch = gTiling.GetValue(TILING_BATCH);
        uint32_t qHeads = gTiling.GetValue(TILING_NUMHEADS);
        uint32_t embed = gTiling.GetValue(TILING_HEADDIM);
        uint32_t embedRope = gTiling.GetValue(TILING_HEADDIM_ROPE);
        uint32_t blockSize = gTiling.GetValue(TILING_BLOCKSIZE);
        uint32_t maxNumBlocksPerQuery = gTiling.GetValue(TILING_MAXBLOCKS);
        uint32_t kvHeads = gTiling.GetValue(TILING_KVHEADS);
        uint32_t tilingHeadSize = gTiling.GetValue(TILING_HEADSIZE);
        uint32_t tilingParaSize = gTiling.GetValue(TILING_PARASIZE);
        uint32_t curQheadSplitSize = gTiling.GetValue(TILING_HEAD_SPLIT_SIZE);
        uint32_t curQheadSplitNum = gTiling.GetValue(TILING_HEAD_SPLIT_NUM);
        uint32_t kvSplitPerCore = gTiling.GetValue(TILING_KVSPLIT);
        uint32_t kvSplitCoreNum = gTiling.GetValue(TILING_KVCORENUM);

        uint32_t strideQO = qHeads * embed;
        uint32_t strideQORope = qHeads * embedRope;
        uint32_t strideKV = static_cast<uint64_t>(kvHeads) * embed;
        uint32_t strideKVRope = static_cast<uint64_t>(kvHeads) * embedRope;
        uint32_t embedRound = RoundUp<BLOCK_SIZE>(embed);

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t processNum = batch * curQheadSplitNum * kvSplitCoreNum;
        // Go through each task
        for (uint32_t process = coreIdx; process < processNum; process += uint32_t(coreNum)) {
            // Get the offset of each core on the GM
            uint32_t curBatch = process / (curQheadSplitNum * kvSplitCoreNum);
            uint32_t offsetTiling = tilingHeadSize + tilingParaSize * curBatch;
            uint32_t qSeqlen = gTiling.GetValue(offsetTiling);
            uint32_t kvSeqlen = gTiling.GetValue(offsetTiling + 1);
            uint32_t qAddrHigh = gTiling.GetValue(offsetTiling + 4);
            uint32_t qAddrLow = gTiling.GetValue(offsetTiling + 5);
            uint64_t qAddr = (uint64_t)(((uint64_t)qAddrHigh) << 32 | qAddrLow);
            uint32_t qRopeAddrHigh = gTiling.GetValue(offsetTiling + 6);
            uint32_t qRopeAddrLow = gTiling.GetValue(offsetTiling + 7);
            uint64_t qRopeAddr = (uint64_t)(((uint64_t)qRopeAddrHigh) << 32 | qRopeAddrLow);

            if (kvSeqlen == 0) {
                continue;
            }
            uint32_t qHeadSplitIdx = (process % (curQheadSplitNum * kvSplitCoreNum)) / kvSplitCoreNum;
            uint32_t qHeadSplitSizeActual = (qHeadSplitIdx == (curQheadSplitNum - 1))
                                                ? (qHeads - qHeadSplitIdx * curQheadSplitSize)
                                                : curQheadSplitSize;
            uint32_t curStartHeadIdx = qHeadSplitIdx * curQheadSplitSize;
            uint64_t gQOffset = qAddr + curStartHeadIdx * embed;
            uint64_t gQRopeOffset = qRopeAddr + curStartHeadIdx * embedRope;

            uint32_t kvSeqlenAlign = RoundUp(kvSeqlen, blockSize);
            uint32_t curNIdx = process % kvSplitCoreNum;
            uint32_t curKVSeqlen = kvSplitPerCore;
            uint32_t kvLoop = CeilDiv(kvSeqlen, kvSplitPerCore);
            if (curNIdx >= kvLoop) {
                continue;
            }
            if (curNIdx == (kvLoop - 1)) {
                curKVSeqlen = kvSeqlen - curNIdx * kvSplitPerCore;
            }
            uint32_t startKV = curNIdx * kvSplitPerCore;

            uint32_t tokenNumPerHead = qSeqlen;
            uint32_t seqTile = blockSize;
            uint32_t nLoop = (curKVSeqlen + seqTile - 1) / seqTile;
            uint32_t kSeqTile = seqTile;
            uint32_t kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
            uint32_t vSeqTile = seqTile;
            uint32_t vSeqTileRound = RoundUp<BLOCK_SIZE>(vSeqTile);

            uint32_t rowNum = qHeadSplitSizeActual * tokenNumPerHead;
            uint32_t rowNumRound = RoundUp<BLOCK_SIZE>(rowNum);

            // Split k seqlen
            for (uint32_t nIdx = 0; nIdx < nLoop + 1; nIdx++) {
                if (nIdx != nLoop) {
                    if (nIdx == (nLoop - 1)) {
                        kSeqTile = (curKVSeqlen - nIdx * seqTile);
                        kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
                    }
                    LayoutQ layoutQ(rowNum, embed);
                    LayoutQ layoutQRope(rowNum, embedRope);
                    LayoutK layoutK(embed, kSeqTile);
                    LayoutK layoutKRope(embedRope, kSeqTile);
                    LayoutS layoutS(rowNumRound, kSeqTileRound);
                    GemmCoord actualBlockShapeQK{rowNum, kSeqTile, embed + embedRope};
                    MatrixCoord qShapeSingleNd{qHeadSplitSizeActual, embed};
                    uint32_t qkPingPongFlag = nIdx % 2;
                    // Get blockTableId
                    int32_t blockTableId = gblockTable.GetValue(
                        curBatch * maxNumBlocksPerQuery + startKV / blockSize + nIdx
                    );
                    uint64_t kvOffset = (uint64_t)blockTableId * blockSize * strideKV;
                    uint64_t kvOffsetRope = (uint64_t)blockTableId * blockSize * strideKVRope;
                    uint64_t gSOffset = (uint64_t)coreIdx * TMP_SIZE_DECODER
                                        + (uint64_t)qkPingPongFlag * TMP_SIZE_DECODER / 2;
                    
                    // ========== BlockMmadQK S = Q * K^T ==========
                    uint32_t rowNum = actualBlockShapeQK.m();
                    uint32_t kSeqTile = actualBlockShapeQK.n();
                    uint32_t embed = layoutK.shape(0);
                    uint32_t embedRope = layoutKRope.shape(0);
                    uint32_t embedCat = actualBlockShapeQK.k();
                    uint32_t embedSplitSize = EMBED_SPLIT_SIZE_QK;
                    uint32_t embedSplitLoopK = EMBED_SPLIT_LOOP_QK;
                    uint32_t curHeadNum = qShapeSingleNd.row();
                    uint32_t tokenNumPerHead = rowNum / curHeadNum;
                    uint32_t kSeqTileRound = RoundUp<L1BAlignHelperQK::N_ALIGNED>(kSeqTile);
                    uint32_t rowNumRound = RoundUp<L1AAlignHelperQK::M_ALIGNED>(rowNum);
                    uint32_t l1KvPingPongFlag = nIdx % 2;

                    // 1. Copy Q and QRope to L1 (only on first iteration)
                    if (nIdx == 0) {
                        // Copy Q to L1
                        auto layoutASingleNd = layoutQ.GetTileLayout(MakeCoord(curHeadNum, embed));
                        LayoutAInL1QK layoutAInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embed);
                        copyGmToL1AQK(
                            l1ATensorQK, gQ[gQOffset],
                            layoutAInL1, layoutASingleNd,
                            tokenNumPerHead, qHeads * embed, tokenNumPerHead, BLOCK_SIZE, rowNumRound
                        );

                        // Copy QRope to L1
                        auto layoutARopeSingleNd = layoutQRope.GetTileLayout(MakeCoord(curHeadNum, embedRope));
                        LayoutAInL1QK layoutARopeInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embedRope);
                        copyGmToL1AQK(
                            l1ATensorQK[rowNumRound * embed], gQRope[gQRopeOffset],
                            layoutARopeInL1, layoutARopeSingleNd,
                            tokenNumPerHead, qHeads * embedRope, tokenNumPerHead, BLOCK_SIZE, rowNumRound
                        );
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                    }

                    // 2. Copy K to L1
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag);
                    LayoutBInL1QK layoutBInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embed, kSeqTile);
                    copyGmToL1BQK(l1BTensorQK[l1KvPingPongFlag], gK[kvOffset], layoutBInL1, layoutK);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);

                    // 3. Copy KRope to L1
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
                    LayoutBInL1QK layoutBRopeInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embedRope, kSeqTile);
                    copyGmToL1BQK(
                        l1BTensorQK[l1KvPingPongFlag][kSeqTileRound * embed], 
                        gKRope[kvOffsetRope], 
                        layoutBRopeInL1, 
                        layoutKRope
                    );
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);

                    // 4. Embed dimension split loop
                    for (uint32_t embedSplitIdx = 0; embedSplitIdx < embedSplitLoopK; embedSplitIdx++) {
                        uint32_t l0ABPingPongFlag = embedSplitIdx % 2;
                        // 最后一个迭代使用rope长度
                        if (embedSplitIdx == embedSplitLoopK - 1) {
                            embedSplitSize = embedRope;
                        }
                        
                        // Copy Q from L1 to L0A
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        LayoutAInL1QK layoutACatInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embedCat);
                        LayoutAInL0QK layoutACatInL0 = LayoutAInL0QK::template MakeLayout<ElementQ>(rowNum, embedSplitSize);
                        copyL1ToL0AQK(
                            l0ATensorQK[l0ABPingPongFlag], 
                            l1ATensorQK[embedSplitIdx * rowNumRound * EMBED_SPLIT_SIZE_QK],
                            layoutACatInL0, 
                            layoutACatInL1
                        );
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);

                        // Wait for K data ready
                        if (embedSplitIdx == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);
                        } else if (embedSplitIdx == embedSplitLoopK - 1) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);
                        }
                        
                        // Copy K from L1 to L0B
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
                        LayoutBInL1QK layoutBCatInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embedCat, kSeqTile);
                        LayoutBInL0QK layoutBCatInL0 = LayoutBInL0QK::template MakeLayout<ElementK>(embedSplitSize, kSeqTile);
                        copyL1ToL0BQK(
                            l0BTensorQK[l0ABPingPongFlag],
                            l1BTensorQK[l1KvPingPongFlag][embedSplitIdx * kSeqTileRound * EMBED_SPLIT_SIZE_QK],
                            layoutBCatInL0, 
                            layoutBCatInL1
                        );
                        if (embedSplitIdx == embedSplitLoopK - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
                        
                        // 5. Execute MMAD
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
                        if (embedSplitIdx == 0) {
                            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
                        }
                        
                        tileMmadQK(
                            l0CTensorQK[l1KvPingPongFlag], 
                            l0ATensorQK[l0ABPingPongFlag], 
                            l0BTensorQK[l0ABPingPongFlag],
                            rowNumRound, 
                            kSeqTile, 
                            embedSplitSize, 
                            embedSplitIdx == 0  // initC: true for first iteration, false for accumulation
                        );
                        
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
                    }
                    
                    // 6. Copy result S from L0C to GM
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
                    auto blockShape = MakeCoord(rowNum, kSeqTile);
                    auto layoutInL0C = LayoutCInL0QK::MakeLayoutInL0C(blockShape);
                    copyL0CToGmQK(gS[gSOffset], l0CTensorQK[l1KvPingPongFlag], layoutS, layoutInL0C);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
                    // ========== End of BlockMmadQK opened code ==========
                    
                    // Load V matrix for next iteration's P*V computation
                    // V for nIdx+1 should be loaded during nIdx iteration
                    // Note: V for nIdx=1 needs to be loaded during nIdx=0
                    if (nIdx < nLoop) {
                        uint32_t nextNIdx = nIdx + 1;
                        uint32_t nextVSeqTile = seqTile;
                        if (nextNIdx == nLoop) {
                            nextVSeqTile = (curKVSeqlen - (nextNIdx - 1) * seqTile);
                        }
                        // V for next nIdx uses nextNIdx-1's ping-pong flag, which is nIdx % 2
                        uint32_t nextL1BPingPongFlagPV = nIdx % 2;
                        int32_t nextBlockTableIdV = gblockTable.GetValue(
                            curBatch * maxNumBlocksPerQuery + startKV / blockSize + nextNIdx
                        );
                        uint64_t nextVOffset = (uint64_t)nextBlockTableIdV * blockSize * strideKV;
                        LayoutV nextLayoutV(embed, nextVSeqTile);
                        LayoutBInL1PV nextLayoutBInL1PV = LayoutBInL1PV::template MakeLayout<ElementV>(nextVSeqTile, embed);
                        
                        // Copy V from GM to L1 for next iteration
                        // Wait for the buffer to be available (released by previous P*V computation)
                        // Note: Use Event ID offset to avoid conflict with QK's Event IDs
                        // QK uses l1KvPingPongFlag (0 or 1) and l1KvPingPongFlag + 2 (2 or 3)
                        // PV uses nextL1BPingPongFlagPV (0 or 1), but we need to avoid conflict
                        // So we use nextL1BPingPongFlagPV + 4 to avoid conflict with QK
                        uint32_t vLoadEventId = nextL1BPingPongFlagPV + 4;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(vLoadEventId);
                        copyGmToL1BPV(l1BTensorPV[nextL1BPingPongFlagPV], gV[nextVOffset], nextLayoutBInL1PV, nextLayoutV);
                        // Signal that V is ready for next iteration
                        // Use the same Event ID offset for consistency
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(vLoadEventId);
                    }
                    
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
                }
                // Because a Q * K^T is calculated in advance, the first round is skipped.
                if (nIdx != 0) {
                    if (nIdx == nLoop) {
                        vSeqTile = (curKVSeqlen - (nIdx - 1) * seqTile);
                        vSeqTileRound = RoundUp<BLOCK_SIZE>(vSeqTile);
                    }
                    LayoutP layoutP(rowNum, vSeqTile, vSeqTileRound);
                    LayoutV layoutV(embed, vSeqTile);
                    LayoutOTmp layoutOTmp(rowNumRound, embedRound);
                    GemmCoord actualBlockShapePV{rowNum, embed, vSeqTile};
                    uint32_t pvPingPongFlag = (nIdx - 1) % 2;
                    uint64_t gPOffset = (uint64_t)coreIdx * TMP_SIZE + (uint64_t)pvPingPongFlag * TMP_SIZE / 2;
                    uint64_t gOTmpOffset = (uint64_t)coreIdx * TMP_SIZE * 2 + (uint64_t)pvPingPongFlag * TMP_SIZE;
                    
                    // ========== BlockMmadPV opened - direct Tile API usage ==========
                    uint32_t rowNumPV = actualBlockShapePV.m();
                    uint32_t vSeqTilePV = actualBlockShapePV.k();
                    uint32_t embedPV = actualBlockShapePV.n();
                    uint32_t embedSplitSizePV = EMBED_SPLIT_SIZE_PV;
                    uint32_t embedSplitLoopV = EMBED_SPLIT_LOOP_PV;
                    uint32_t rowNumRoundPV = RoundUp<L1AAlignHelperPV::M_ALIGNED>(rowNumPV);
                    uint32_t embedSplitSizeRoundPV = RoundUp<L1BAlignHelperPV::N_ALIGNED>(embedSplitSizePV);
                    uint32_t vSeqTileRoundPV = RoundUp<L1BAlignHelperPV::K_ALIGNED>(vSeqTilePV);
                    uint32_t L1BPingPongFlagPV = (nIdx - 1) % 2;
                    uint32_t L0APingPongFlagPV = (nIdx - 1) % 2;
                    
                    // V matrix should already be loaded in L1 from previous iteration (nIdx-1)
                    // Wait for V to be ready in L1 (set by previous iteration's V loading)
                    // Use the same Event ID offset as V loading to maintain consistency
                    uint32_t vReadyEventId = L1BPingPongFlagPV + 4;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vReadyEventId);
                    
                    // Embed dimension split loop (4 iterations)
                    for (uint32_t embedSplitIdx = 0; embedSplitIdx < embedSplitLoopV; embedSplitIdx++) {
                        uint32_t L0CPingPongFlagPV = (nIdx + embedSplitIdx) % 2;
                        uint32_t L0BPingPongFlagPV = (embedSplitIdx + 1) % 2;
                        
                        // Wait for L0B buffer available
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0BPingPongFlagPV + 2);
                        
                        // Copy V from L1 to L0B
                        // Layout: (vSeqTile, embed) where vSeqTile is K dimension, embed is N dimension
                        LayoutBInL1PV layoutBInL1PVSplit = LayoutBInL1PV::template MakeLayout<ElementV>(vSeqTilePV, embedPV);
                        LayoutBInL0PV layoutBInL0PV = LayoutBInL0PV::template MakeLayout<ElementV>(vSeqTilePV, embedSplitSizePV);
                        // Index calculation: embedSplitIdx * vSeqTileRound * EMBED_SPLIT_SIZE
                        // This skips to the correct embed split section in L1
                        copyL1ToL0BPV(
                            l0BTensorPV[L0BPingPongFlagPV],
                            l1BTensorPV[L1BPingPongFlagPV][embedSplitIdx * vSeqTileRoundPV * EMBED_SPLIT_SIZE_PV],
                            layoutBInL0PV, layoutBInL1PVSplit
                        );
                        if (embedSplitIdx == embedSplitLoopV - 1) {
                            // Release V buffer for next V loading (use same Event ID offset)
                            uint32_t vReleaseEventId = L1BPingPongFlagPV + 4;
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vReleaseEventId);
                        }
                        
                        // Copy P from GM to L1 and then to L0A (only on first embed split iteration)
                        if (embedSplitIdx == 0) {
                            LayoutAInL1PV layoutAInL1PV = LayoutAInL1PV::template MakeLayout<ElementP>(rowNumPV, vSeqTilePV);
                            // Wait for softmax to complete
                            Arch::CrossCoreWaitFlag(softmaxReady);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
                            // Copy P to L1
                            copyGmToL1APV(l1ATensorPV, gP[gPOffset], layoutAInL1PV, layoutP);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
                            
                            // Copy P from L1 to L0A
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0APingPongFlagPV);
                            LayoutAInL0PV layoutAInL0PV = LayoutAInL0PV::template MakeLayout<ElementP>(rowNumPV, vSeqTilePV);
                            copyL1ToL0APV(l0ATensorPV[L0APingPongFlagPV], l1ATensorPV, layoutAInL0PV, layoutAInL1PV);
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
                        }
                        
                        // Execute MMAD
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0BPingPongFlagPV);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0BPingPongFlagPV);
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0CPingPongFlagPV);
                        
                        tileMmadPV(
                            l0CTensorPV[L0CPingPongFlagPV], 
                            l0ATensorPV[L0APingPongFlagPV], 
                            l0BTensorPV[L0BPingPongFlagPV],
                            rowNumRoundPV, 
                            embedSplitSizePV, 
                            vSeqTilePV
                        );
                        
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0BPingPongFlagPV + 2);
                        if (embedSplitIdx == embedSplitLoopV - 1) {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0APingPongFlagPV);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0CPingPongFlagPV);
                        
                        // Copy result OTmp from L0C to GM
                        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0CPingPongFlagPV);
                        auto blockShapePV = MakeCoord(rowNumPV, embedSplitSizePV);
                        auto layoutInL0CPV = LayoutCInL0PV::MakeLayoutInL0C(blockShapePV);
                        auto layoutCSplitKPV = layoutOTmp.GetTileLayout(MakeCoord(rowNumRoundPV, embedSplitSizeRoundPV));
                        copyL0CToGmPV(
                            gOTmp[gOTmpOffset + embedSplitIdx * embedSplitSizeRoundPV], 
                            l0CTensorPV[L0CPingPongFlagPV],
                            layoutCSplitKPV, 
                            layoutInL0CPV
                        );
                        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0CPingPongFlagPV);
                    }
                    // ========== End of BlockMmadPV opened code ==========
                    
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
                }
            }
        }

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

        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(EVENT_ID0);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const &params) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

        // Get the memory offset address of the input on Global Memory
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO *)params.o);
        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS *)params.s);
        AscendC::GlobalTensor<ElementP> gP;
        gP.SetGlobalBuffer((__gm__ ElementP *)params.p);
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer((__gm__ ElementOTmp *)params.oTmp);
        AscendC::GlobalTensor<ElementOTmp> gOUpdate;
        gOUpdate.SetGlobalBuffer((__gm__ ElementOTmp *)params.oUpdate);
        AscendC::GlobalTensor<ElementOTmp> gOCoreTmp;
        gOCoreTmp.SetGlobalBuffer((__gm__ ElementOTmp *)params.oCoreTmp);
        AscendC::GlobalTensor<ElementOTmp> gl;
        gl.SetGlobalBuffer((__gm__ ElementOTmp *)params.l);
        AscendC::GlobalTensor<uint32_t> gTiling;
        gTiling.SetGlobalBuffer((__gm__ uint32_t *)params.tiling);
        AscendC::GlobalTensor<float> gTilingFp64;
        gTilingFp64.SetGlobalBuffer((__gm__ float *)params.tiling);

        // Get tiling parameters
        uint32_t batch = gTiling.GetValue(TILING_BATCH);
        uint32_t qHeads = gTiling.GetValue(TILING_NUMHEADS);
        uint32_t embed = gTiling.GetValue(TILING_HEADDIM);
        uint32_t blockSize = gTiling.GetValue(TILING_BLOCKSIZE);
        float tor = gTilingFp64.GetValue(TILING_TOR);
        uint32_t kvHeads = gTiling.GetValue(TILING_KVHEADS);
        uint32_t tilingHeadSize = gTiling.GetValue(TILING_HEADSIZE);
        uint32_t tilingParaSize = gTiling.GetValue(TILING_PARASIZE);
        uint32_t curQheadSplitSize = gTiling.GetValue(TILING_HEAD_SPLIT_SIZE);
        uint32_t curQheadSplitNum = gTiling.GetValue(TILING_HEAD_SPLIT_NUM);
        uint32_t kvSplitPerCore = gTiling.GetValue(TILING_KVSPLIT);
        uint32_t kvSplitCoreNum = gTiling.GetValue(TILING_KVCORENUM);

        uint32_t strideQO = qHeads * embed;
        uint32_t embedRound = RoundUp<BLOCK_SIZE>(embed);
        uint32_t glFlag = 1;

        // ========== EpilogueMLASoftmax opened - allocate UB buffers and create Tile API objects ==========
        // Allocate UB space (same offsets as Block layer)
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 1 * UB_UINT8_LINE_SIZE_SOFTMAX;
        constexpr uint32_t DM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 6 * UB_UINT8_LINE_SIZE_SOFTMAX;
        constexpr uint32_t LL_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 9 * UB_UINT8_LINE_SIZE_SOFTMAX;
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 13 * UB_UINT8_LINE_SIZE_SOFTMAX;
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;

        auto tvUbTensor16Softmax = resource.ubBuf.template GetBufferByByte<ElementP>(LP_UB_TENSOR_OFFSET);
        auto lpUbTensor32Softmax = resource.ubBuf.template GetBufferByByte<float>(LP_UB_TENSOR_OFFSET);
        auto lsUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
        auto lmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        auto hmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        auto gmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        auto dmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        auto llUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        auto tvUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);

        // Create Tile API objects for Softmax
        CopyGmToUbS copyGmToUbS;
        CopyUbToGmP copyUbToGmP;
        // ========== End of EpilogueMLASoftmax buffer allocation ==========

        EpilogueMLARescaleO epilogueMLARescaleO(resource, kvSplitCoreNum);

        uint32_t coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t processNum = batch * curQheadSplitNum * kvSplitCoreNum;
        // Go through each task.
        for (uint32_t process = coreIdx; process < processNum; process += uint32_t(coreNum)) {
            // Get the offset of each core on the GM.
            uint32_t curBatch = process / (curQheadSplitNum * kvSplitCoreNum);
            uint32_t offsetTiling = tilingHeadSize + tilingParaSize * curBatch;
            uint32_t qSeqlen = gTiling.GetValue(offsetTiling);
            uint32_t kvSeqlen = gTiling.GetValue(offsetTiling + 1);
            uint32_t oAddrHigh32 = gTiling.GetValue(offsetTiling + 4);
            uint32_t oAddrLow32 = gTiling.GetValue(offsetTiling + 5);
            uint64_t oAddr = (uint64_t)(((uint64_t)oAddrHigh32) << 32 | oAddrLow32);
            if (kvSeqlen == 0) {
                continue;
            }
            uint32_t qHeadSplitIdx = (process % (curQheadSplitNum * kvSplitCoreNum)) / kvSplitCoreNum;
            uint32_t qHeadSplitSizeActual = (qHeadSplitIdx == (curQheadSplitNum - 1))
                                                ? (qHeads - qHeadSplitIdx * curQheadSplitSize)
                                                : curQheadSplitSize;
            uint32_t curStartHeadIdx = qHeadSplitIdx * curQheadSplitSize;
            uint64_t gmOffsetO = oAddr + curStartHeadIdx * embed;

            uint32_t kvSeqlenAlign = RoundUp(kvSeqlen, blockSize);
            uint32_t curNIdx = process % kvSplitCoreNum;
            uint32_t curKVSeqlen = kvSplitPerCore;
            uint32_t kvLoop = CeilDiv(kvSeqlen, kvSplitPerCore);
            if (curNIdx >= kvLoop) {
                continue;
            }
            if (curNIdx == (kvLoop - 1)) {
                curKVSeqlen = kvSeqlen - curNIdx * kvSplitPerCore;
            }

            uint32_t seqTile = blockSize;
            uint32_t tokenNumPerHead = qSeqlen;
            uint32_t nLoop = (curKVSeqlen + seqTile - 1) / seqTile;

            uint32_t kSeqTile = seqTile;
            uint32_t kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
            uint32_t vSeqTile = seqTile;
            uint32_t vSeqTileRound = RoundUp<BLOCK_SIZE>(vSeqTile);

            uint32_t rowNum = tokenNumPerHead * qHeadSplitSizeActual;
            uint32_t rowNumRound = RoundUp<BLOCK_SIZE>(rowNum);

            uint32_t oFdOffset = 0;
            uint32_t lOffset = 0;
            if (kvSplitCoreNum != 1) {
                uint32_t lAddrHigh32 = gTiling.GetValue(offsetTiling + 11);
                uint32_t lAddrLow32 = gTiling.GetValue(offsetTiling + 12);
                uint64_t lAddr = (uint64_t)(((uint64_t)lAddrHigh32) << 32 | lAddrLow32);
                uint32_t oFdAddrHigh32 = gTiling.GetValue(offsetTiling + 13);
                uint32_t oFdAddrLow32 = gTiling.GetValue(offsetTiling + 14);
                uint64_t FdAddr = (uint64_t)(((uint64_t)oFdAddrHigh32) << 32 | oFdAddrLow32);
                uint32_t headIdx = curStartHeadIdx + AscendC::GetSubBlockIdx() * qHeadSplitSizeActual / 2;
                oFdOffset = FdAddr * kvSplitCoreNum + headIdx * embed * kvSplitCoreNum + curNIdx * embed;
                lOffset = lAddr + headIdx * kvSplitCoreNum + curNIdx;
            }

            uint64_t gmOffsetP = 0;
            uint64_t gmOffsetS = 0;
            uint64_t gmOffsetMask = 0;
            // Split k seqlen
            for (uint32_t nIdx = 0; nIdx < nLoop + 1; nIdx++) {
                if (nIdx != nLoop) {
                    if (nIdx == (nLoop - 1)) {
                        // Calculate the size of the tail block
                        kSeqTile = (curKVSeqlen - nIdx * seqTile);
                        kSeqTileRound = RoundUp<BLOCK_SIZE>(kSeqTile);
                    }
                    // Wait for Q * K calculation to complete
                    Arch::CrossCoreWaitFlag(qkReady);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);

                    LayoutP layoutP(rowNum, kSeqTile, kSeqTileRound);
                    LayoutS layoutS(rowNumRound, kSeqTile, kSeqTileRound);
                    GemmCoord actualBlockShapeQK{rowNum, kSeqTile, embedRound};
                    uint32_t softmaxPingPongFlag = nIdx % 2;
                    uint64_t gmOffsetP = (uint64_t)coreIdx * TMP_SIZE + softmaxPingPongFlag * TMP_SIZE / 2;
                    uint64_t gmOffsetS = (uint64_t)coreIdx * TMP_SIZE_DECODER
                                         + softmaxPingPongFlag * TMP_SIZE_DECODER / 2;
                    
                    // ========== EpilogueMLASoftmax opened - direct Tile API usage ==========
                    uint32_t rowActual = actualBlockShapeQK.m();
                    uint32_t nActual = actualBlockShapeQK.n();
                    uint32_t tokenNumPerHead = rowActual / qHeadSplitSizeActual;

                    uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
                    uint32_t subBlockNum = AscendC::GetSubBlockNum();

                    uint32_t curHeadSplitSubBlock = qHeadSplitSizeActual / subBlockNum;
                    uint32_t curHeadThisSubBlock = (subBlockIdx == 0) ? curHeadSplitSubBlock : (qHeadSplitSizeActual - curHeadSplitSubBlock);

                    uint32_t rowActualThisSubBlock = curHeadThisSubBlock * tokenNumPerHead;
                    uint32_t rowOffsetSubBlock = subBlockIdx * curHeadSplitSubBlock * tokenNumPerHead;

                    if (rowActualThisSubBlock > 0) {
                        int64_t offsetInput = layoutS.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
                        auto gInputThisSubBlock = gS[gmOffsetS + offsetInput];
                        auto layoutInputThisSubBlock = layoutS.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
                        int64_t offsetOutput = layoutP.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
                        auto gOutputThisSubBlock = gP[gmOffsetP + offsetOutput];
                        auto layoutOutputThisSubBlock = layoutP.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
                        
                        SubCoreComputeSoftmax(
                            gOutputThisSubBlock, gInputThisSubBlock, layoutOutputThisSubBlock, layoutInputThisSubBlock,
                            nIdx, softmaxPingPongFlag, glFlag, tor, kvSplitCoreNum,
                            tvUbTensor16Softmax, lpUbTensor32Softmax, lsUbTensorSoftmax,
                            lmUbTensorSoftmax, hmUbTensorSoftmax, gmUbTensorSoftmax,
                            dmUbTensorSoftmax, llUbTensorSoftmax, tvUbTensorSoftmax,
                            copyGmToUbS, copyUbToGmP
                        );
                    }
                    // ========== End of EpilogueMLASoftmax opened code ==========
                    
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
                }

                if (nIdx != 0) {
                    // Calculate the size of the tail block
                    if (nIdx == nLoop) {
                        vSeqTile = (curKVSeqlen - (nIdx - 1) * seqTile);
                        vSeqTileRound = RoundUp<BLOCK_SIZE>(vSeqTile);
                    }
                    // Wait for P * V calculation to complete
                    Arch::CrossCoreWaitFlag(pvReady);

                    LayoutO layoutO(tokenNumPerHead, strideQO);
                    LayoutOTmp layoutOTmp(rowNum, embed, embedRound);
                    LayoutUpdate layoutUpdate(rowNum, embed, embedRound);
                    GemmCoord actualBlockShapePV{rowNum, embed, vSeqTile};
                    uint32_t rescaleOPingPongFlag = (nIdx - 1) % 2;
                    uint64_t gmOffsetOTmp = (uint64_t)(coreIdx * TMP_SIZE * 2 + rescaleOPingPongFlag * TMP_SIZE);
                    uint64_t gmOffsetUpdate = (uint64_t)(coreIdx * TMP_SIZE);
                    uint32_t isLastNTile = (nIdx == nLoop) ? 1 : 0;
                    // Softmax two-stage update
                    epilogueMLARescaleO(
                        gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gO[gmOffsetO], gOCoreTmp[oFdOffset], gl[lOffset],
                        layoutOTmp, layoutO, layoutUpdate, actualBlockShapePV, nIdx, isLastNTile, qHeadSplitSizeActual,
                        rescaleOPingPongFlag, glFlag
                    );
                }
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

        // flash decoding
        if (kvSplitCoreNum != 1) {
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();

            AscendC::SetAtomicNone();
            AscendC::SetMaskNorm();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);

            EpilogueMLAFDRescaleO epilogueMLAFDRescaleO(resource, kvSplitCoreNum);

            uint32_t aivNum = AscendC::GetBlockNum() * AscendC::GetSubBlockNum();
            uint32_t aivId = AscendC::GetBlockIdx();

            uint32_t headsProcess = (COMPUTE_ELE_NUM / embed) > HEADS_PROCESS_MAX ? HEADS_PROCESS_MAX
                                                                                  : (COMPUTE_ELE_NUM / embed);
            uint32_t loopsPerBatch = (qHeads + headsProcess - 1) / headsProcess;
            uint32_t loopsTotal = batch * loopsPerBatch;

            for (uint32_t loopIdx = aivId; loopIdx < loopsTotal; loopIdx += aivNum) {
                uint32_t batchIdx = loopIdx / loopsPerBatch;
                uint32_t loopIdxInBatch = loopIdx % loopsPerBatch;

                uint32_t offsetTiling = tilingHeadSize + tilingParaSize * batchIdx;
                uint32_t kvSeqlen = gTiling.GetValue(offsetTiling + 1);

                if (kvSeqlen == 0) {
                    continue;
                }

                uint32_t oAddrHigh32 = gTiling.GetValue(offsetTiling + 4);
                uint32_t oAddrLow32 = gTiling.GetValue(offsetTiling + 5);
                uint64_t oAddr = (uint64_t)(((uint64_t)oAddrHigh32) << 32 | oAddrLow32);
                uint32_t lAddrHigh32 = gTiling.GetValue(offsetTiling + 11);
                uint32_t lAddrLow32 = gTiling.GetValue(offsetTiling + 12);
                uint64_t lOffset = (uint64_t)(((uint64_t)lAddrHigh32) << 32 | lAddrLow32);
                uint32_t oFdAddrHigh32 = gTiling.GetValue(offsetTiling + 13);
                uint32_t oFdAddrLow32 = gTiling.GetValue(offsetTiling + 14);
                uint64_t oFdOffset = (uint64_t)(((uint64_t)oFdAddrHigh32) << 32 | oFdAddrLow32);

                uint32_t actualHeads = headsProcess;
                if (loopIdxInBatch == loopsPerBatch - 1) {
                    actualHeads = qHeads - loopIdxInBatch * headsProcess;
                }

                epilogueMLAFDRescaleO(
                    gO[oAddr + loopIdxInBatch * headsProcess * embed],
                    gOCoreTmp[oFdOffset * kvSplitCoreNum + loopIdxInBatch * headsProcess * kvSplitCoreNum * embed],
                    gl[lOffset + loopIdxInBatch * headsProcess * kvSplitCoreNum], actualHeads, headsProcess, embed
                );
            }
        }
    }

private:
    Arch::Resource<ArchTag> resource;
    Arch::CrossCoreFlag qkReady{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady{PV_READY_ID};

    // 设置向量掩码，处理向量化运算中的边界情况
    CATLASS_DEVICE
    void SetMaskSoftmax(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = len % FLOAT_VECTOR_SIZE_SOFTMAX;
        for (int64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }
        if (len == VECTOR_SIZE_SOFTMAX) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE_SOFTMAX) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    // 按行求和，支持任意序列长度，大序列采用分块累加再归约
    CATLASS_DEVICE
    void ReduceSumRepeatMSoftmax(
        const AscendC::LocalTensor<float> &dst,
        const AscendC::LocalTensor<float> &src,
        uint32_t curRowNum,
        uint32_t kSeqTile,
        uint32_t kSeqTileRound)
    {
        if (kSeqTile <= FLOAT_VECTOR_SIZE_SOFTMAX) {
            SetMaskSoftmax(kSeqTile);
            AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX);
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else {
            for (uint32_t rowsum_idx = 1; rowsum_idx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++rowsum_idx) {
                AscendC::Add<float, false>(
                    src,
                    src,
                    src[rowsum_idx * FLOAT_VECTOR_SIZE_SOFTMAX],
                    (uint64_t)0,
                    curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX,
                        kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
                SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
                AscendC::Add<float, false>(
                    src,
                    src,
                    src[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                    (uint64_t)0,
                    curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX,
                        kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX);
        }
    }

    // 每行的最大值从该行的所有元素中减去
    CATLASS_DEVICE
    void TensorSubValueRepeatMSoftmax(
        const AscendC::LocalTensor<float> &dst,
        const AscendC::LocalTensor<float> &src,
        const AscendC::LocalTensor<float> &MaxTensor,
        const AscendC::LocalTensor<float> &tempMaxTensor,
        uint32_t curRowNum,
        uint32_t subMRound,
        uint32_t kSeqTile,
        uint32_t kSeqTileRound)
    {
        // 广播最大值
        AscendC::Brcb(tempMaxTensor.ReinterpretCast<uint32_t>(), MaxTensor.ReinterpretCast<uint32_t>(),
                      subMRound / FLOAT_BLOCK_SIZE_SOFTMAX, AscendC::BrcbRepeatParams(1, 8));
        // 向量减
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t subIdx = 0; subIdx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++subIdx) {
            AscendC::Sub<float, false>(
                dst[subIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
                src[subIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
                tempMaxTensor,
                (uint64_t)0,
                curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, 1));
        }
        // 尾块处理
        if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
            SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
            AscendC::Sub<float, false>(
                dst[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                src[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                tempMaxTensor,
                (uint64_t)0,
                curRowNum,
                AscendC::BinaryRepeatParams(
                    1, 1, 0, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, 1));
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // 每行求最大值，大序列分块
    CATLASS_DEVICE
    void ReduceMaxRepeatMSoftmax(
        const AscendC::LocalTensor<float> &dst,
        const AscendC::LocalTensor<float> &src,
        const AscendC::LocalTensor<float> &tempTensor,
        uint32_t curRowNum,
        uint32_t kSeqTile,
        uint32_t kSeqTileRound)
    {
        if (kSeqTile <= FLOAT_VECTOR_SIZE_SOFTMAX) {
            SetMaskSoftmax(kSeqTile);
            AscendC::WholeReduceMax<float, false>(
                dst, src, (int32_t)0, curRowNum, 1, 1,
                kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            AscendC::DataCopy(tempTensor, src, AscendC::DataCopyParams(curRowNum, HALF_VECTOR_SIZE_SOFTMAX / BLOCK_SIZE,
                (kSeqTileRound - FLOAT_VECTOR_SIZE_SOFTMAX) / FLOAT_BLOCK_SIZE_SOFTMAX, 0));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t rowmaxIdx = 1; rowmaxIdx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++rowmaxIdx) {
                AscendC::Max<float, false>(
                    tempTensor,
                    tempTensor,
                    src[rowmaxIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
                    (uint64_t)0,
                    curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
                SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
                AscendC::Max<float, false>(
                    tempTensor,
                    tempTensor,
                    src[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                    (uint64_t)0,
                    curRowNum,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, 8, 8, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            AscendC::WholeReduceMax<float, false>(
                dst, tempTensor, (int32_t)0, curRowNum, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        }
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void SubCoreComputeSoftmax(
        AscendC::GlobalTensor<ElementP> gOutput,
        AscendC::GlobalTensor<ElementS> gInput,
        const LayoutP &layoutOutput,
        const LayoutS &layoutInput,
        uint32_t nIdx,
        uint32_t softmaxPingPongFlag,
        uint32_t &glFlag,
        float tor,
        uint32_t kvSplitCoreNum,
        AscendC::LocalTensor<ElementP> &tvUbTensor16,
        AscendC::LocalTensor<float> &lpUbTensor32,
        AscendC::LocalTensor<float> &lsUbTensor,
        AscendC::LocalTensor<float> &lmUbTensor,
        AscendC::LocalTensor<float> &hmUbTensor,
        AscendC::LocalTensor<float> &gmUbTensor,
        AscendC::LocalTensor<float> &dmUbTensor,
        AscendC::LocalTensor<float> &llUbTensor,
        AscendC::LocalTensor<float> &tvUbTensor,
        CopyGmToUbS &copyGmToUbS,
        CopyUbToGmP &copyUbToGmP)
    {
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t kSeqTile = layoutInput.shape(1);
        uint32_t kSeqTileRound = layoutInput.stride(0);
        uint32_t subMRound = (curRowNum + 16 - 1) / 16 * 16;
        uint32_t sub_m_d64 = (curRowNum + 63) / 64; // up aligned to 128
        uint64_t dmUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_DM_UB_SIZE_SOFTMAX);
        uint64_t llUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_LL_UB_SIZE_SOFTMAX);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        
        // Copy S from GM to UB using Tile API
        // Create layout for UB (destination) - same shape as input but with proper stride
        LayoutS layoutDstUB(curRowNum, kSeqTile, kSeqTileRound);
        copyGmToUbS(lsUbTensor, gInput, layoutDstUB, layoutInput);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // 缩放：ls = S * tor
        // muls scale_value
        for (uint32_t mulsIdx = 0; mulsIdx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++mulsIdx) {
            AscendC::Muls<float, false>(
                lsUbTensor[mulsIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
                lsUbTensor[mulsIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
                tor,
                (uint64_t)0,
                curRowNum,
                AscendC::UnaryRepeatParams(1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
        }
        if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
            SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
            AscendC::Muls<float, false>(
                lsUbTensor[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                lsUbTensor[kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX * FLOAT_VECTOR_SIZE_SOFTMAX],
                tor,
                (uint64_t)0,
                curRowNum,
                AscendC::UnaryRepeatParams(1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));

            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // *** lm = rowmax(ls)
        ReduceMaxRepeatMSoftmax(lmUbTensor, lsUbTensor, lpUbTensor32, curRowNum, kSeqTile, kSeqTileRound);

        // Online Softmax
        if (nIdx != 0) {
            AscendC::Max<float, false>(
                hmUbTensor,
                lmUbTensor,
                gmUbTensor,
                (uint64_t)0,
                sub_m_d64,
                AscendC::BinaryRepeatParams(
                    1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(
                dmUbTensor[dmUbOffsetCurCycle],
                gmUbTensor,
                hmUbTensor,
                (uint64_t)0,
                sub_m_d64,
                AscendC::BinaryRepeatParams(
                    1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::DataCopy(hmUbTensor, lmUbTensor, AscendC::DataCopyParams(1, subMRound / FLOAT_BLOCK_SIZE_SOFTMAX, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
        }
        // *** gm = hm
        AscendC::DataCopy(gmUbTensor, hmUbTensor, AscendC::DataCopyParams(1, subMRound / FLOAT_BLOCK_SIZE_SOFTMAX, 0, 0));
        AscendC::PipeBarrier<PIPE_V>();

        // 跨核Flash Decoding同步
        if (kvSplitCoreNum != 1) {
            if (nIdx == 0) {
                if (glFlag == 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    glFlag = 0;
                }
            }
        }

        // *** ls = ls - hm_block
        TensorSubValueRepeatMSoftmax(lsUbTensor, lsUbTensor,
                              hmUbTensor, tvUbTensor,
                              curRowNum, subMRound, kSeqTile, kSeqTileRound);

        AscendC::Exp<float, false>(
            lsUbTensor,
            lsUbTensor,
            (uint64_t)0,
            (curRowNum * kSeqTileRound + FLOAT_VECTOR_SIZE_SOFTMAX - 1) / FLOAT_VECTOR_SIZE_SOFTMAX,
            AscendC::UnaryRepeatParams(1, 1, 8, 8));

        AscendC::PipeBarrier<PIPE_V>();
        // *** lp = castfp32to16(ls)
        if (std::is_same<ElementP, bfloat16_t>::value) {
            AscendC::Cast<ElementP, float, false>(
                tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                (curRowNum * kSeqTileRound + FLOAT_VECTOR_SIZE_SOFTMAX - 1) / FLOAT_VECTOR_SIZE_SOFTMAX,
                AscendC::UnaryRepeatParams(1, 1, 4, 8));
        } else {
            AscendC::Cast<ElementP, float, false>(
                tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                (curRowNum * kSeqTileRound + FLOAT_VECTOR_SIZE_SOFTMAX - 1) / FLOAT_VECTOR_SIZE_SOFTMAX,
                AscendC::UnaryRepeatParams(1, 1, 4, 8));
        }

        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        // Copy P from UB to GM using Tile API
        // Create layout for UB (source) - same shape as output but with proper stride
        LayoutP layoutSrcUB(curRowNum, kSeqTile, kSeqTileRound);
        copyUbToGmP(gOutput, tvUbTensor16, layoutOutput, layoutSrcUB);

        // *** ll = rowsum(ls32)
        ReduceSumRepeatMSoftmax(llUbTensor[llUbOffsetCurCycle], lsUbTensor, curRowNum, kSeqTile, kSeqTileRound);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();
    }
};

CATLASS_GLOBAL void MLAFp16(
    uint64_t fftsAddr,
    GM_ADDR q,
    GM_ADDR qRope,
    GM_ADDR k,
    GM_ADDR kRope,
    GM_ADDR blockTables,
    GM_ADDR o,
    GM_ADDR s,
    GM_ADDR p,
    GM_ADDR oTmp,
    GM_ADDR oUpdate,
    GM_ADDR oCoreTmp,
    GM_ADDR l,
    GM_ADDR tiling
) {
    // Set FFTS address
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;
    using ElementQ = half;
    using LayoutQ = layout::RowMajor;
    using ElementK = half;
    using LayoutK = layout::ColumnMajor;
    using ElementV = half;
    using LayoutV = layout::RowMajor;
    using ElementS = float;
    using LayoutS = layout::RowMajor;
    using ElementP = half;
    using LayoutP = layout::RowMajor;
    using ElementO = half;
    using LayoutO = layout::RowMajor;
    using ElementMask = half;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;

    // L1TileShape::K must be embdding
    using L1TileShape = GemmShape<128, 128, 576>;
    using L0TileShape = L1TileShape;

    // GEMM Block模块，实现Flash MLA的P * V
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2MLAPV;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShape, L0TileShape, PType, VType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中当前O基块的更新
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using EpilogueMLARescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLARescaleO, OType, OUpdateType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中flash decoding
    using lType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    constexpr uint32_t ComputeEleNum = 6144;
    using EpilogueMLAFDRescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLAFDRescaleO<ComputeEleNum>, OType, lType>;

    // Kernel level - BlockMmadQK, BlockMmadPV and EpilogueMLASoftmax are opened, pass types directly instead
    using MLAKernel =
        MLAKernel<ArchTag, L1TileShape, ElementQ, LayoutQ, ElementK, LayoutK, ElementS, LayoutS,
                  ElementP, LayoutP, ElementV, LayoutV, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
    typename MLAKernel::Params params{q, qRope, k, kRope, blockTables, o, s, p, oTmp, oUpdate, oCoreTmp, l, tiling};

    // call kernel
    MLAKernel mla;
    mla(params);
}

CATLASS_GLOBAL void MLABf16(
    uint64_t fftsAddr,
    GM_ADDR q,
    GM_ADDR qRope,
    GM_ADDR k,
    GM_ADDR kRope,
    GM_ADDR blockTables,
    GM_ADDR o,
    GM_ADDR s,
    GM_ADDR p,
    GM_ADDR oTmp,
    GM_ADDR oUpdate,
    GM_ADDR oCoreTmp,
    GM_ADDR l,
    GM_ADDR tiling
) {
    // Set FFTS address
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;
    using ElementQ = __bf16;
    using LayoutQ = layout::RowMajor;
    using ElementK = __bf16;
    using LayoutK = layout::ColumnMajor;
    using ElementV = __bf16;
    using LayoutV = layout::RowMajor;
    using ElementS = float;
    using LayoutS = layout::RowMajor;
    using ElementP = __bf16;
    using LayoutP = layout::RowMajor;
    using ElementO = __bf16;
    using LayoutO = layout::RowMajor;
    using ElementMask = __bf16;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;

    // L1TileShape::K must be embdding
    using L1TileShape = GemmShape<128, 128, 576>;
    using L0TileShape = L1TileShape;

    // GEMM Block模块，实现Flash MLA的P * V
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2MLAPV;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShape, L0TileShape, PType, VType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中当前O基块的更新
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using EpilogueMLARescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLARescaleO, OType, OUpdateType, OTmpType>;

    // Epilogue Block模块，实现Flash MLA中flash decoding
    using lType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    constexpr uint32_t ComputeEleNum = 6144;
    using EpilogueMLAFDRescaleO =
        Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLAFDRescaleO<ComputeEleNum>, OType, lType>;

    // Kernel level - BlockMmadQK, BlockMmadPV and EpilogueMLASoftmax are opened, pass types directly instead
    using MLAKernel =
        MLAKernel<ArchTag, L1TileShape, ElementQ, LayoutQ, ElementK, LayoutK, ElementS, LayoutS,
                  ElementP, LayoutP, ElementV, LayoutV, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
    typename MLAKernel::Params params{q, qRope, k, kRope, blockTables, o, s, p, oTmp, oUpdate, oCoreTmp, l, tiling};

    // call kernel
    MLAKernel mla;
    mla(params);
}