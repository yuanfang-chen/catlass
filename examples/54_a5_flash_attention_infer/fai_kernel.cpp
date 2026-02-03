/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/debug.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "tla/layout.hpp"

#include "golden.hpp"
#include "helper.hpp"

#include "kernel_operator.h"

#include "fai_kernel_utils.h"
#include "tiling_data_def.h"

using namespace Catlass;
using namespace tla;
using namespace AscendC;

template <
    class BlockMmadQK,
    class BlockMmadPV,
    class EpilogueOnlineSoftmax,
    class EpilogueRescaleO,
    bool PAGED_CACHE_FLAG>
class FAInferKernel {
  public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutTagQ = typename BlockMmadQK::LayoutTagA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutTagK = typename BlockMmadQK::LayoutTagB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutTagS = typename BlockMmadQK::LayoutTagC;

    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutTagP = typename BlockMmadPV::LayoutTagA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutTagV = typename BlockMmadPV::LayoutTagB;

    using ElementMask = typename EpilogueOnlineSoftmax::ElementMask;
    using LayoutTagMask = typename EpilogueOnlineSoftmax::LayoutTagMask;

    using ElementOTmp = typename EpilogueRescaleO::ElementOTmp;
    using LayoutTagOTmp = typename EpilogueRescaleO::LayoutTagOTmp;
    using ElementO = typename EpilogueRescaleO::ElementO;
    using LayoutTagO = typename EpilogueRescaleO::LayoutTagO;

    static constexpr uint32_t s1TemplateType = tla::get<0>(L1TileShape{});
    static constexpr uint32_t s2TemplateType = tla::get<1>(L1TileShape{});
    static constexpr uint32_t dTemplateType = tla::get<2>(L1TileShape{});

    static constexpr uint32_t MM2_LEFT_SIZE = s1TemplateType * s2TemplateType * sizeof(ElementP);

    // Methods
    CATLASS_DEVICE
    FAInferKernel() {
    }

    CATLASS_DEVICE void Init(FAIKernelParams const& params)
    {
        // 获取当前aic idx 和sub blockidx
        if ASCEND_IS_AIC {
            this->blockIdx = AscendC::GetBlockIdx();
        } else {
            this->blockIdx = AscendC::GetBlockIdx() >> 1;
        }
        
        this->subBlockIdx = AscendC::GetSubBlockIdx();
        constInfo.subBlockIdx = this->subBlockIdx;

        // 调用Tiling接口
        auto faTilingStruct = (__gm__ FATilingData*)params.tiling;
        auto &inputParamsRegbase = faTilingStruct->inputParamsRegbase;
        this->constInfo.scaleValue = static_cast<float>(inputParamsRegbase.scaleValue);
        this->constInfo.bSize = inputParamsRegbase.bSize;
        this->constInfo.n1Size = inputParamsRegbase.n1Size;
        this->constInfo.n2Size = inputParamsRegbase.n2Size;
        this->constInfo.gSize = inputParamsRegbase.gSize;
        this->constInfo.s1Size = inputParamsRegbase.s1Size;
        this->constInfo.s2Size = inputParamsRegbase.s2Size;
        this->constInfo.dSize = inputParamsRegbase.dSize;
        this->constInfo.layoutType = inputParamsRegbase.layoutType;
        this->constInfo.attenMaskS1Size = inputParamsRegbase.attenMaskS1Size;
        this->constInfo.attenMaskS2Size = inputParamsRegbase.attenMaskS2Size;
    
        this->constInfo.headNumRatio = inputParamsRegbase.headNumRatio;
        this->constInfo.actualSeqLengthsSize = inputParamsRegbase.actualSeqLengthsSize;
        this->constInfo.actualSeqLengthsKVSize = inputParamsRegbase.actualSeqLengthsKVSize;
        this->constInfo.isActualSeqLengthsNull = inputParamsRegbase.isActualSeqLengthsNull;
        this->constInfo.isActualSeqLengthsKVNull = inputParamsRegbase.isActualSeqLengthsKVNull;

        // pageAttention
        if constexpr (PAGED_CACHE_FLAG) {
            this->constInfo.blockTableDim2 = inputParamsRegbase.blockTableDim2;
            this->constInfo.blockSize = inputParamsRegbase.blockSize;
            this->constInfo.paLayoutType = inputParamsRegbase.paLayoutType;
            this->constInfo.paBlockNumSum = inputParamsRegbase.paBlockNumSum;
        }
    
        auto &multiCoreParamsRegbase = faTilingStruct->multiCoreParamsRegbase;
        this->constInfo.s1OuterSize = multiCoreParamsRegbase.s1OuterSize;
        this->constInfo.coreNum = multiCoreParamsRegbase.coreNum;
        /* 多核切分偏移计算 */
        this->constInfo.multiCoreInnerOffset = multiCoreParamsRegbase.sparseStartIdx[this->blockIdx];
        this->constInfo.multiCoreInnerLimit = multiCoreParamsRegbase.sparseStartIdx[this->blockIdx + 1];
        this->constInfo.bnStartIdx = multiCoreParamsRegbase.bnStartIdx[this->blockIdx];
        this->constInfo.bnEndIdx = multiCoreParamsRegbase.bnStartIdx[this->blockIdx + 1];

        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM2_RES_INTRA_EVENT[0]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM2_RES_INTRA_EVENT[1]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM1_RES_INTRA_EVENT[0]);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM1_RES_INTRA_EVENT[1]);

        this->constInfo.s1BaseSize = s1TemplateType;
        this->constInfo.s2BaseSize = s2TemplateType;
        this->constInfo.gD = inputParamsRegbase.gSize * inputParamsRegbase.dSize;

        constInfo.s2D = constInfo.s2Size * constInfo.dSize;
        constInfo.n2D = constInfo.n2Size * constInfo.dSize;

        for(int i = 0; i < NUM2; i++){
            bmm1TensorList[i] = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
            ubBufAddrStart += MM1_RESULT_SIZE;
            bmm2TensorList[i] = resource.ubBuf.template GetBufferByByte<ElementOTmp>(ubBufAddrStart);
            ubBufAddrStart += MM2_RESULT_SIZE;
        }

        if ASCEND_IS_AIV {
            for(int i = 0; i < KERNEL_TASK_NUM; i++){
                sumUb[i] = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
                ubBufAddrStart += SHARE_UB_SIZE;
                expUb[i] =  resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
                ubBufAddrStart += SHARE_UB_SIZE;
                maxUb[i] =  resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
                ubBufAddrStart += SHARE_UB_SIZE;
            }
        }

        // 初始化全局L1
        for(int i = 0; i < KERNEL_TASK_NUM; i++){
            mm2AL1TensorList[i] = resource.l1Buf.template GetBufferByByte<ElementP>(l1BufAddrStart + i * MM2_LEFT_SIZE);
        }
        l1BufAddrStart += KERNEL_TASK_NUM * MM2_LEFT_SIZE;
    }

    CATLASS_DEVICE void operator()(FAIKernelParams const &params) {
        // Init
        Init(params); // 初始化ConstInfo，初始化L1/UB
        uint32_t l0CBufAddrStart = 0;
        BlockMmadQK blockMmadMmadQK(resource, l1BufAddrStart, l0CBufAddrStart);
        BlockMmadPV blockMmadMmadPV(resource, l1BufAddrStart, l0CBufAddrStart);
        EpilogueOnlineSoftmax epilogueOnlineSoftmax(resource, constInfo.scaleValue, ubBufAddrStart);
        EpilogueRescaleO epilogueRescaleO(resource, ubBufAddrStart);

        // Get blockIdx
        int32_t blockNum = this->constInfo.coreNum;
        if (this->blockIdx >= blockNum) {
            return;
        }

        int64_t b = this->constInfo.bSize;
        int64_t n1 = this->constInfo.n1Size;
        int64_t s1 = this->constInfo.s1Size;
        int64_t n2 = this->constInfo.n2Size;
        int64_t s2 = this->constInfo.s2Size;
        int64_t g = this->constInfo.gSize;
        int64_t d = this->constInfo.dSize;
        int64_t blockSize = this->constInfo.blockSize;
        if constexpr (PAGED_CACHE_FLAG) {
            s2 = RoundUp(s2, blockSize);
        }
        // Init Tensor
        AscendC::GlobalTensor<ElementQ> gmQ;
        gmQ.SetGlobalBuffer((__gm__ ElementQ *)params.q);
        // Create TLA layouts for kernel usage
        auto layoutQ = MakeLayout<ElementQ, LayoutTagQ>(b * s1 , n2 * g * d);
        auto tensorQWithLayout = tla::MakeTensor(gmQ, layoutQ, Arch::PositionGM{});

        AscendC::GlobalTensor<ElementK> gmK;
        gmK.SetGlobalBuffer((__gm__ ElementK *)params.k);
        auto layoutK = MakeLayout<ElementK, LayoutTagK>(n2 * d, b * s2);
        auto tensorKWithLayout = tla::MakeTensor(gmK, layoutK, Arch::PositionGM{});
        
        AscendC::GlobalTensor<ElementV> gmV;
        gmV.SetGlobalBuffer((__gm__ ElementV *)params.v);
        auto layoutV = MakeLayout<ElementV, LayoutTagV>(b * s2, n2 * d);
        auto tensorVWithLayout = tla::MakeTensor(gmV, layoutV, Arch::PositionGM{});

        AscendC::GlobalTensor<ElementMask> gmMask;
        gmMask.SetGlobalBuffer((__gm__ ElementMask *)params.mask);
        auto layoutMask = MakeLayout<ElementMask, LayoutTagMask>(b * s1, s2);
        auto tensorMaskWithLayout = tla::MakeTensor(gmMask, layoutMask, Arch::PositionGM{});

        // BlockTable
        AscendC::GlobalTensor<int32_t> tensorTable;
        tensorTable.SetGlobalBuffer((__gm__ int32_t*)params.blockTables);

        AscendC::GlobalTensor<ElementO> attentionOutGm;
        AscendC::GlobalTensor<ElementP> workspaceGm;
        attentionOutGm.SetGlobalBuffer((__gm__ ElementO *)params.o);
        auto layoutO = MakeLayout<ElementO, LayoutTagO>(b * s1, n2 * g * d);
        auto attentionOutGmWithLayout = tla::MakeTensor(attentionOutGm, layoutO, Arch::PositionGM{});

        __gm__ int64_t *actualSeqQlenAddr;
        __gm__ int64_t *actualSeqKvlenAddr;

        uint32_t maxBlockNumPerBatch = this->constInfo.blockTableDim2;

        // Main process loop
        
        // 确定核内切分起点
        int64_t gS1StartIdx;
        uint32_t bnStartIdx;
        uint32_t bnEndIdx;
        int64_t s2LoopLimit;
        int64_t nextGs1Idx = this->constInfo.multiCoreInnerLimit;
        bnStartIdx = this->constInfo.bnStartIdx;
        gS1StartIdx = this->constInfo.multiCoreInnerOffset;
        if (likely((this->constInfo.coreNum - 1) > this->blockIdx)) {
            bnEndIdx = this->constInfo.bnEndIdx;
            if (nextGs1Idx != 0) {
                bnEndIdx++;
            }
        } else {
            bnEndIdx = this->constInfo.bSize * this->constInfo.n2Size *
                this->constInfo.headNumRatio;
        }

        // 初始化CV流水状态信息
        int64_t taskId = 0;
        bool notLast = true;
        bool isLastBmm1 = false;
        // 注意这里不等于0是因为，推理的在SetRunInfo中第一次也需要赋值runInfo.s1oIdx，boIdx，n2oIdx，goIdx
        int64_t multiCoreInnerIdx = 1;
        for (uint32_t bnIdx = bnStartIdx; bnIdx < bnEndIdx; ++bnIdx) {
            bool lastBN = (bnIdx == bnEndIdx - 1);
            runParam.boIdx = bnIdx / (this->constInfo.n2Size * this->constInfo.headNumRatio);
            runParam.n2oIdx = (bnIdx / this->constInfo.headNumRatio) % this->constInfo.n2Size; // 切核逻辑，先N2G再B
            ComputeParamBatch(runParam, this->constInfo, this->attenMaskInfo, // 计算runParam中参数值
                actualSeqQlenAddr, actualSeqKvlenAddr);
            ComputeS1LoopInfo<s1TemplateType>(runParam, this->constInfo, lastBN, nextGs1Idx);
            int64_t tempGS1End = lastBN ? (runParam.s1LoopTimes + 3) : runParam.s1LoopTimes;
            for (int64_t gS1Index = gS1StartIdx; gS1Index < tempGS1End; ++gS1Index) {
                bool notLastThreeLoop = true;
                bool notLastTwoLoop = true;
                if (lastBN) {
                    int32_t extraGS1 = gS1Index - runParam.s1LoopTimes;
                    switch (extraGS1) {
                        case -1:
                            isLastBmm1 = true;
                            break;
                        case 0:
                            notLastThreeLoop = false;
                            break;
                        case 1:
                            notLastThreeLoop = false;
                            notLastTwoLoop = false;
                            break;
                        case 2:
                            notLast = false;
                            notLastThreeLoop = false;
                            notLastTwoLoop = false;
                            break;
                        default:
                            break;
                    }
                }
                if (notLastThreeLoop) {
                    this->ComputeAxisIdxByBnAndGs1(bnIdx, gS1Index, runParam);
                    ComputeParamS1<s1TemplateType>(
                        runParam, this->constInfo, gS1Index, (__gm__ int64_t *)params.actualQseqlen);
                    ComputeS2LoopInfo<s2TemplateType>(runParam, this->constInfo);
                    s2LoopLimit = runParam.s2LoopEndIdx - 1;
                } else {
                    runParam.s2LoopStartIdx = 0;
                    s2LoopLimit = 0;
                }
                for (int64_t s2LoopCount = runParam.s2LoopStartIdx; s2LoopCount <= s2LoopLimit; ++s2LoopCount) {
                    if (notLastThreeLoop) {
                        RunInfo &runInfo1 = runInfo[taskId & 3];
                        this->SetRunInfo(runInfo1, runParam, taskId, s2LoopCount, s2LoopLimit,
                                        multiCoreInnerIdx);
                        if ASCEND_IS_AIC {
                            CalcS2Coord(runInfo1, this->constInfo);
                            CalcS1Coord(runInfo1, this->constInfo);

                            if constexpr (PAGED_CACHE_FLAG) {
                                uint32_t maxBlockNumPerBatch = this->constInfo.blockTableDim2;
                                uint64_t blockTableBaseOffset = runInfo1.boIdx * maxBlockNumPerBatch; // 块表的基偏移量
                                uint32_t curS2Idx = runInfo1.s2LoopCount * this->constInfo.s2BaseSize;
                                uint64_t blockIdOffset = curS2Idx / this->constInfo.blockSize; // 获取block table上的索引
                                runInfo1.blockTableOffset = blockTableBaseOffset + blockIdOffset;
                            }
                            auto actualShape = tla::MakeShape(runInfo1.s1RealSize, runInfo1.s2RealSize, this->constInfo.dSize); 
                            auto layoutMM1O = tla::MakeLayout<ElementS, LayoutTagS>(runInfo1.s1RealSize, s2TemplateType);
                            auto tensorMM1OWithLayout = tla::MakeTensor(bmm1TensorList[runInfo1.taskIdMod2] , layoutMM1O, Arch::PositionUB{});

                            auto tensorInQ = GetTile(
                                tensorQWithLayout,
                                tla::MakeCoord(runInfo1.boIdx * s1 + coordInfo[runInfo1.taskIdMod3].s1Coord, runInfo1.n2oIdx * g * d + runInfo1.goIdx * d),
                                tla::MakeShape(runInfo1.s1RealSize, this->constInfo.dSize)
                            );
                            auto kCoord = runInfo1.n2oIdx * d;
                            auto nCoord = coordInfo[runInfo1.taskIdMod3].curBIdx * s2;
                            if constexpr (!PAGED_CACHE_FLAG) {
                                nCoord += coordInfo[runInfo1.taskIdMod3].s2Coord;
                            }
                            auto tensorInK = GetTile(
                                tensorKWithLayout,
                                tla::MakeCoord(kCoord, nCoord),
                                tla::MakeShape(this->constInfo.dSize, runInfo1.s2RealSize)
                            );

                            auto tensorInTable = tensorTable[runInfo1.blockTableOffset];

                            bool isFirstLoop = (runInfo1.s2LoopCount == runInfo1.s2LoopStartIdx) ? true : false;
                            bool isLastUpdate = (runInfo1.s2LoopCount == runInfo1.s2LoopLimit) ? true : false;

                            blockMmadMmadQK(
                                tensorInQ, tensorInK, tensorMM1OWithLayout, 
                                tensorInTable, actualShape,
                                runInfo1.taskIdMod2, this->constInfo.blockSize, isFirstLoop, isLastUpdate
                            );

                            CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_C1_V1_FLAG[runInfo1.taskIdMod2]); // fixpip将结果搬运到UB后，设置SYNC_C1_V1_FLAG
                            CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_C1_V1_FLAG[runInfo1.taskIdMod2]); // fixpip将结果搬运到UB后，设置SYNC_C1_V1_FLAG
                        }
                    }
                    
                    if (taskId > 0 && notLastTwoLoop) {
                        if ASCEND_IS_AIV {
                            auto &runInfo3 = runInfo[(taskId + 3) & 3];
                            auto &taskIdMod2 = runInfo3.taskIdMod2;
                            auto &taskIdMod3 = runInfo3.taskIdMod3;
                            auto &multiCoreIdxMod3 = runInfo3.multiCoreIdxMod3;
                            bool isFirstLoop = (runInfo3.s2LoopCount == runInfo3.s2LoopStartIdx) ? true : false;
                            CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_C1_V1_FLAG[taskIdMod2]); // 等待bmm1完成/等待SYNC_C1_V1_FLAG置位
                            auto bmm1Layout = tla::MakeLayout<ElementS, LayoutTagS>(runInfo3.halfS1RealSize, runInfo3.s2RealSize);
                            auto bmm1Tensor= tla::MakeTensor(bmm1TensorList[taskIdMod2], bmm1Layout, Arch::PositionUB{});
                            auto l1Vf1OutLayout = tla::MakeLayout<ElementP, LayoutTagP>(s1TemplateType, s2TemplateType);
                            auto l1Vf1OutTensor = tla::MakeTensor(mm2AL1TensorList[taskIdMod3], l1Vf1OutLayout, Arch::PositionL1{});

                            auto l1Vf1OutTile = GetTile(
                                l1Vf1OutTensor,
                                tla::MakeCoord(constInfo.subBlockIdx * runInfo3.firstHalfS1RealSize, 0),
                                tla::MakeShape(runInfo3.halfS1RealSize, s2TemplateType)
                            );

                            int64_t bOffset = runInfo3.boIdx * s1;
                            int64_t s1Offset = runInfo3.s1oIdx * s1TemplateType + runInfo3.firstHalfS1RealSize * constInfo.subBlockIdx;
                            int64_t s2Offset = runInfo3.s2LoopCount * s2TemplateType;

                            auto gmMaskTile = GetTile(
                                tensorMaskWithLayout,
                                tla::MakeCoord(bOffset + s1Offset, s2Offset),
                                tla::MakeShape(runInfo3.halfS1RealSize, runInfo3.s2RealSize)
                            );

                            epilogueOnlineSoftmax(
                                l1Vf1OutTile, 
                                sumUb[multiCoreIdxMod3], maxUb[multiCoreIdxMod3], expUb[taskIdMod3],
                                bmm1Tensor, gmMaskTile,
                                !isFirstLoop,
                                taskIdMod2,
                                MM1_RES_INTRA_EVENT[taskIdMod2], SYNC_V1_C2_FLAG[taskIdMod3]
                            );
                        }
                    }
                    if (taskId > 1 && notLast) {
                        if ASCEND_IS_AIC {
                            RunInfo &runInfo2 = runInfo[(taskId + 2) & 3];
                            auto &taskIdMod2 = runInfo2.taskIdMod2;
                            auto &taskIdMod3 = runInfo2.taskIdMod3;
                            CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE1>(SYNC_V1_C2_FLAG[taskIdMod3]);
                            CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE1>(16 + SYNC_V1_C2_FLAG[taskIdMod3]);

                            auto layoutMM2O = tla::MakeLayout<ElementOTmp, LayoutTagOTmp>(runInfo2.s1RealSize, dTemplateType);
                            auto mm2OutTensor = tla::MakeTensor(bmm2TensorList[taskIdMod2], layoutMM2O, Arch::PositionUB{});

                            auto layoutVec1O = tla::MakeLayout<ElementP, LayoutTagP>(s1TemplateType, s2TemplateType);
                            auto mm2AL1Tensor = tla::MakeTensor(mm2AL1TensorList[taskIdMod3], layoutVec1O, Arch::PositionL1{});
                            auto kCoord = coordInfo[runInfo2.taskIdMod3].curBIdx * s2;
                            auto nCoord = runInfo2.n2oIdx * d;
                            if constexpr (!PAGED_CACHE_FLAG) {
                                kCoord += coordInfo[runInfo2.taskIdMod3].s2Coord;
                            }
                            auto tensorInV = GetTile(
                                tensorVWithLayout,
                                tla::MakeCoord(kCoord, nCoord),
                                tla::MakeShape(runInfo2.s2RealSize, this->constInfo.dSize)
                            );
                            auto actualShape = tla::MakeShape(runInfo2.s1RealSize, dTemplateType, runInfo2.s2RealSize);
                            auto tensorInTableV = tensorTable[runInfo2.blockTableOffset];
                            blockMmadMmadPV(
                                mm2AL1Tensor, tensorInV, mm2OutTensor, 
                                tensorInTableV, actualShape,
                                taskIdMod2, this->constInfo.blockSize
                            );
                            CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(SYNC_C2_V2_FLAG[runInfo2.taskIdMod2]); // fixpip将结果搬运到UB后，设置SYNC_C2_V2_FLAG
                            CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(16 + SYNC_C2_V2_FLAG[runInfo2.taskIdMod2]); // fixpip将结果搬运到UB后，设置SYNC_C2_V2_FLAG
                        }
                    }
                    if (taskId > 2) {
                        if ASCEND_IS_AIV {
                            RunInfo &runInfo3 = runInfo[(taskId + 1) & 3];
                            auto &taskIdMod2 = runInfo3.taskIdMod2;
                            auto &taskIdMod3 = runInfo3.taskIdMod3;
                            auto &multiCoreIdxMod3 = runInfo3.multiCoreIdxMod3;
                            
                            bool isFirstLoop = (runInfo3.s2LoopCount == runInfo3.s2LoopStartIdx) ? true : false;
                            bool isLastUpdate = (runInfo3.s2LoopCount == runInfo3.s2LoopLimit) ? true : false;
                            CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(SYNC_C2_V2_FLAG[taskIdMod2]); // 等待bmm2完成/等待SYNC_C2_V2_FLAG置位
                            auto bmm2Layout = MakeLayout<ElementOTmp, LayoutTagOTmp>(runInfo3.halfS1RealSize, dTemplateType);
                            auto bmm2Tensor = tla::MakeTensor(bmm2TensorList[taskIdMod2], bmm2Layout, Arch::PositionUB{});
                            int64_t bOffset = runInfo3.boIdx * s1;
                            int64_t s1Offset = runInfo3.s1oIdx * s1TemplateType + runInfo3.firstHalfS1RealSize * constInfo.subBlockIdx;
                            int64_t n2Offset = runInfo3.n2oIdx * g * d;
                            int64_t dOffset = runInfo3.goIdx * d;
                            
                            auto attenOutGmTile = GetTile(
                                attentionOutGmWithLayout, 
                                tla::MakeCoord(bOffset + s1Offset, n2Offset + dOffset),//b * s1, n2 * g * d
                                tla::MakeShape(runInfo3.halfS1RealSize, dTemplateType)
                            );
                            epilogueRescaleO(
                                attenOutGmTile, 
                                expUb[taskIdMod3], sumUb[multiCoreIdxMod3], bmm2Tensor, 
                                isFirstLoop, isLastUpdate, 
                                MM2_RES_INTRA_EVENT[taskIdMod2]
                            );
                        }
                    }
                    ++taskId;
                }
                ++multiCoreInnerIdx;
            }
            gS1StartIdx = 0;
        }
    }

  private:
    
    static constexpr uint32_t dTemplateAlign64 = Align64Func((uint16_t)dTemplateType);
    static constexpr uint32_t MM1_RESULT_SIZE = s1TemplateType / CV_RATIO * s2TemplateType * sizeof(ElementS);
    static constexpr uint32_t MM2_RESULT_SIZE = s1TemplateType / CV_RATIO * dTemplateAlign64 * sizeof(ElementOTmp);
    static constexpr uint32_t SHARE_UB_SIZE = CeilDiv(s1TemplateType, NUM2) * sizeof(ElementS);
    
    AscendC::LocalTensor<ElementS> bmm1TensorList[NUM2];
    AscendC::LocalTensor<ElementP> mm2AL1TensorList[KERNEL_TASK_NUM];
    AscendC::LocalTensor<ElementOTmp> bmm2TensorList[NUM2];
    AscendC::LocalTensor<ElementS> expUb[KERNEL_TASK_NUM];
    AscendC::LocalTensor<ElementS> sumUb[KERNEL_TASK_NUM];
    AscendC::LocalTensor<ElementS> maxUb[KERNEL_TASK_NUM];
    ConstInfo constInfo;
    AttenMaskInfo attenMaskInfo;
    uint32_t blockIdx;
    uint32_t subBlockIdx;

    RunInfo runInfo[4]; // 最内层循环S2参数
    RunParamStr runParam; //外层参数
    uint32_t l1BufAddrStart = 0;
    uint32_t ubBufAddrStart = 0;

    Arch::Resource<ArchTag> resource;

    /* =====================运行时变量==================== */
    CubeCoordInfo coordInfo[3];

    // =========================================== private functions ===========================================
    CATLASS_DEVICE inline void ComputeAxisIdxByBnAndGs1(
        int64_t bnIndex, int64_t gS1Index, RunParamStr &runParam)
    {

        runParam.goIdx = bnIndex % this->constInfo.headNumRatio;
        runParam.s1oIdx = gS1Index % this->constInfo.s1OuterSize;
    }

    CATLASS_DEVICE inline void SetRunInfo(
        RunInfo &runInfo, RunParamStr &runParam, int64_t taskId, int64_t s2LoopCount, int64_t s2LoopLimit, int64_t multiCoreInnerIdx)
    {
        runInfo.s2StartIdx = runParam.s2LineStartIdx;
        runInfo.s2LoopStartIdx = runParam.s2LoopStartIdx;
        runInfo.s2EndIdx = runParam.s2LineEndIdx;
        runInfo.s2LoopCount = s2LoopCount;
        if (runInfo.multiCoreInnerIdx != multiCoreInnerIdx) {
            runInfo.s1oIdx = runParam.s1oIdx;
            runInfo.boIdx = runParam.boIdx;
            runInfo.n2oIdx = runParam.n2oIdx;
            runInfo.goIdx = runParam.goIdx;
            runInfo.multiCoreInnerIdx = multiCoreInnerIdx;
            runInfo.multiCoreIdxMod2 = multiCoreInnerIdx & 1;
            runInfo.multiCoreIdxMod3 = multiCoreInnerIdx % 3;
        }

        runInfo.taskId = taskId;
        runInfo.taskIdMod2 = taskId & 1;
        runInfo.taskIdMod3 = taskId % 3;
        runInfo.s2LoopLimit = s2LoopLimit;

        runInfo.actualS1Size = runParam.actualS1Size;
        runInfo.actualS2Size = runParam.actualS2Size;
        this->ComputeBmm1Tail(runInfo, runParam);
        runInfo.boIdx = runParam.boIdx;
    }

    CATLASS_DEVICE inline void ComputeBmm1Tail(
        RunInfo &runInfo, RunParamStr &runParam)
    {
        // ------------------------S1 Base Related---------------------------
        runInfo.s1RealSize = runParam.s1RealSize;
        runInfo.halfS1RealSize = runParam.halfS1RealSize;
        runInfo.firstHalfS1RealSize = runParam.firstHalfS1RealSize;
        runInfo.vec2S1BaseSize = runInfo.halfS1RealSize;

        // ------------------------S2 Base Related----------------------------
        runInfo.s2RealSize = this->constInfo.s2BaseSize;
        if ((runInfo.s2LoopCount + 1) * runInfo.s2RealSize > runInfo.s2EndIdx) {
            runInfo.s2RealSize = runInfo.s2EndIdx - runInfo.s2LoopCount * runInfo.s2RealSize;
        }
    }

    CATLASS_DEVICE inline void CalcS1Coord(RunInfo &runInfo,
        ConstInfo &constInfo)
    {
        // 计算s1方向偏移
        coordInfo[runInfo.taskIdMod3].s1Coord = runInfo.s1oIdx * this->constInfo.s1BaseSize;
    }

    CATLASS_DEVICE inline void CalcS2Coord(RunInfo &runInfo,
        ConstInfo &constInfo)
    {
        coordInfo[runInfo.taskIdMod3].s2Coord = runInfo.s2StartIdx +
            (runInfo.s2LoopCount - runInfo.s2LoopStartIdx) * this->constInfo.s2BaseSize;
        coordInfo[runInfo.taskIdMod3].curBIdx = runInfo.boIdx;
    }
};

template <class Dtype>
CATLASS_GLOBAL void FAInferTla(
    GM_ADDR q,
    GM_ADDR k,
    GM_ADDR v,
    GM_ADDR mask,
    GM_ADDR blockTables,
    GM_ADDR o,
    GM_ADDR actualQseqlen,
    GM_ADDR actualKvseqlen,
     GM_ADDR tiling, GM_ADDR ptrDump = nullptr
) {
    using ArchTag = Arch::AtlasA5;
    using ElementQ = Dtype;
    using LayoutTagQ = layout::RowMajor;
    using ElementK = Dtype;
    using LayoutTagK = layout::ColumnMajor;
    using ElementV = Dtype;
    using LayoutTagV = layout::RowMajor;
    using ElementS = float;
    using LayoutTagS = layout::RowMajor;
    using ElementP = Dtype;
    using LayoutTagP = layout::zN;
    using LayoutTagPTmp = layout::ColumnMajor;
    using ElementO = Dtype;
    using LayoutTagO = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutTagMask = layout::RowMajor;
    using ElementOTmp = float;
    using LayoutTagOTmp = layout::RowMajor;
    // L1TileShape::K must be embdding
    using L1TileShape = tla::Shape<_128, _128, _128>;
    using L0TileShape = L1TileShape;
    // GEMM Block模块，实现Flash Attention Infer的Q * K^T
    constexpr bool enablePaFlag = false;
    constexpr bool enableMaskFlag = false;
    using DispatchPolicyQK = Gemm::MmadAtlasA5FAIQK<enablePaFlag>;
    using TileCopyQK = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementQ, LayoutTagQ, ElementK, LayoutTagK, ElementS, LayoutTagS, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadQK = Gemm::Tile::TileMmadTla<ArchTag, ElementQ, typename TileCopyQK::LayoutTagL1A>;
    using BlockMmadQK= Gemm::Block::BlockMmadTla<
        DispatchPolicyQK, L1TileShape, L0TileShape, ElementQ, ElementK, ElementS, void, TileCopyQK, TileMmadQK>;

    // Epilogue Block模块，实现Flash Attention Infer中当前S基块的softmax
    using DispatchPolicySoftmax = Epilogue::EpilogueAtlasA5FASoftmax<enableMaskFlag>;
    using TileCopySoftmax = Epilogue::Tile::TileCopySoftmax<
        ArchTag, ElementMask, ElementP, LayoutTagMask, LayoutTagPTmp, LayoutTagP>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<
        DispatchPolicySoftmax, L1TileShape, ElementP, ElementS, ElementMask, TileCopySoftmax>;

    // GEMM Block模块，实现Flash Attention Infer的P * V
    using DispatchPolicyPV = Gemm::MmadAtlasA5FAIPV<enablePaFlag>; 
    using TileCopyPV = Gemm::Tile::PackedTileCopyTlaToUB<
        ArchTag, ElementP, LayoutTagP, ElementV, LayoutTagV, ElementOTmp, LayoutTagV, void, Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using TileMmadPV = Gemm::Tile::TileMmadTla<ArchTag, ElementP, typename TileCopyPV::LayoutTagL1A>;
    using BlockMmadPV = Gemm::Block::BlockMmadTla<
        DispatchPolicyPV, L1TileShape, L0TileShape, ElementP, ElementV, ElementOTmp, void, TileCopyPV, TileMmadPV>;

    // Epilogue Block模块，实现Flash Attention Infer中当前O基块的更新
    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA5FARescaleO;
    using TileCopyRescaleO = Epilogue::Tile::TileCopyRescaleO<ArchTag, ElementO, LayoutTagO, LayoutTagOTmp>;
    using EpilogueRescaleO = Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, L1TileShape, ElementO, ElementOTmp, TileCopyRescaleO>;

    using FAInferKernel = FAInferKernel<
        BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO, enablePaFlag>;
    FAIKernelParams params{q, k, v, mask, blockTables, actualQseqlen, actualKvseqlen, o, tiling};
    // call kernel
    FAInferKernel flashAttnInfer;
    flashAttnInfer(params);
}