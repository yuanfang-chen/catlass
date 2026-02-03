/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_utils.h
 * \brief
 */

#ifndef FLASH_ATTENTION_KERNEL_UTILS_H
#define FLASH_ATTENTION_KERNEL_UTILS_H

#include "catlass/catlass.hpp"
using namespace Catlass;
using namespace AscendC;

constexpr uint32_t CV_RATIO = 2;
constexpr uint32_t NUM2 =2;
constexpr uint32_t KERNEL_TASK_NUM = 3;

template <typename T>
CATLASS_DEVICE T Min(T a, T b) {
    return (a > b) ? b : a;
}

struct FAIKernelParams {
    GM_ADDR q;
    GM_ADDR k;
    GM_ADDR v;
    GM_ADDR mask;
    GM_ADDR blockTables;
    GM_ADDR actualQseqlen;
    GM_ADDR actualKvseqlen;
    GM_ADDR o;
    GM_ADDR tiling;
    // Methods
    CATLASS_DEVICE
    FAIKernelParams() {
    }
    CATLASS_DEVICE
    FAIKernelParams(GM_ADDR q_,
                    GM_ADDR k_,
                    GM_ADDR v_,
                    GM_ADDR mask_,
                    GM_ADDR blockTables_,
                    GM_ADDR actualQseqlen_,
                    GM_ADDR actualKvseqlen_,
                    GM_ADDR o_,
                    GM_ADDR tiling_)
        : q(q_)
        , k(k_)
        , v(v_)
        , mask(mask_)
        , blockTables(blockTables_)
        , actualQseqlen(actualQseqlen_)
        , actualKvseqlen(actualKvseqlen_)
        , o(o_)
        , tiling(tiling_) {
    }
};

static constexpr uint64_t SYNC_MODE = 4;
static constexpr uint64_t SYNC_C1_V1_FLAG[2] = {0, 1};
static constexpr uint64_t SYNC_V1_C2_FLAG[3] = {2, 3, 4};
static constexpr uint64_t SYNC_C2_V2_FLAG[2] = {5, 6};

constexpr uint64_t MM2_RES_INTRA_EVENT[2] = {7, 8}; // mm2ResIntraEvent
constexpr uint64_t MM1_RES_INTRA_EVENT[2] = {9, 10}; //mm1ResIntraEvent

struct CubeCoordInfo {
    uint32_t curBIdx;
    uint32_t s1Coord;
    uint32_t s2Coord;
};

struct RunParamStr {  // 分核与切块需要使用到参数
    int64_t boIdx;
    int64_t s1oIdx;
    int64_t n2oIdx;
    int64_t goIdx;
    int32_t s2LoopStartIdx;        /* S2方向的循环控制信息 souter层确定 */
    int32_t s2LoopEndIdx;          /* S2方向的循环控制信息 souter层确定 */
    int64_t s2LineStartIdx = 0;    /* S2方向按行的起始位置 */
    int64_t s2LineEndIdx;          /* S2方向按行的结束位置 */
    uint32_t s1RealSize;
    uint32_t halfS1RealSize;
    uint32_t firstHalfS1RealSize;
    int64_t actualS1Size;      /* Q的actualSeqLength */
    int64_t actualS2Size;    /* KV的actualSeqLength */
    int64_t s1LoopTimes;
};

struct RunInfo {
    int64_t s2StartIdx; /* s2的起始位置*/
    int64_t s2EndIdx;
    int64_t s2LoopCount; /* s2循环当前的循环index */
    int64_t s2LoopStartIdx;
    int64_t s2LoopLimit;
    int64_t s1oIdx = 0; /* s1轴的index */
    int64_t boIdx = 0; /* b轴的index */
    int64_t n2oIdx = 0; /* n2轴的index */
    int64_t goIdx = 0; /* g轴的index */
    int32_t s1RealSize;
    int32_t halfS1RealSize; /* vector侧实际的s1基本块大小，如果Cube基本块=128，那么halfS1RealSize=64 */
    int32_t firstHalfS1RealSize; /* 当s1RealSize不是2的整数倍时，v0比v1少计算一行，计算subblock偏移的时候需要使用v0的s1 size */
    int32_t s2RealSize; /* s2方向基本块的真实长度 */
    int32_t vec2S1BaseSize; /* vector2侧开循环之后，经过切分的S1大小，例如把64切分成两份32 */
    int64_t taskId;
    int64_t multiCoreInnerIdx = 0;
    int64_t actualS1Size; /* 非TND场景=总s1Size, Tnd场景下当前batch对应的s1 */
    int64_t actualS2Size; /* 非TND场景=总s2Size, Tnd场景下当前batch对应的s2 */
    uint8_t taskIdMod2;
    uint8_t taskIdMod3;
    uint8_t multiCoreIdxMod2 = 0;
    uint8_t multiCoreIdxMod3 = 0;
    int64_t blockTableOffset;
};

#define COMMON_CONST_INFO \
    /* 全局的基本块信息 */ \
    uint32_t s1BaseSize; \
    uint32_t s2BaseSize; \
    int64_t dSize; \
    int64_t gSize; /* g轴的大小 */ \
    int64_t n1Size; \
    int64_t n2Size; \
    int64_t s1Size; /* s1总大小 */ \
    int64_t s2Size; /* s2总大小 */ \
    /* 轴的乘积 */ \
    int64_t s2D; \
    int64_t gD; \
    int64_t n2D; \
    int64_t s1OuterSize; \
    uint8_t layoutType; \
    uint8_t subBlockIdx;\
    float scaleValue; \

#define INFER_CONST_INFO \
    /* 推理新增 */ \
    bool isActualLenDimsNull; /* 判断是否有actualseq */ \
    bool isActualLenDimsKVNull; /* 判断是否有actualseq_kv */ \
    \
    uint32_t actualSeqLenSize; /* 用户输入的actualseq的长度 */ \
    uint32_t actualSeqLenKVSize; /* 用户输入的actualseq_kv的长度 */ \
    /* service mm1 mm2 pageAttention */ \
    uint32_t blockTableDim2; \
    uint32_t blockSize; \
    uint32_t paLayoutType; \
    uint32_t paBlockNumSum; \
    /* GS1不合轴场景，外层循环是B、N2、G，内层循环S1，headNumRatio = gSize */ \
    uint32_t headNumRatio; \
    uint32_t bnStartIdx; \
    uint32_t bnEndIdx; \
    uint32_t actualSeqLengthsSize; \
    uint32_t actualSeqLengthsKVSize; \
    bool isActualSeqLengthsNull; \
    bool isActualSeqLengthsKVNull

#define CV_SHARED_PARAMS \
    /* base params */ \
    uint32_t bSize;  \
    /* special params */  \
    uint32_t attenMaskS1Size;  \
    uint32_t attenMaskS2Size;  \
    /* core params */ \
    volatile int64_t multiCoreInnerOffset;  /* 二次赋值的变量需要volatile修饰 */ \
    volatile int64_t multiCoreInnerLimit;  /* 二次赋值的变量需要volatile修饰 */ \
    uint32_t coreNum

struct ConstInfo {
    COMMON_CONST_INFO;
    INFER_CONST_INFO;
    CV_SHARED_PARAMS;
};

struct AttenMaskInfo {
    int64_t attenMaskShapeType;
    int64_t attenMaskS1Size;
    int64_t attenMaskS2Size;
    int64_t attenMaskOffsetPre;
};

constexpr uint16_t SHIFT_NUM_6 = 6;
constexpr uint16_t ADD_NUM_63 = 63;
CATLASS_DEVICE constexpr uint16_t Align64Func(uint16_t data) {
    return (data + ADD_NUM_63) >> SHIFT_NUM_6 << SHIFT_NUM_6;
}
CATLASS_DEVICE constexpr uint16_t Align(uint16_t data, uint16_t baseSize) {
    return (data - 1) / baseSize * baseSize + baseSize;
}

CATLASS_DEVICE inline void ComputeParamBatch(RunParamStr& runParam, const ConstInfo &constInfo,
    const AttenMaskInfo &attenMaskInfo, __gm__ int64_t *actualSeqQlenAddr,
    __gm__ int64_t *actualSeqKvlenAddr)
{
    int64_t actualS1Size = 0;
    int64_t actualS2Size = 0;
    int64_t actualSeqMin = 1;
    int64_t actualSeqKVMin = 1;
    if (constInfo.isActualSeqLengthsNull) {
        actualS1Size = constInfo.s1Size;
    } else {
        actualS1Size = (constInfo.actualSeqLenSize == actualSeqMin) ? actualSeqQlenAddr[0] :
            actualSeqQlenAddr[runParam.boIdx];
    }
    if (constInfo.isActualSeqLengthsNull) {
        actualS2Size = constInfo.s2Size;
    } else {
        actualS2Size = (constInfo.actualSeqLenKVSize == actualSeqKVMin) ? 
            actualSeqKvlenAddr[0] : actualSeqKvlenAddr[runParam.boIdx];
    }

    runParam.actualS1Size = actualS1Size;
    runParam.actualS2Size = actualS2Size;
}

template <uint32_t s1TemplateType>
CATLASS_DEVICE inline void ComputeS1LoopInfo(RunParamStr& runParam, const ConstInfo &constInfo, bool lastBN,
    int64_t nextGs1Idx)
{
    constexpr int32_t s1BaseSize = static_cast<int32_t>(s1TemplateType);
    int32_t s1LoopTimes = CeilDiv(runParam.actualS1Size, s1BaseSize);
    // 不是最后一个bn, 赋值souterBlockNum
    if (!lastBN) {
        runParam.s1LoopTimes = s1LoopTimes;
    } else { // 最后一个bn, 从数组下一个元素取值
        runParam.s1LoopTimes = nextGs1Idx == 0 ? s1LoopTimes : nextGs1Idx;
    }
}

template <uint32_t s1TemplateType>
CATLASS_DEVICE inline void ComputeParamS1(RunParamStr& runParam, const ConstInfo &constInfo,
    uint32_t sOuterLoopIdx, __gm__ int64_t *actualSeqQlenAddr)
{
    int64_t cubeSOuterOffset = sOuterLoopIdx * (uint32_t)s1TemplateType;
    if (runParam.actualS1Size == 0) {
        runParam.s1RealSize = 0;
    } else {
        runParam.s1RealSize = Min((uint32_t)s1TemplateType, (uint32_t)(runParam.actualS1Size - cubeSOuterOffset));
    }

    runParam.halfS1RealSize = (runParam.s1RealSize + 1) >> 1;
    runParam.firstHalfS1RealSize = runParam.halfS1RealSize;
    if (constInfo.subBlockIdx == 1) {
        runParam.halfS1RealSize = runParam.s1RealSize - runParam.halfS1RealSize;
    }
}

template <uint32_t s2TemplateType>
CATLASS_DEVICE inline void ComputeS2LoopInfo(RunParamStr& runParam, const ConstInfo &constInfo)
{
    constexpr int32_t s2BaseSize = static_cast<int32_t>(s2TemplateType);
    runParam.s2LineStartIdx = 0;
    runParam.s2LineEndIdx = runParam.actualS2Size;
    runParam.s2LoopStartIdx = 0;
    runParam.s2LoopEndIdx = (runParam.s2LineEndIdx + s2BaseSize - 1) / s2BaseSize;
}

#endif // FLASH_ATTENTION_KERNEL_UTILS_H
