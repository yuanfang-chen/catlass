/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>
#include <string>

#include "tiling_data_def.h"

namespace FAInferTiling {
constexpr int64_t SPARSE_MODE_INT_MAX = 2147483647;
constexpr int32_t SPARSE_MODE_NO_MASK = 0;
constexpr int32_t SPARSE_MODE_ALL_MASK = 1;
constexpr int32_t SPARSE_MODE_LEFT_UP = 2;
constexpr int32_t SPARSE_MODE_RIGHT_DOWN = 3;

constexpr int32_t BLOCK_BASE_SIZE = 128; // TODO L1/L0仅支持128

constexpr uint32_t FLOAT16SIZE = 2;
constexpr uint32_t FLOAT32SIZE = 4;
constexpr int64_t GM_ALIGN = 512;

constexpr uint32_t CV_RATIO = 2;

const int32_t WORKSPACE_BLOCK_SIZE_DB = 131072;

struct FAInfo {
    int64_t numTokens = 0;

    int64_t batchSize = 0;
    int64_t numOfHeads = 0;
    int64_t numOfKVHeads = 0;
    int64_t seqSize = 0;
    int64_t seqInnerSize = 0;
    int64_t headSize = 0;

    uint32_t numBlocks = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;

    uint32_t maskType = SPARSE_MODE_NO_MASK;
    float scaleValue = 1.0;
    int64_t *actualSeqLengths{nullptr};
    int64_t *actualSeqLengthsKV{nullptr};
};



template <typename T>
static auto CeilDivision(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T>
static auto CalcTailSize(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    T mod = num1 % num2;
    return mod != 0 ? mod : num2;
}

void GetPreNextTokensLeftUp(FATilingData& tilingData,
    int64_t actualSeqLength, int64_t actualSeqLengthKV, int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp) {
    auto &baseParams = tilingData.inputParamsRegbase;
    int64_t preTokens = SPARSE_MODE_INT_MAX;
    int64_t nextTokens = SPARSE_MODE_INT_MAX;
    if (baseParams.get_attenMaskCompressMode() == SPARSE_MODE_LEFT_UP) {
        preTokens = SPARSE_MODE_INT_MAX;
        nextTokens = 0;
    }
    if (baseParams.get_attenMaskCompressMode() == SPARSE_MODE_RIGHT_DOWN) {
        preTokensLeftUp = SPARSE_MODE_INT_MAX;
        nextTokensLeftUp = actualSeqLengthKV - actualSeqLength;
    } else {
        preTokensLeftUp = preTokens;
        nextTokensLeftUp = nextTokens;
    }
}

// 函数内部不处理prefix逻辑，prefix场景下入参需自行传入actualSeqLengthKV + prefix
void FixParamWithRowInvalid(int64_t& actualSeqLength, int64_t actualSeqLengthKV,
    int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp) {
    // 若出现行无效，需要重新计算nexttokens，pretokens，actualseqlen，以便正确计算分核核数
    int64_t nextTokensError = (nextTokensLeftUp < 0) ? -nextTokensLeftUp : 0;
    int64_t preTokensError = (actualSeqLength > actualSeqLengthKV + preTokensLeftUp) ?
        (actualSeqLength - actualSeqLengthKV - preTokensLeftUp) : 0;

    // 若出现上方行无效，需要重新计算nexttokens，pretokens，actualseqlen
    nextTokensLeftUp += nextTokensError;
    preTokensLeftUp -= nextTokensError;
    actualSeqLength -= nextTokensError;

    // 若出现下方行无效，需要重新计算actualseqlen
    actualSeqLength -= preTokensError;
}

int64_t GetCutBlockNums(int64_t blockSeqLengthKV, int64_t blockSeqLength,
        int64_t sInner, int64_t sOuter, int64_t token) {
    if (sInner == 0 || sOuter == 0) {
        return 0;
    }
    int64_t blockNums = 0;
    int64_t blockToken = token > 0 ? ((token + sInner - 1) / sInner * sInner) : (token / sInner * sInner);
    int64_t outDivIn = sOuter > sInner ? sOuter / sInner : 1;
    int64_t InDivOut = sInner > sOuter ? sInner / sOuter : 1;
    int64_t tolerance = 0;
    int64_t smallSize = 0;
    if (outDivIn >= 1) {
        tolerance = outDivIn;
        smallSize = sInner;
    } else {
        tolerance = InDivOut;
        smallSize = sOuter;
    }
    int64_t innerCutBlockNums = (blockSeqLengthKV - blockToken) / smallSize - tolerance;
    int64_t innerCutBlockLeftNums = -blockToken / smallSize - tolerance;
    int64_t innerCutBlockDownNums = (blockSeqLengthKV - blockSeqLength- blockToken) / smallSize - tolerance;
    int64_t tmpInnerCutBlockNums = (innerCutBlockNums > 0) ? (innerCutBlockNums % tolerance + innerCutBlockNums) *
        (innerCutBlockNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
    blockNums += tmpInnerCutBlockNums;
    int64_t tmpInnerCutBlockLeftNums = (innerCutBlockLeftNums > 0) ? (innerCutBlockLeftNums % tolerance + innerCutBlockLeftNums) *
        (innerCutBlockLeftNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
    blockNums -= tmpInnerCutBlockLeftNums;
    int64_t tmpInnerCutBlockDownNums = (innerCutBlockDownNums > 0) ? (innerCutBlockDownNums % tolerance + innerCutBlockDownNums) *
        (innerCutBlockDownNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
    blockNums -= tmpInnerCutBlockDownNums;
    return blockNums;
}

int64_t GetCalcBlockNumsOneHead(int64_t actualSeqLength, int64_t actualSeqLengthKV,
    int64_t sOuterSize, int64_t sInnerSize, int64_t preTokensLeftUp, int64_t nextTokensLeftUp, bool isAttenMaskUsed) {
    if (!isAttenMaskUsed) {
        int64_t outerBlockNums = (actualSeqLength + sOuterSize - 1) / sOuterSize;
        int64_t innerBlockNums = (actualSeqLengthKV + sInnerSize - 1) / sInnerSize;
        int64_t toCalcBlockNums = innerBlockNums * outerBlockNums;
        return toCalcBlockNums;
    } else {
        int64_t innerBlockNums = (actualSeqLengthKV + static_cast<int64_t>(sInnerSize) - 1) /
            static_cast<int64_t>(sInnerSize);
        int64_t blockSeqLengthKV = innerBlockNums * static_cast<int64_t>(sInnerSize);
        int64_t outerBlockNums = (actualSeqLength + static_cast<int64_t>(sOuterSize) - 1) /
            static_cast<int64_t>(sOuterSize);
        int64_t blockSeqLength = outerBlockNums * static_cast<int64_t>(sOuterSize);
        int64_t toCalcBlockNums = innerBlockNums * outerBlockNums;
        // Must meet this condition : pretoken + nexttoken > 0
        toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize),
            static_cast<int64_t>(sOuterSize), nextTokensLeftUp);
        toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize),
            static_cast<int64_t>(sOuterSize), blockSeqLengthKV - blockSeqLength + preTokensLeftUp);
        return toCalcBlockNums;
    }
}

int64_t GetSInnerBlockNums(int64_t sInnerIndexStart, int64_t sInnerIndexEnd,
    int64_t innerBlockNums) {
    int64_t sInnerBlockNums = 0;

    if (sInnerIndexEnd < 0) {
        sInnerBlockNums = 0;
    } else if (sInnerIndexEnd < innerBlockNums) {
        sInnerBlockNums = (sInnerIndexStart < 0) ? (sInnerIndexEnd + 1) : (sInnerIndexEnd - sInnerIndexStart + 1);
    } else {
        int64_t tmpSInnerBlockNums = sInnerIndexStart < innerBlockNums ? innerBlockNums - sInnerIndexStart : 0;
        sInnerBlockNums = (sInnerIndexStart < 0) ? innerBlockNums : tmpSInnerBlockNums;
    }

    return sInnerBlockNums;
}

void ComputeSplitNBSeq(FATilingData& tilingData, uint32_t batchSize,
    const size_t tilingElementArrayLen, std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV,
    int64_t sOuterSize, int64_t sInnerSize, double coreWightTarget, uint32_t& curCore) {
    auto &baseParams = tilingData.inputParamsRegbase;
    std::vector<uint32_t> coreSposEnd(tilingElementArrayLen, 0U);
    std::vector<uint32_t> bnStartIdx(tilingElementArrayLen, 0U);
    std::vector<int64_t> gS1StartIdx(tilingElementArrayLen, 0L);
    // Temporary algorithm to be optimized
    int64_t curWight = 0;
    uint32_t tmpCoreNidEnd = 0; // actual seq为0时不分配核
    uint32_t tmpCoreSidEnd = 0;
    uint32_t tmpCoreSposEnd = 0;
    for (uint32_t sIdx = 0; sIdx < batchSize; sIdx++) {
        for (uint32_t headNum = 0; headNum < baseParams.get_n1Size(); headNum++) {
            // 针对行无效情况修正actualseqlen
            int64_t preTokensLeftUp = 0;
            int64_t nextTokensLeftUp = 0;
            GetPreNextTokensLeftUp(tilingData, actualSeqLengths[sIdx], actualSeqLengthsKV[sIdx],
                preTokensLeftUp, nextTokensLeftUp);

            FixParamWithRowInvalid(actualSeqLengths[sIdx], actualSeqLengthsKV[sIdx],
                preTokensLeftUp, nextTokensLeftUp);

            int64_t outerBlockNums = (actualSeqLengths[sIdx] + sOuterSize - 1) / sOuterSize;
            int64_t innerBlockNums = (actualSeqLengthsKV[sIdx] + sInnerSize - 1) / sInnerSize;
            for (uint32_t sOuterIndex = 0; sOuterIndex < outerBlockNums; sOuterIndex++) {
                int64_t dif = static_cast<int64_t>(coreWightTarget * double(curCore + 1)) - curWight;
                int64_t sInnerIndexStart = -(preTokensLeftUp > 0 ? (preTokensLeftUp + sInnerSize - 1) /
                    sInnerSize : preTokensLeftUp / sInnerSize);
                int64_t sInnerIndexEnd = nextTokensLeftUp > 0 ? (nextTokensLeftUp + sInnerSize - 1) /
                    sInnerSize : nextTokensLeftUp / sInnerSize;
                
                // The number of innerBlock blocks in each outBlock row represents the calculation amount of each outBlock row.
                int64_t sInnerBlockNums = GetSInnerBlockNums(sInnerIndexStart, sInnerIndexEnd, innerBlockNums);
                if (sInnerBlockNums - dif > dif && !(tmpCoreNidEnd == 0 && tmpCoreSidEnd == 0 && tmpCoreSposEnd == 0)) {
                    curCore += 1;
                    bnStartIdx[curCore] = sIdx * baseParams.get_n1Size() + headNum;
                    gS1StartIdx[curCore] = sOuterIndex;
                }
                tmpCoreNidEnd = headNum + 1;
                tmpCoreSidEnd = sIdx + 1;
                tmpCoreSposEnd = sOuterIndex + 1;

                curWight += sInnerBlockNums;
                preTokensLeftUp -= sOuterSize;
                nextTokensLeftUp += sOuterSize;
            }
        }
    }
    bnStartIdx[curCore + 1] = batchSize * baseParams.get_n1Size();
    gS1StartIdx[curCore + 1] = static_cast<int64_t>(tmpCoreSposEnd);

    std::copy(std::begin(bnStartIdx), std::end(bnStartIdx), std::begin(tilingData.multiCoreParamsRegbase.bnStartIdx));
    std::copy(std::begin(gS1StartIdx), std::end(gS1StartIdx), std::begin(tilingData.multiCoreParamsRegbase.sparseStartIdx));
}

void FillInputParams(const FAInfo &faInfo, FATilingData& tilingData) {
    auto &inputParams = tilingData.inputParamsRegbase;
    inputParams.set_bSize(faInfo.batchSize);
    inputParams.set_n1Size(faInfo.numOfHeads);
    inputParams.set_n2Size(faInfo.numOfKVHeads);
    inputParams.set_gSize(faInfo.numOfHeads / faInfo.numOfKVHeads);
    inputParams.set_s1Size(faInfo.seqSize);
    inputParams.set_s2Size(faInfo.seqInnerSize);
    inputParams.set_dSize(faInfo.headSize);
    inputParams.set_scaleValue(faInfo.scaleValue);

    inputParams.set_layoutType(1);
    inputParams.set_attenMaskCompressMode(faInfo.maskType);

    inputParams.set_headNumRatio(static_cast<uint32_t>(faInfo.numOfHeads / faInfo.numOfKVHeads));
    inputParams.set_blockSize(faInfo.blockSize);
    inputParams.set_blockTableDim2(faInfo.maxBlockNumPerBatch);
    inputParams.set_paBlockNumSum(faInfo.numBlocks);
    inputParams.set_attenMaskS1Size(static_cast<uint32_t>(faInfo.seqSize));
    inputParams.set_attenMaskS2Size(static_cast<uint32_t>(faInfo.seqInnerSize));

    inputParams.set_paLayoutType(1);
}

void FillActualSeqLengths(const FAInfo &faInfo, FATilingData& tilingData,
    std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV) {
    auto &inputParams = tilingData.inputParamsRegbase;
    int64_t batchSize = inputParams.get_bSize();
    bool isActualSeqLengthsNull = (faInfo.actualSeqLengths == nullptr) ? true : false;
    bool isActualSeqLengthsKVNull = (faInfo.actualSeqLengthsKV == nullptr) ? true : false;
    auto actualSeqLengthsSize = (faInfo.actualSeqLengths == nullptr) ? batchSize : 0;
    auto actualSeqLengthsKVSize = (faInfo.actualSeqLengths == nullptr) ? batchSize : 0;
    inputParams.set_isActualSeqLengthsNull(isActualSeqLengthsNull);
    inputParams.set_isActualSeqLengthsKVNull(isActualSeqLengthsKVNull);
    inputParams.set_actualSeqLengthsSize(static_cast<uint32_t>(actualSeqLengthsSize));
    inputParams.set_actualSeqLengthsKVSize(static_cast<uint32_t>(actualSeqLengthsKVSize));
    for (int64_t sIdx = 0; sIdx < batchSize; sIdx++) {
        if (isActualSeqLengthsNull) {
            actualSeqLengths[sIdx] = inputParams.get_s1Size();
        } else {
            actualSeqLengths[sIdx] = faInfo.actualSeqLengths[sIdx];
        }
        if (isActualSeqLengthsKVNull) {
            actualSeqLengthsKV[sIdx] = inputParams.get_s2Size();
        } else {
            actualSeqLengthsKV[sIdx] = faInfo.actualSeqLengthsKV[sIdx];
        }
    }
}

int32_t GetFATilingParam(const FAInfo &faInfo, uint32_t blockDim, FATilingData& faTilingData) {
    // InputParamsRegbase处理
    FillInputParams(faInfo, faTilingData);

    auto &inputParams = faTilingData.inputParamsRegbase;

    int64_t batchSize = inputParams.get_bSize();
    std::vector<int64_t> actualSeqLengths(batchSize);
    std::vector<int64_t> actualSeqLengthsKV(batchSize);

    FillActualSeqLengths(faInfo, faTilingData, actualSeqLengths, actualSeqLengthsKV);

    bool isAttenMaskUsed = faInfo.maskType != SPARSE_MODE_NO_MASK;

    int64_t totalBlockNumsOneHead = 0;

    // 基本块
    constexpr static auto sInnerSize = BLOCK_BASE_SIZE;
    constexpr static auto sOuterSize = BLOCK_BASE_SIZE;
    for (int64_t sIdx = 0; sIdx < batchSize; sIdx++) {
        int64_t actualSeqLengthsTmp = actualSeqLengths[sIdx];
        int64_t preTokensLeftUp = 0;
        int64_t nextTokensLeftUp = 0;
        GetPreNextTokensLeftUp(faTilingData, actualSeqLengths[sIdx], actualSeqLengthsKV[sIdx], preTokensLeftUp,
            nextTokensLeftUp);

        FixParamWithRowInvalid(actualSeqLengthsTmp, actualSeqLengthsKV[sIdx], preTokensLeftUp, nextTokensLeftUp);

        totalBlockNumsOneHead += GetCalcBlockNumsOneHead(actualSeqLengthsTmp, actualSeqLengthsKV[sIdx], sOuterSize,
            sInnerSize, preTokensLeftUp, nextTokensLeftUp, isAttenMaskUsed);
    }

    double coreWeightTarget = (double(totalBlockNumsOneHead * inputParams.get_n1Size()) / double(blockDim));
    int64_t s1OuterSize = (inputParams.get_s1Size() + sOuterSize - 1) / sOuterSize;

    const size_t tilingElementArrayLen = 48UL;
    uint32_t curIndx = 0;
    ComputeSplitNBSeq(faTilingData, batchSize, tilingElementArrayLen, actualSeqLengths, actualSeqLengthsKV,
        sOuterSize, sInnerSize, coreWeightTarget, curIndx);

    int64_t sInnerBlockNum = (inputParams.get_s2Size() + sInnerSize - 1) / sInnerSize;
    int64_t totalSize = (totalBlockNumsOneHead / sInnerBlockNum) * inputParams.get_n1Size();

    faTilingData.multiCoreParamsRegbase.set_s1OuterSize(s1OuterSize);
    faTilingData.multiCoreParamsRegbase.set_coreNum(static_cast<int32_t>(curIndx + 1));
    faTilingData.multiCoreParamsRegbase.set_totalSize(totalSize);
    faTilingData.multiCoreParamsRegbase.set_splitFactorSize(CeilDivision(totalSize, static_cast<int64_t>(curIndx + 1)));
    faTilingData.multiCoreParamsRegbase.set_splitFactorTailSize(CalcTailSize(totalSize, faTilingData.multiCoreParamsRegbase.get_splitFactorSize()));

    return 0;
}

} // namespace FAInferTiling
