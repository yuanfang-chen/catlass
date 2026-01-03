/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SELECT_KERNEL_HALF_H
#define SELECT_KERNEL_HALF_H

#include <limits>
#include "platform_info.h"

enum class PaddingTag : uint8_t { PADDING_NONE = 0, PADDING_ND = 1, PADDING_BLOCK_ND = 2, PADDING_NZ = 3};

double GetBandwidth(uint32_t nValue, uint32_t dValue, uint32_t srcDValue) {
    double a6 = 0.000000000000020146121020;
    double a5 = -0.000000000012456944162142;
    double a4 = -0.000000006738536427145036;
    double a3 = 0.000007301215580838747961;
    double a2 = -0.002146456956750821074703;
    double a1 = 0.312849910814454512664184;
    double a0 = 0.1;
    double unalignBand = a6 * pow(static_cast<double>(dValue), 6) + a5 * pow(static_cast<double>(dValue), 5)
        + a4 * pow(static_cast<double>(dValue), 4) + a3 * pow(static_cast<double>(dValue), 3)
        + a2 * pow(static_cast<double>(dValue), 2) + a1 * static_cast<double>(dValue) + a0;

    if (dValue == srcDValue && dValue <= 128) {
        if (dValue % 16 == 0) {
            unalignBand = 60;
        }
    }
    if (srcDValue >= 65536) {
        unalignBand = 1;
    }

    if (srcDValue % 256 == 0) {
        unalignBand = static_cast<double>(100) / 30 * unalignBand;
    } else if (srcDValue % 128 == 0) {
        unalignBand = static_cast<double>(80) / 30 * unalignBand;
    } else if (srcDValue % 64 == 0) {
        unalignBand = static_cast<double>(50) / 30 * unalignBand;
    } else if (srcDValue % 16 == 0) {
        unalignBand = static_cast<double>(40) / 30 * unalignBand;
    }

    unalignBand = std::min(unalignBand, 80.0);

    if (dValue % 256 == 0) {
        if (nValue < 16) {
            double b2 = -0.003332381309698882569659;
            double b1 = 0.113578920178116271610946;
            double b0 = 0.016102868630357251855667;
            unalignBand = unalignBand * (b2 * pow(nValue, 2) + b1 * nValue + b0);
        }
    } else if (dValue % 32 == 0) {
        if (nValue < 32) {
            double b2 = -0.000298086120946179481978;
            double b1 = 0.045309519479127147167929;
            double b0 = 0.035130178145161221336945;
            unalignBand = unalignBand * (b2 * pow(nValue, 2) + b1 * nValue + b0);
        }

    } else {
        if (nValue < 64) {
            double b3 = 0.000001809180573350345869;
            double b2 = -0.000469676727179688081274;
            double b1 = 0.038963259596073690493867;
            double b0 = 0.003942641759904389614499;
            unalignBand = unalignBand * (b3 * pow(nValue, 3) + b2 * pow(nValue, 2) + b1 * nValue + b0);
        }
    }
    return unalignBand;
}

void GetPaddingTag(TilingParams& tilingParams, PlatformInfo& platformInfo) {
    uint32_t m = tilingParams.m;
    uint32_t n = tilingParams.n;
    uint32_t k = tilingParams.k;
    uint32_t m1 = tilingParams.m1;
    uint32_t n1 = tilingParams.n1;
    uint32_t k1 = tilingParams.k1;
    uint32_t splitkFactor = tilingParams.splitkFactor;

    uint64_t outterAxisA = m;
    uint64_t innerAxisA = k;
    uint32_t nValueA = std::min(m, m1);
    uint32_t dValueA = std::min(k, k1);
    if (static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
        outterAxisA = k;
        innerAxisA = m;
        nValueA = std::min(k, k1);
        dValueA = std::min(m, m1);
    }

    uint64_t outterAxisB = k;
    uint64_t innerAxisB = n;
    uint32_t nValueB = std::min(k, k1);
    uint32_t dValueB = std::min(n, n1);
    if (static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagColumnMajor) {
        outterAxisB = n;
        innerAxisB = k;
        nValueB = std::min(n, n1);
        dValueB = std::min(k, k1);
    }

    double aBandwidthAiv = 30; // single core GB/s
    size_t matrixASize = static_cast<size_t>(m) * k * 2;
    if (matrixASize > 192 * 1024 * 1024) { // L2 cache size
        aBandwidthAiv = 10;
    }
    double aBandwidthBeforePaddingAic = GetBandwidth(nValueA, dValueA, innerAxisA);

    uint32_t tasksAic = CeilDiv(m, m1) * CeilDiv(n, n1) * splitkFactor;
    uint32_t blockDimAic = tasksAic > platformInfo.coreNum ? platformInfo.coreNum : tasksAic;
    if (CeilDiv(m, m1) < blockDimAic / 2 && k <= k1 && CeilDiv(m, m1) <= 2) {
        aBandwidthBeforePaddingAic = aBandwidthBeforePaddingAic / (blockDimAic / CeilDiv(m, m1)) * 1.5;
    }
    double aBandwidthAfterPaddingAic = 80;
    if (nValueA < 16) {
        aBandwidthAfterPaddingAic *= (static_cast<double>(nValueA) / 16);
    }

    double bBandwidthAiv = 30; // single core GB/s
    size_t matrixBSize = static_cast<size_t>(k) * n * 2;
    if (matrixBSize > 192 * 1024 * 1024) { // L2 cache size
        bBandwidthAiv = 10;
    }
    double bBandwidthBeforePaddingAic = GetBandwidth(nValueB, dValueB, innerAxisB);
    if (CeilDiv(n, n1) < blockDimAic / 2 && k <= k1 && CeilDiv(n, n1) <= 2) {
        bBandwidthBeforePaddingAic = bBandwidthBeforePaddingAic / (blockDimAic / CeilDiv(n, n1)) * 1.5;
    }
    double bBandwidthAfterPaddingAic = 80;
    if (nValueB < 16) {
        bBandwidthAfterPaddingAic *= (static_cast<double>(nValueB) / 16);
    }

    uint32_t actualM = std::min(m, m1);
    uint32_t actualN = std::min(n, n1);
    uint32_t roundMax = CeilDiv(CeilDiv(m, m1) * CeilDiv(n, n1) * splitkFactor, platformInfo.coreNum);
    size_t aMaxDataSizeAic = static_cast<size_t>(roundMax) * actualM * CeilDiv(k, splitkFactor) * 2; // Byte
    size_t bMaxDataSizeAic = static_cast<size_t>(roundMax) * actualN * CeilDiv(k, splitkFactor) * 2; // Byte

    // padding simulator
    size_t aMaxDataSizeAiv{0};
    uint32_t tasksAivA{0};
    {
        uint32_t taskRows = 16;
        uint32_t taskCols = 48 * 1024 / 2 / taskRows;
        if (innerAxisA < taskCols) {
            taskCols = innerAxisA;
        }
        if (outterAxisA < taskRows) {
            taskRows = outterAxisA;
        }
        taskCols = RoundUp(innerAxisA / CeilDiv(innerAxisA, taskCols), 16);
        tasksAivA = CeilDiv(outterAxisA, taskRows) * CeilDiv(innerAxisA, taskCols);
        uint32_t maxTasksPerCore = CeilDiv(tasksAivA, platformInfo.coreNum * 2);
        aMaxDataSizeAiv = maxTasksPerCore * taskCols * taskRows * 2;
    }

    size_t bMaxDataSizeAiv{0};
    uint32_t tasksAivB{0};
    {
        uint32_t taskRows = 16;
        uint32_t taskCols = 48 * 1024 / 2 / taskRows;
        if (innerAxisB < taskCols) {
            taskCols = innerAxisB;
        }
        if (outterAxisB < taskRows) {
            taskRows = outterAxisB;
        }
        taskCols = RoundUp(innerAxisB / CeilDiv(innerAxisB, taskCols), 16);
        tasksAivB = CeilDiv(outterAxisB, taskRows) * CeilDiv(innerAxisB, taskCols);
        uint32_t maxTasksPerCore = CeilDiv(tasksAivB, platformInfo.coreNum * 2);
        bMaxDataSizeAiv = maxTasksPerCore * taskCols * taskRows * 2;
    }

    double headCost = 1 + 7 * static_cast<double>(blockDimAic) / platformInfo.coreNum; // us
    if (splitkFactor > 1) {
        headCost = 1;
    }
    double t00 = static_cast<double>(aMaxDataSizeAic) / aBandwidthBeforePaddingAic / 1000
        + static_cast<double>(bMaxDataSizeAic) / bBandwidthBeforePaddingAic / 1000;
    double t01 = static_cast<double>(aMaxDataSizeAic) / aBandwidthBeforePaddingAic / 1000
        + static_cast<double>(bMaxDataSizeAic) / bBandwidthAfterPaddingAic / 1000
        + static_cast<double>(bMaxDataSizeAiv) / bBandwidthAiv / 1000 + headCost;
    double t10 = static_cast<double>(aMaxDataSizeAic) / aBandwidthAfterPaddingAic / 1000
        + static_cast<double>(bMaxDataSizeAic) / bBandwidthBeforePaddingAic / 1000
        + static_cast<double>(aMaxDataSizeAiv) / aBandwidthAiv / 1000 + headCost;
    double t11 = static_cast<double>(aMaxDataSizeAic) / aBandwidthAfterPaddingAic / 1000
        + static_cast<double>(bMaxDataSizeAic) / bBandwidthAfterPaddingAic / 1000
        + static_cast<double>(aMaxDataSizeAiv) / aBandwidthAiv / 1000
        + static_cast<double>(bMaxDataSizeAiv) / bBandwidthAiv / 1000 + headCost + 2;

    double minCost = std::numeric_limits<double>::max();
    PaddingTag paddingTagA = PaddingTag::PADDING_NONE;
    PaddingTag paddingTagB = PaddingTag::PADDING_NONE;
    if (minCost > t00) {
        minCost = t00;
    }
    if (minCost > t01) {
        minCost = t01;
        paddingTagA = PaddingTag::PADDING_NONE;
        paddingTagB = PaddingTag::PADDING_NZ;
    }
    if (minCost > t10) {
        minCost = t10;
        paddingTagA = PaddingTag::PADDING_NZ;
        paddingTagB = PaddingTag::PADDING_NONE;
    }
    if (minCost > t11) {
        minCost = t11;
        paddingTagA = PaddingTag::PADDING_NZ;
        paddingTagB = PaddingTag::PADDING_NZ;
    }

    if ((innerAxisA < 8 || (innerAxisA < 32 && (innerAxisA % 16 != 0))) && outterAxisA > 512) {
        paddingTagA = PaddingTag::PADDING_NZ;
    }
    if ((innerAxisB < 8 || (innerAxisB < 32 && (innerAxisB % 16 != 0))) && outterAxisB > 512) {
        paddingTagB = PaddingTag::PADDING_NZ;
    }

    // When the inner axis dimension is multiple of 8192, meta conflicts occur, requiring padding to improve bandwidth.
    if (outterAxisA >= 2048 && innerAxisA > 8192 && innerAxisA % 8192 == 0) {
        paddingTagA = PaddingTag::PADDING_NZ;
    }
    if (outterAxisB >= 2048 && innerAxisB > 8192 && innerAxisB % 8192 == 0) {
        paddingTagB = PaddingTag::PADDING_NZ;
    }

    PaddingTag paddingTagC = PaddingTag::PADDING_NONE;
    if (static_cast<size_t>(m) * n > 2048 * 2048 && n > 256 && (n % 128 != 0)) {
        size_t totalDataSize = static_cast<size_t>(m) * k * CeilDiv(n, n1) * 2
            + static_cast<size_t>(k) * n * CeilDiv(m, m1) * 2 + static_cast<size_t>(m) * n * 2;
        if (totalDataSize < 192 * 1024 * 1024) { // L2 cache size
            paddingTagC = PaddingTag::PADDING_ND;
        }
    }

    tilingParams.paddingTagA = static_cast<uint8_t>(paddingTagA);
    tilingParams.paddingTagB = static_cast<uint8_t>(paddingTagB);
    tilingParams.paddingTagC = static_cast<uint8_t>(paddingTagC);

    uint32_t blockDim = blockDimAic;
    uint32_t actualTasksAivA{0};
    uint32_t actualTasksAivB{0};
    if (tilingParams.paddingTagA && innerAxisA > 192) {
        actualTasksAivA = tasksAivA;
    }
    if (tilingParams.paddingTagB && innerAxisB > 192) {
        actualTasksAivB = tasksAivB;
    }
    uint32_t actualTasksAiv = std::max(actualTasksAivA, actualTasksAivB);
    uint32_t blockDimAiv = CeilDiv(actualTasksAiv, 2) > platformInfo.coreNum
        ? platformInfo.coreNum : CeilDiv(actualTasksAiv, 2);
    if (tilingParams.paddingTagA || tilingParams.paddingTagB) {
        blockDim = std::max(blockDimAic, blockDimAiv);
    }
    tilingParams.blockDim = blockDim;
}

bool CommonMatmulB16Handler(TilingParams &params, PlatformInfo& platformInfo)
{
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;

    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC, dtype(defalut 0).
    params.tilingKey.SetTilingKey(KernelSerial::Common, params.layoutTagA, params.layoutTagB, 0, 0, 0, 0);
    return true;
}

bool SmallMatmulB16Handler(TilingParams &params, PlatformInfo& platformInfo)
{
    GetPaddingTag(params, platformInfo);
    if (static_cast<PaddingTag>(params.paddingTagA) == PaddingTag::PADDING_NONE
        && static_cast<PaddingTag>(params.paddingTagB) == PaddingTag::PADDING_NONE
        && static_cast<PaddingTag>(params.paddingTagC) == PaddingTag::PADDING_NONE) {

        uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
        if (taskBlocks <= platformInfo.coreNum && params.k <= params.k1) {
            params.tilingKey.SetTilingKey(KernelSerial::Small, params.layoutTagA, params.layoutTagB, 0, 0, 0, 0);
            return true;
        }
    }
    return false;
}

bool PaddingCommonMatmulB16Handler(TilingParams &params, PlatformInfo& platformInfo)
{
    if (params.paddingTagA || params.paddingTagB || params.paddingTagC) {
        params.tilingKey.SetTilingKey(KernelSerial::PaddingCommon, 
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC); 
        return true;
    }
    return false;
}

bool PaddingMultiCoreSplitkMatmulB16Handler(TilingParams& params, PlatformInfo& platformInfo)
{
    uint32_t m = params.m;
    uint32_t n = params.n;
    uint32_t k = params.k;
    uint32_t m1t = 128, n1t = 256, k1t = 256;
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);
    bool cond1 = (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagColumnMajor);
    bool cond2 = (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagRowMajor) && (m > n);
    if (cond1 || cond2) {
        m1t = 256;
        n1t = 128;
    }
    uint32_t blocks = CeilDiv(m, m1t) * CeilDiv(n, n1t);
    uint32_t maxSplitkFactor = 2;
    if (k > 1024) {
        maxSplitkFactor = 4;
    }
    if (k > 2048) {
        maxSplitkFactor = 8;
    }
    if (k > 4096) {
        maxSplitkFactor = 16;
    }
    if (k >= 12288) {
        maxSplitkFactor = platformInfo.coreNum;
    }
    if ((blocks <= platformInfo.coreNum / 2 && k > 5120) || (blocks <= 2 && k > 1024)) {
        params.m1 = m1t;
        params.n1 = n1t;
        params.k1 = k1t;
        params.splitkFactor = std::min(platformInfo.coreNum / blocks, maxSplitkFactor);
        GetPaddingTag(params, platformInfo);
        params.tilingKey.SetTilingKey(KernelSerial::PaddingMultiCoreSplitk, 
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, 0); 
        return true;
    }
    return false;
}

bool PaddingStreamkMatmulB16Handler(TilingParams& params, PlatformInfo& platformInfo)
{
    uint32_t m = params.m;
    uint32_t n = params.n;
    uint32_t k = params.k;
    // Streamk ensures workload balancing by partitioning k, the L1 tile block can use the size with the best bandwidth.
    // The size setting of l1 tile does not need to consider workload balancing.
    uint32_t m1t = 128, n1t = 256, k1t = 256;
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);
    bool cond1 = (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagColumnMajor);
    bool cond2 = (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagRowMajor) && (m > n);
    if (cond1 || cond2) {
        m1t = 256;
        n1t = 128;
    }
    uint32_t blocks = CeilDiv(m, m1t) * CeilDiv(n, n1t);
    uint32_t skBlocks = blocks % platformInfo.coreNum;
    if (blocks > platformInfo.coreNum && blocks < 8 * platformInfo.coreNum && skBlocks > 0
        && skBlocks < 0.8 * platformInfo.coreNum && params.k > 3072) {
            params.m1 = m1t;
            params.n1 = n1t;
            params.k1 = k1t;
            GetPaddingTag(params, platformInfo);
            params.blockDim = platformInfo.coreNum;
            params.tilingKey.SetTilingKey(KernelSerial::PaddingStreamk, 
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, 0); 
        return true;
    }
    return false;
}

uint32_t PaddingSingleCoreSplitkLoadBalance(uint32_t m, uint32_t n, uint32_t m1, uint32_t n1, uint32_t coreNum, bool reuseL1A)
{
    struct LogicBlockCompareInfo {
        uint32_t factor;
        uint32_t tailLogicBlocks; // blocks - coreNum * (logicBlocksPerCore - 1)
        uint32_t tailLogicBlockLen; // CeilDiv(n, n1) - (logicCols-1)*factor  or CeilDiv(m, m1) - (logicRows-1)*factor
    };
    // find best m1Factor/n1Factor in range [8, 16]
    uint32_t minFactor = 8, maxFactor = 16;
    std::vector<LogicBlockCompareInfo> logicBlocksInfoVec(maxFactor-minFactor+1);
    auto compareFunc = [](const LogicBlockCompareInfo &it1, const LogicBlockCompareInfo &it2) {
        if (it1.tailLogicBlocks != it2.tailLogicBlocks) {
            return it1.tailLogicBlocks < it2.tailLogicBlocks;
        } else {
            return it1.tailLogicBlockLen < it2.tailLogicBlockLen;
        }
    };

    if (reuseL1A) {
        for (uint32_t factor = minFactor; factor <= maxFactor; factor++) {
            uint32_t logicRows = CeilDiv(m, m1);
            uint32_t logicCols = CeilDiv(n, n1*factor);
            uint32_t blocks = logicRows * logicCols;
            uint32_t logicBlocksPerCore = CeilDiv(blocks, coreNum);
            uint32_t tailLogicBlocks = blocks - coreNum * (logicBlocksPerCore - 1);
            uint32_t tailLogicBlockLen = CeilDiv(n, n1) - (logicCols - 1) * factor;
            logicBlocksInfoVec[factor-minFactor] = LogicBlockCompareInfo{factor, tailLogicBlocks, tailLogicBlockLen};
        }
        auto maxIter = std::max_element(logicBlocksInfoVec.begin(), logicBlocksInfoVec.end(), compareFunc);
        return maxIter->factor;
    } else {
        for (uint32_t factor = minFactor; factor <= maxFactor; factor++) {
            uint32_t logicRows = CeilDiv(m, m1*factor);
            uint32_t logicCols = CeilDiv(n, n1);
            uint32_t blocks = logicRows * logicCols;
            uint32_t logicBlocksPerCore = CeilDiv(blocks, coreNum);
            uint32_t tailLogicBlocks = blocks - coreNum * (logicBlocksPerCore - 1);
            uint32_t tailLogicBlockLen = CeilDiv(m, m1) - (logicRows - 1) * factor;
            logicBlocksInfoVec[factor-minFactor] = LogicBlockCompareInfo{factor, tailLogicBlocks, tailLogicBlockLen};
        }
        auto maxIter = std::max_element(logicBlocksInfoVec.begin(), logicBlocksInfoVec.end(), compareFunc);
        return maxIter->factor;
    }
}

bool PaddingSingleCoreSplitkForSmallKB16Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);
    uint32_t m = params.m, n = params.n, k = params.k;
    if (k > 512 || k == 1) {
        return false;
    }

    uint32_t m1 = 256, n1 = 256, k1 = 256, m0 = 128, n0 = 256, k0 = 64;
    if (k > 384) { // (384, 512]
        m1 = 256, n1 = 128, k1 = 512, m0 = 256, n0 = 128, k0 = 64;
    } else if (k > 256) { // (256, 384]
        m1 = 256, n1 = 128, k1 = 384, m0 = 256, n0 = 128, k0 = 64;
    }

    uint32_t mnFactor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, true);

    if (n % 256 != 0) { // C unaligned
        if ((m >= 4096 && n >= 4096) || (m >= 2048 && n >= 8192)) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            SetSingleCoreSplitkParams(params, mnFactor, 0, 1, mnFactor);
            params.paddingTagC = 1;
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkForSmallK,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    } else { // C aligned
        if (m >= 2048 && n >= 65536) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            params.paddingTagC = 0;
            SetSingleCoreSplitkParams(params, mnFactor, 0, 1, mnFactor);
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkForSmallK,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    }

    return false;
}

bool PaddingSingleCoreSplitkMatmulB16Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m = params.m, n = params.n, k = params.k;
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);

    // k is not big enough, or AB layout is 10
    // if (k < 20000 || (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagRowMajor)) {
    //     return false;
    // }

    uint32_t m1 = 256, n1 = 128, k1 = 512, m0 = 128, n0 = 128, k0 = 128;

    // -----------------------------------------------------------------------------------------------------------------
    // prefer to reuse L1 A
    if (m <= 64 && (layoutTagB == LayoutTag::TagColumnMajor)) {
        m1 = 64, k1 = 768;
    } else if (m <= 128 && (layoutTagB == LayoutTag::TagColumnMajor)) {
        m1 = 128, k1 = 640;
    } else if (m > 256 && m <= 384) {
        m1 = 384, k1 = 384;
    }
    if (layoutTagB == LayoutTag::TagRowMajor) {
        m1 = 256, n1 = 128, k1 = 256;
    }
    uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
    uint32_t mnFactor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, true);

    // try to reuseL1A
    if (m <= m1) { // m1Cnt=1
        if (blocks < 8 * platformInfo.coreNum || k < 8192) {
            return false;
        }
        SetTile(params, m1, n1, k1, m0, n0, k0);
        GetPaddingTag(params, platformInfo);
        params.paddingTagC = (n % 128 != 0) ? 1 : 0;
        uint32_t splitkFactor = params.paddingTagB ? CeilDiv(k, k1) : 1;
        SetSingleCoreSplitkParams(params, mnFactor, 1, 1, 1, splitkFactor);
        params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        return true;
        // if (blocks > 16 * platformInfo.coreNum) {
        //     SetTile(params, m1, n1, k1, m0, n0, k0);
        //     GetPaddingTag(params, platformInfo);
        //     SetSingleCoreSplitkParams(params, 1, 1, 1, mnFactor);
        //     params.paddingTagC = 1;
        //     params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle,
        //         params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        //     return true;
        // } else {
        //     SetTile(params, m1, n1, k1, m0, n0, k0);
        //     GetPaddingTag(params, platformInfo);
        //     params.paddingTagC = (n % 128 != 0) ? 1 : 0;
        //     uint32_t splitkFactor = (params.paddingTagA || params.paddingTagB) ? CeilDiv(k, k1) : 1;
        //     SetSingleCoreSplitkParams(params, mnFactor, 1, 1, 1, splitkFactor); // outer version mnFactor as swizzleOffset
        //     params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
        //         params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        //     return true;
        // }
    } else if (n >= 1024 && (blocks >= 8*platformInfo.coreNum) && layoutTagB == LayoutTag::TagColumnMajor) {
        uint32_t logicRows = CeilDiv(m, m1);
        uint32_t logicCols = CeilDiv(n, n1*mnFactor);

        if (logicRows * logicCols >= platformInfo.coreNum * 4) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            SetSingleCoreSplitkParams(params, 1, 1, 1, mnFactor);
            params.paddingTagC = 1;
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        } else {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            uint32_t splitkFactor = (params.paddingTagA || params.paddingTagB) ? CeilDiv(k, k1) : 1;
            SetSingleCoreSplitkParams(params, mnFactor, 1, 1, 1, splitkFactor);
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    }

    // -----------------------------------------------------------------------------------------------------------------
    // try to reuse B
    // if (layoutTagA == LayoutTag::TagColumnMajor) {
    //     return false;
    // }
    m1 = 128, n1 = 256, k1 = 512, m0 = 128, n0 = 128, k0 = 128;
    if (n <= 128 && (layoutTagA == LayoutTag::TagRowMajor)) {
        n1 = 128, k1 = 640;
    } else if (n > 256 && n <= 384) {
        n1 = 384, k1 = 384;
    }
    if (layoutTagA == LayoutTag::TagColumnMajor) {
        m1 =128, n1 = 256, k1 = 256;
    }
    blocks = CeilDiv(m, m1) * CeilDiv(n, n1);
    if (blocks < 8 * platformInfo.coreNum) {
        return false;
    }
    mnFactor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, false);

    if (n <= n1) { // n1Cnt == 1
        if (k <= 8192) {
            return false;
        }
        SetTile(params, m1, n1, k1, m0, n0, k0);
        GetPaddingTag(params, platformInfo);
        params.paddingTagC = (n % 128 != 0) ? 1 : 0;
        uint32_t splitkFactor = params.paddingTagA ? CeilDiv(k, k1) : 1;
        SetSingleCoreSplitkParams(params, mnFactor, 0, 1, 1, splitkFactor);
        params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        return true;

        // if (blocks > 16 * platformInfo.coreNum) {
        //     SetTile(params, m1, n1, k1, m0, n0, k0);
        //     GetPaddingTag(params, platformInfo);
        //     SetSingleCoreSplitkParams(params, 1, 0, mnFactor, 1);
        //     params.paddingTagC = 0; // k loop middle version specified 0
        //     params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle,
        //         params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        //     return true;
        // } else {
        //     SetTile(params, m1, n1, k1, m0, n0, k0);
        //     GetPaddingTag(params, platformInfo);
        //     params.paddingTagC = (n % 128 != 0) ? 1 : 0;
        //     uint32_t splitkFactor = (params.paddingTagA || params.paddingTagB) ? CeilDiv(k, k1) : 1;
        //     SetSingleCoreSplitkParams(params, mnFactor, 0, 1, 1, splitkFactor);
        //     params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
        //         params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
        //     return true;
        // }
    } else {
        if (k <= 20000) {
            return false;
        }
        uint32_t logicRows = CeilDiv(m, m1*mnFactor);
        uint32_t logicCols = CeilDiv(n, n1);

        if (logicRows * logicCols >= platformInfo.coreNum * 4) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            SetSingleCoreSplitkParams(params, 1, 0, mnFactor, 1);
            params.paddingTagC = 0; // k loop middle version specified 0
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        } else if (blocks >= 8*platformInfo.coreNum) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTag(params, platformInfo);
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            uint32_t splitkFactor = (params.paddingTagA || params.paddingTagB) ? CeilDiv(k, k1) : 1;
            SetSingleCoreSplitkParams(params, mnFactor, 0, 1, 1, splitkFactor);
            params.tilingKey.SetTilingKey(KernelSerial::PaddingSingleCoreSplitkKLoopOuter,
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC);
            return true;
        }
    }

    return false;
}

void SetSwizzleParamsB16(TilingParams &tilingParams)
{
    if (tilingParams.m > tilingParams.n) {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 0;
    } else {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 1;
    }
}

void SelectKernelB16(TilingParams &tilingParams, PlatformInfo& platformInfo)
{
    // Temporarily store the original layoutTagA and layoutTagB
    uint8_t layoutTagATmp = tilingParams.layoutTagA;
    uint8_t layoutTagBTmp = tilingParams.layoutTagB;
    // When m=1 or n=1, the row-major and column-major matrix layouts are indentical, the matrix can be stored
    // in either format. In such cases, the layout with higher memory transfer bandwidth should be selected.
    if (tilingParams.m == 1 && static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
        tilingParams.layoutTagA = static_cast<uint8_t>(LayoutTag::TagRowMajor);
    }
    if (tilingParams.n == 1 && static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagRowMajor) {
        tilingParams.layoutTagB = static_cast<uint8_t>(LayoutTag::TagColumnMajor);
    }

    // Set default swizzle params
    SetSwizzleParamsB16(tilingParams);

    using HandlerPtr = bool (*)(TilingParams& tilingParams, PlatformInfo& platformInfo);
    HandlerPtr handlers[] = {
        SmallMatmulB16Handler,
        PaddingSingleCoreSplitkForSmallKB16Handler,
        PaddingMultiCoreSplitkMatmulB16Handler,
        PaddingStreamkMatmulB16Handler,
        PaddingSingleCoreSplitkMatmulB16Handler,
        PaddingCommonMatmulB16Handler,
        CommonMatmulB16Handler
    };

    for (auto handler : handlers) {
        if (handler(tilingParams, platformInfo)) {
            break;
        }
    }

    // Restore to the original layout
    tilingParams.layoutTagA = layoutTagATmp;
    tilingParams.layoutTagB = layoutTagBTmp;
}

#endif  // SELECT_KERNEL_HALF_H