/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SELECT_KERNEL_FLOAT_H
#define SELECT_KERNEL_FLOAT_H

#include "platform_info.h"
#include "launch_map.h"
#include <limits>

double GetBandwidthB32(uint32_t nValue, uint32_t dValue, uint32_t srcDValue, double& MAX_BANDWIDTH_AIC) {
    // 带宽数据测试，多项式拟合
    double a6 = -0.000000000000009004592101;
    double a5 = 0.000000000019396510970002;
    double a4 = -0.00000001611519890867614;
    double a3 = 0.000006657887925107158;
    double a2 = -0.0015784588599109292;
    double a1 = 0.3035859339962211;
    double a0 = 4.295633544322609;
    double unalignBand = a6 * pow(static_cast<double>(dValue), 6) + a5 * pow(static_cast<double>(dValue), 5)
    + a4 * pow(static_cast<double>(dValue), 4) + a3 * pow(static_cast<double>(dValue), 3)
    + a2 * pow(static_cast<double>(dValue), 2) + a1 * static_cast<double>(dValue) + a0;

    // dValue=srcDValue时不同对齐情况带宽测试经验数据
    if (dValue == srcDValue) {
        if (dValue <= 64 && dValue>=16 && dValue % 8 == 0) {
            unalignBand = 95;
        }
        else if (dValue % 128 == 0) {
            unalignBand = 95;
        }
        else if (dValue % 64 == 0) {
            unalignBand += 40;
        }
        else if (dValue % 32 == 0) {
            unalignBand += 17;
        }
    }

    // srcDValue大于64K时带宽很低
    if (srcDValue >= 65536) {
        unalignBand = 1;
    }

    // Stride各种对齐情况带宽测试经验数据
    if (srcDValue % 128 == 0) {
        unalignBand = static_cast<double>(100) / 40 * unalignBand;
    } else if (srcDValue % 64 == 0) {
        unalignBand = static_cast<double>(80) / 40 * unalignBand;
    } else if (srcDValue % 32 == 0) {
        unalignBand = static_cast<double>(60) / 40 * unalignBand;
    } else if (srcDValue % 16 == 0) {
        unalignBand = static_cast<double>(50) / 40 * unalignBand;
    }

    unalignBand = std::min(unalignBand, MAX_BANDWIDTH_AIC);

    // dValue多种对齐情况下，nValue影响系数多项式拟合
    if (dValue % 256 == 0) {
        if (nValue < 16) {
            double b2 = -0.004727824537240172;
            double b1 = 0.13718894235979967;
            double b0 = 0.015569563581479779;
            unalignBand = unalignBand * (b2 * pow(nValue, 2) + b1 * pow(nValue, 1) + b0);
        }
    } else if (dValue % 32 == 0) {
        if (nValue < 32) {
            double b2 = -0.0008410977863908918;
            double b1 = 0.055534598197727145;
            double b0 = 0.009854896921994448;
            unalignBand = unalignBand * (b2 * pow(nValue, 2) + b1 * pow(nValue, 1) + b0);
        }
    } else {
        if (nValue < 64) {
            double b3 = 0.0000011791112126816647;
            double b2 = -0.0004494844311314906;
            double b1 = 0.03868377611449111;
            double b0 = 0.014540735965952572;
            unalignBand = unalignBand * (b3 * pow(nValue, 3) + b2 * pow(nValue, 2) + b1 * pow(nValue, 1) + b0);
        }
    }
    return unalignBand;
}

void GetPaddingTagB32(TilingParams& tilingParams, PlatformInfo& platformInfo) {
    uint32_t m = tilingParams.m;
    uint32_t n = tilingParams.n;
    uint32_t k = tilingParams.k;
    uint32_t m1 = tilingParams.m1;
    uint32_t n1 = tilingParams.n1;
    uint32_t k1 = tilingParams.k1;
    uint32_t splitkFactor = tilingParams.splitkFactor;

    double MAX_BANDWIDTH_AIC = 1.6 * 1024 / platformInfo.coreNum;

    uint64_t outterAxisA = m;
    uint64_t innerAxisA = k;
    uint32_t nValueA = std::min(m, m1);
    uint32_t dValueA = std::min(k, k1);

    uint64_t outterAxisB = k;
    uint64_t innerAxisB = n;
    uint32_t nValueB = std::min(k, k1);
    uint32_t dValueB = std::min(n, n1);

    if (static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
        outterAxisA = k;
        innerAxisA = m;
        nValueA = std::min(k, k1);
        dValueA = std::min(m, m1);
    }
    if (static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagColumnMajor) {
        outterAxisB = n;
        innerAxisB = k;
        nValueB = std::min(n, n1);
        dValueB = std::min(k, k1);
    }

    double aBandwidthAiv = 30; // single core GB/s
    uint64_t matrixASize = static_cast<size_t>(m) * k * 4; // float type
    if (matrixASize > 192 * 1024 * 1024) { // L2 Cache size
        aBandwidthAiv = 10;
    }
    double aBandwidthBeforePaddingAic = GetBandwidthB32(nValueA, dValueA, innerAxisA, MAX_BANDWIDTH_AIC);

    uint32_t tasksAic = CeilDiv(m, m1) * CeilDiv(n, n1);
    uint32_t blockDimAic = tasksAic > platformInfo.coreNum ? platformInfo.coreNum : tasksAic;
    if (CeilDiv(m, m1) < blockDimAic / 2 && k <= k1 && CeilDiv(m, m1) <= 2) {
        aBandwidthBeforePaddingAic = aBandwidthBeforePaddingAic / (blockDimAic / CeilDiv(m, m1)) * 1.5;
    }
    double aBandwidthAfterPaddingAic = MAX_BANDWIDTH_AIC;

    double bBandwidthAiv = 30; // single core GB/s
    uint64_t matrixBSize = static_cast<size_t>(k) * n * 4;
    if (matrixBSize > 192 * 1024 * 1024) {
        bBandwidthAiv = 10;
    }
    double bBandwidthBeforePaddingAic = GetBandwidthB32(nValueB, dValueB, innerAxisB, MAX_BANDWIDTH_AIC);
    if (CeilDiv(n, n1) < blockDimAic / 2 && k <= k1 && CeilDiv(n, n1) <= 2) {
        bBandwidthBeforePaddingAic = bBandwidthBeforePaddingAic / (blockDimAic / CeilDiv(n, n1)) * 1.5;
    }
    double bBandwidthAfterPaddingAic = MAX_BANDWIDTH_AIC; // single core GB/s

    uint32_t actualM = std::min(m, m1);
    uint32_t actualN = std::min(n, n1);
    uint32_t roundMax = CeilDiv(CeilDiv(m, m1) * CeilDiv(n, n1) * splitkFactor, platformInfo.coreNum);
    uint64_t aMaxDataSizeAic = static_cast<size_t>(roundMax) * actualM * CeilDiv(k, splitkFactor) * 4; // Byte
    uint64_t bMaxDataSizeAic = static_cast<size_t>(roundMax) * actualN * CeilDiv(k, splitkFactor) * 4; // Byte

    // padding simulator
    uint64_t aMaxDataSizeAiv{0};
    uint32_t tasksAivA{0};
    {
        uint32_t taskRows = 16;
        uint32_t taskCols = 48 * 1024 / 4 / taskRows;
        if (innerAxisA < taskCols) {
            taskCols = innerAxisA;
        }
        if (outterAxisA < taskRows) {
            taskRows = outterAxisA;
        }
        taskCols = RoundUp(innerAxisA / CeilDiv(innerAxisA, taskCols), 8);
        uint32_t tasksAivA = CeilDiv(outterAxisA, taskRows) * CeilDiv(innerAxisA, taskCols);
        uint32_t maxTasksPerCore = CeilDiv(tasksAivA, platformInfo.coreNum * 2);
        aMaxDataSizeAiv = maxTasksPerCore * taskCols * taskRows * 4;
    }
    uint64_t bMaxDataSizeAiv{0};
    uint32_t tasksAivB{0};
    {
        uint32_t taskRows = 16;
        // 48KB is UB buffer size
        uint32_t taskCols = 48 * 1024 / 4 / taskRows;
        if (innerAxisB < taskCols) {
            taskCols = innerAxisB;
        }
        if (outterAxisB < taskRows) {
            taskRows = outterAxisB;
        }
        taskCols = RoundUp(innerAxisB / CeilDiv(innerAxisB, taskCols), 8);
        uint32_t tasksAivB = CeilDiv(outterAxisB, taskRows) * CeilDiv(innerAxisB, taskCols);
        uint32_t maxTasksPerCore = CeilDiv(tasksAivB, platformInfo.coreNum * 2);
        bMaxDataSizeAiv = maxTasksPerCore * taskCols * taskRows * 4;
    }
    tasksAic = CeilDiv(m, m1) * CeilDiv(n, n1) * tilingParams.splitkFactor;
    uint32_t tasksAiv = std::max(tasksAivA, tasksAivB);

    uint32_t blockDimAiv = CeilDiv(tasksAiv, 2) > platformInfo.coreNum ? platformInfo.coreNum : CeilDiv(tasksAiv, 2);
    if (innerAxisA > 192 && innerAxisB > 192) {
        blockDimAic = std::max(blockDimAic, blockDimAiv);
    }

    double headCost = 1 + 7 * static_cast<double>(blockDimAic) / platformInfo.coreNum; // us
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

    PaddingTag paddingTagC = PaddingTag::PADDING_NONE;
    if (static_cast<size_t>(m) * n > 2048 * 2048 && n > 256 && (n % 128 != 0)) {
        size_t totalDataSize = static_cast<size_t>(m) * k * CeilDiv(n, n1) * 4
            + static_cast<size_t>(k) * n * CeilDiv(m, m1) * 4 + static_cast<size_t>(m) * n * 4;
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
    blockDimAiv = CeilDiv(actualTasksAiv, 2) > platformInfo.coreNum
        ? platformInfo.coreNum : CeilDiv(actualTasksAiv, 2);
    if (tilingParams.paddingTagA || tilingParams.paddingTagB) {
        blockDim = std::max(blockDimAic, blockDimAiv);
    }
    tilingParams.blockDim = blockDim;
}

bool SmallMatmulB32Handler(TilingParams& params, PlatformInfo& platformInfo) {
    GetPaddingTagB32(params, platformInfo);

    if (static_cast<PaddingTag>(params.paddingTagA) == PaddingTag::PADDING_NONE
        && static_cast<PaddingTag>(params.paddingTagB) == PaddingTag::PADDING_NONE
        && static_cast<PaddingTag>(params.paddingTagC) == PaddingTag::PADDING_NONE) {

        uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
        if (taskBlocks <= platformInfo.coreNum && params.k <= params.k1) {
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::Small),
                params.layoutTagA, params.layoutTagB, 0, 0, 0, 0, 1);
            return true;
        }
    }
    return false;
}

bool PaddingCommonMatmulB32Handler(TilingParams& params, PlatformInfo& platformInfo) {
    if (params.paddingTagA || params.paddingTagB || params.paddingTagC) {
        params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingCommon),
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
        return true;
    }
    return false;
}

bool CommonMatmulB32Handler(TilingParams& params, PlatformInfo& platformInfo) {
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > platformInfo.coreNum ? platformInfo.coreNum : taskBlocks;

    // kernelSerial, layoutTagA, layoutTagB, layoutTagC, paddingTagA, paddingTagB, paddingTagC, dtype(defalut 0).
    params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::Common),
        params.layoutTagA, params.layoutTagB, 0, 0, 0, 0, 1);
    return true;
}

bool PaddingMultiCoreSplitkMatmulB32Handler(TilingParams& params, PlatformInfo& platformInfo) {
    if (params.k <= 128) {
        params.splitkFactor = 1;
        return false;
    }
    uint32_t m1 = params.m1;
    uint32_t n1 = params.n1;
    uint32_t k1 = params.k1;
    uint32_t orgBlocks = CeilDiv(params.m, m1) * CeilDiv(params.n, n1);
    uint32_t m1t = 128, n1t = 256, k1t = 128;
    LayoutTag tagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag tagB = static_cast<LayoutTag>(params.layoutTagB);
    bool cond1 = (tagA == LayoutTag::TagColumnMajor && tagB == LayoutTag::TagColumnMajor);
    bool cond2 = ((tagA == LayoutTag::TagColumnMajor && tagB == LayoutTag::TagRowMajor) && (params.m > params.n));
    if (cond1 || cond2) {
        m1t = 256;
        n1t = 128;
    }
    uint32_t blocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);
    uint32_t maxSplitkFactor = 2;
    if (params.k > 1024) {
        maxSplitkFactor = 4;
    }
    if (params.k > 8192) {
        maxSplitkFactor = 8;
    }
    if (params.k >= 12288) {
        maxSplitkFactor = platformInfo.coreNum;
    }
    params.splitkFactor = std::min(platformInfo.coreNum / blocks, maxSplitkFactor);
    uint32_t newBlocks = blocks * params.splitkFactor;
    // 切核变少了，不使用该kernel
    if (newBlocks < orgBlocks) {
        params.splitkFactor = 1;
        return false;
    }
    if ((blocks <= platformInfo.coreNum / 2 && params.k > 5120) || (blocks <= 2 && params.k > 1024)) {
        params.m1 = m1t;
        params.n1 = n1t;
        params.k1 = k1t;
        GetPaddingTagB32(params, platformInfo);
        params.tilingKey.SetTilingKey(
            static_cast<uint8_t>(KernelSerial::PaddingMultiCoreSplitk),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, 0, 1);
        return true;
    }
    return false;
}

uint32_t PaddingSingleCoreSplitkLoadBalance(uint32_t m, uint32_t n, uint32_t m1, uint32_t n1, uint32_t coreNum, bool reuseL1A)
{
    struct LogicBlockCompareInfo {
        uint32_t factor;
        uint32_t tailLogicBlocks; // blocks - coreNum * (logicBlocksPerCore - 1)
        uint32_t tailLogicBlockLen; // tail logicColLen or logicRowsLen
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
            // printf("factor=%d tailLogicBlocks=%d tailLogicBlockLen=%d\n", factor, tailLogicBlocks, tailLogicBlockLen);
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
            // printf("factor=%d tailLogicBlocks=%d tailLogicBlockLen=%d\n", factor, tailLogicBlocks, tailLogicBlockLen);
        }
        auto maxIter = std::max_element(logicBlocksInfoVec.begin(), logicBlocksInfoVec.end(), compareFunc);
        return maxIter->factor;
    }
}

bool ExMemLimitFallbackB32Handler(TilingParams &params, PlatformInfo& platformInfo)
{
    uint8_t kernelSerial = params.tilingKey.GetKernelSerial();
    if (kernelSerial != 7 && kernelSerial != 8) {
        kernelSerial = 0;
    }
    params.paddingTagA = 0;
    params.paddingTagB = 0;
    params.paddingTagC = 0;
    params.tilingKey.SetTilingKey(kernelSerial,
        params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
    return true;
}

bool PaddingSingleCoreSplitkForSmallKB32Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);
    uint32_t m = params.m, n = params.n, k = params.k;
    if (k > 256 || k == 1) {
        return false;
    }

    // uint32_t m1 = 256, n1 = 256, k1 = 256, m0 = 128, n0 = 256, k0 = 64;
    // if (k > 384) { // (384, 512]
    //     m1 = 256, n1 = 128, k1 = 512, m0 = 256, n0 = 128, k0 = 64;
    // } else if (k > 256) { // (256, 384]
    //     m1 = 256, n1 = 128, k1 = 384, m0 = 256, n0 = 128, k0 = 64;
    // }

    uint32_t m1 = 256, n1 = 128, k1 = 256;
    uint32_t m0 = 256, n0 = 128, k0 = 32;

    if (n % 256 != 0) { // C unaligned
        if ((m >= 4096 && n >= 4096) || (m >= 2048 && n >= 8192)) {
            params.m1Factor = 1;
            params.n1Factor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, true);
            params.swizzleOffset = 12;
            params.swizzleDirection = 0;
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.paddingTagC = 1;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkForSmallK),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    } else { // C aligned
        if (m >= 2048 && n >= 65536) {
            params.m1Factor = 1;
            params.n1Factor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, true);;
            params.swizzleOffset = 1;
            params.swizzleDirection = 1;
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.paddingTagC = 0;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkForSmallK),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    }

    return false;
}

bool PaddingSingleCoreSplitkMatmulB32Handler(TilingParams &params, PlatformInfo &platformInfo)
{
    uint32_t m = params.m, n = params.n, k = params.k;
    LayoutTag layoutTagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag layoutTagB = static_cast<LayoutTag>(params.layoutTagB);

    // k is not big enough, or AB layout is 10
    if (k < 20000 || (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagRowMajor)) {
        return false;
    }

    uint32_t m1 = 256, n1 = 128, k1 = 256, m0 = 128, n0 = 128, k0 = 64;
    uint32_t bestFactor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, true);

    // -----------------------------------------------------------------------------------------------------------------
    // prefer to reuse L1 A
    // if (m <= 128 && (layoutTagB == LayoutTag::TagColumnMajor)) {
    //     m1 = 128, k1 = 640;
    // } else if (m > 256 && m <= 384) {
    //     m1 = 384, k1 = 384;
    // }

    uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1);

    // try to reuseL1A
    if (m <= m1) { // m1Cnt=1
        if (blocks < 8 * platformInfo.coreNum) {
            return false;
        }
        if (blocks > 16 * platformInfo.coreNum) {
            // load balance
            // for offset=8..16, find best
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.m1Factor = 1, params.n1Factor = bestFactor; // TODO: load to be balenced
            params.swizzleOffset = 1, params.swizzleDirection = 1; // logic block swizzle direction 0
            params.paddingTagC = 0; // k loop middle version specified 0
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        } else {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.swizzleOffset = 12, params.swizzleDirection = 1;
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopOuter),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    } else if (n >= 1024 && (blocks >= 8*platformInfo.coreNum) && layoutTagB == LayoutTag::TagColumnMajor) {
        uint32_t factor = bestFactor;
        uint32_t logicRows = CeilDiv(m, m1);
        uint32_t logicCols = CeilDiv(n, n1*factor);
        // if (logicCols <= 6) {
        //     factor = CeilDiv(CeilDiv(n, n1), logicCols); // load balance
        //     logicCols = CeilDiv(n, n1*factor);
        // }
        if (logicRows * logicCols >= platformInfo.coreNum * 2.5) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.m1Factor = 1, params.n1Factor = factor;
            params.swizzleOffset = 1, params.swizzleDirection = 1; // logic block swizzle direction 0
            params.paddingTagC = 0; // k loop middle version specified 0
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        } else {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.swizzleOffset = 12, params.swizzleDirection = 1;
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopOuter),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    }

    // -----------------------------------------------------------------------------------------------------------------
    // try to reuse B
    if (layoutTagA == LayoutTag::TagColumnMajor) {
        return false;
    }
    m1 = 128, n1 = 256, k1 = 256, m0 = 128, n0 = 128, k0 = 64;
    bestFactor = PaddingSingleCoreSplitkLoadBalance(m, n, m1, n1, platformInfo.coreNum, false);
    // if (n <= 128 && (layoutTagA == LayoutTag::TagRowMajor)) {
    //     n1 = 128, k1 = 640;
    // } else if (n > 256 && n <= 384) {
    //     n1 = 384, k1 = 384;
    // }

    blocks = CeilDiv(m, m1) * CeilDiv(n, n1);

    if (blocks < 8 * platformInfo.coreNum) {
        return false;
    }

    if (n <= n1) { // n1Cnt == 1
        if (blocks > 16 * platformInfo.coreNum) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.m1Factor = bestFactor, params.n1Factor = 1; // TODO: load to be balenced
            params.swizzleOffset = 1, params.swizzleDirection = 0;
            params.paddingTagC = 0; // k loop middle version specified 0
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        } else {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.swizzleOffset = 12, params.swizzleDirection = 0;
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopOuter),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    } else {
        uint32_t factor = bestFactor;
        uint32_t logicRows = CeilDiv(m, m1*factor);
        uint32_t logicCols = CeilDiv(n, n1);
        // if (logicRows <= 6) {
        //     factor = CeilDiv(CeilDiv(m, m1), logicRows); // load balance
        //     logicRows = CeilDiv(m, m1*factor);
        // }
        if (logicRows * logicCols >= platformInfo.coreNum * 2.5) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.m1Factor = factor, params.n1Factor = 1; // load to be balenced
            params.swizzleOffset = 1, params.swizzleDirection = 0; // logic block swizzle direction 1
            params.paddingTagC = 0; // k loop middle version specified 0
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopMiddle),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        } else if (blocks >= 8*platformInfo.coreNum) {
            SetTile(params, m1, n1, k1, m0, n0, k0);
            GetPaddingTagB32(params, platformInfo);
            params.swizzleOffset = 12, params.swizzleDirection = 0;
            params.paddingTagC = (n % 128 != 0) ? 1 : 0;
            params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingSingleCoreSplitkKLoopOuter),
                params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, params.paddingTagC, 1);
            return true;
        }
    }
    return false;
}

bool PaddingStreamkMatmulB32Handler(TilingParams& params, PlatformInfo& platformInfo) {
    uint32_t m1 = params.m1;
    uint32_t n1 = params.n1;
    uint32_t k1 = params.k1;
    // Streamk ensures workload balancing by partitioning k, the L1 tile block can use the size with the best bandwidth.
    // The size setting of l1 tile does not need to consider workload balancing.
    uint32_t m1t = 128, n1t = 256, k1t = 128;
    LayoutTag tagA = static_cast<LayoutTag>(params.layoutTagA);
    LayoutTag tagB = static_cast<LayoutTag>(params.layoutTagB);
    bool cond1 = (tagA == LayoutTag::TagColumnMajor && tagB == LayoutTag::TagColumnMajor);
    bool cond2 = ((tagA == LayoutTag::TagColumnMajor && tagB == LayoutTag::TagRowMajor) && (params.m > params.n));
    if (cond1 || cond2) {
        m1t = 256;
        n1t = 128;
    }
    uint32_t blocks = CeilDiv(params.m, m1t) * CeilDiv(params.n, n1t);
    uint32_t skBlocks = blocks % platformInfo.coreNum;
    if (blocks > platformInfo.coreNum && blocks < 8 * platformInfo.coreNum && skBlocks < 0.8 * platformInfo.coreNum
        && params.k > 3072) {
        params.m1 = m1t;
        params.n1 = n1t;
        params.k1 = k1t;
        GetPaddingTagB32(params, platformInfo);
        params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::PaddingStreamk),
            params.layoutTagA, params.layoutTagB, 0, params.paddingTagA, params.paddingTagB, 0, 1);
        return true;
    }
    return false;
}

bool AivMatmulB32Handler(TilingParams &params, PlatformInfo& platformInfo)
{
    // AivMatmul is only used when K=1
    if (params.k != 1) {
        return false;
    }
    uint32_t aivCoreNums = platformInfo.coreNum * 2;
    constexpr uint32_t SCALAR_BUFFER_ELE_NUM = 256;
    uint8_t kernelSerial = 9;
    uint8_t dispatchPolicyTag = 0;
    if (params.m <= params.n || params.n > 64) {
        uint32_t nTile = RoundUp(params.n, 16);
        // The minimum processing size is 128B, and the maximum is 32KB
        if (nTile * sizeof(float) > 32768) {
            nTile = 32768 / sizeof(float);
        } else if (nTile * sizeof(float) < 128) {
            nTile = 128 / sizeof(float);
        }
        auto nCut = CeilDiv(params.n, nTile);
        auto mCoreNum = CeilDiv(aivCoreNums, nCut);
        auto mTile = CeilDiv(params.m, mCoreNum);
        auto ubASize = SCALAR_BUFFER_ELE_NUM * sizeof(float);
        auto ubBSize = nTile * sizeof(float);
        auto ubCSize = platformInfo.ubSize - ubASize - ubBSize;
        // Maximum of 64 lines per calculation
        auto mTileLimits = ubCSize / ubBSize > 64 ? 64 : ubCSize / ubBSize;
        if (mTile <= mTileLimits && nTile >= params.n) {
            dispatchPolicyTag = 1;
        }
        if (mTile > mTileLimits) {
            // When nTile ranges between 8192 and 16384(its maximum value), it indicates that nTile is relatively
            // large, resulting in fewer tile divisions along the n-direction. To reduce loop iterations and improve
            // UB utilization, set mTile to 4 * mTileLimits.
            mTile = nTile >= 8192 ? mTileLimits * 4 : mTileLimits;
        }

        uint32_t blocks = CeilDiv(params.m, mTile) * CeilDiv(params.n, nTile);
        uint32_t loopsTimes = CeilDiv(blocks, aivCoreNums);
        uint32_t nextMTile = mTile;
        uint32_t nextBlocks = blocks;
        uint32_t nextLoopsTimes = loopsTimes;
        while (nextLoopsTimes == loopsTimes && nextMTile > 1) {
            mTile = nextMTile;
            nextMTile = nextMTile - 1;
            nextBlocks = CeilDiv(params.m, nextMTile) * CeilDiv(params.n, nTile);
            nextLoopsTimes = CeilDiv(nextBlocks, aivCoreNums);
        }
        uint32_t nextNTile = nTile;
        nextLoopsTimes = loopsTimes;
        while (nextLoopsTimes == loopsTimes && nextNTile > 64) {
            nTile = nextNTile;
            nextNTile = nextNTile - 16;
            nextBlocks = CeilDiv(params.m, mTile) * CeilDiv(params.n, nextNTile);
            nextLoopsTimes = CeilDiv(nextBlocks, aivCoreNums);
        }
        params.m1 = mTile;
        params.n1 = nTile;
        params.k1 = 0;
        params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::AivMatmulKernel),
            dispatchPolicyTag, 0, 0, 0, 0, 0, 1);
    } else {
        uint32_t nTile = RoundUp(params.n, 16);
        uint32_t mTile = params.m;
        // if params.m < 4096, the size processed by each AIV might be to small. Therefore, mTile is dirctly set to 128.
        if (params.m <= 4096) {
            mTile = 128;
        } else {
            mTile = CeilDiv(params.m, aivCoreNums);
        }
        mTile = RoundUp(mTile, 16);
        uint32_t ubScalarSize = SCALAR_BUFFER_ELE_NUM * sizeof(float);
        uint32_t mTileLimits = (platformInfo.ubSize - ubScalarSize) / sizeof(float) / (1 + nTile * 2) / 16 * 16;
        if (mTile > mTileLimits) {
            mTile = mTileLimits;
        }
        uint32_t blocks = CeilDiv(params.m, mTile) * CeilDiv(params.n, nTile);
        uint32_t loopsTimes = CeilDiv(blocks, aivCoreNums);
        uint32_t nextMTile = mTile;
        uint32_t nextBlocks = blocks;
        uint32_t nextLoopsTimes = loopsTimes;
        while (nextLoopsTimes == loopsTimes && nextMTile > 112) {
            mTile = nextMTile;
            nextMTile = nextMTile - 16;
            nextBlocks = CeilDiv(params.m, nextMTile) * CeilDiv(params.n, nTile);
            nextLoopsTimes = CeilDiv(nextBlocks, aivCoreNums);
        }
        params.m1 = mTile;
        params.n1 = nTile;
        params.k1 = 0;
        dispatchPolicyTag = 2;
        params.tilingKey.SetTilingKey(static_cast<uint8_t>(KernelSerial::AivMatmulKernel),
            dispatchPolicyTag, 0, 0, 0, 0, 0, 1);
    }
    uint32_t taskBlocks = CeilDiv(params.m, params.m1) * CeilDiv(params.n, params.n1);
    params.blockDim = taskBlocks > (platformInfo.coreNum * 2) ? platformInfo.coreNum * 2 : taskBlocks;
    return true;
}

void SetSwizzleParamsB32(TilingParams &tilingParams)
{
    if (tilingParams.m > tilingParams.n) {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 0;
    } else {
        tilingParams.swizzleOffset = 3;
        tilingParams.swizzleDirection = 1;
    }
}

void SelectKernelB32(TilingParams& tilingParams, PlatformInfo& platformInfo)
{
    // Temporarily store the original layoutTagA and layoutTagB
    uint8_t layoutTagATmp = tilingParams.layoutTagA;
    uint8_t layoutTagBTmp = tilingParams.layoutTagB;
    // When m=1 or n=1, the row-major and column-major matrix layouts are identical—the matrix can be stored
    // in either format. In such cases, the layout with higher memory transfer bandwidth should be selected.
    if (tilingParams.m == 1 && static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
        tilingParams.layoutTagA = static_cast<uint8_t>(LayoutTag::TagRowMajor);
    }
    if (tilingParams.n == 1 && static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagRowMajor) {
        tilingParams.layoutTagB = static_cast<uint8_t>(LayoutTag::TagColumnMajor);
    }

    SetSwizzleParamsB32(tilingParams);

    using HandlerPtr = bool (*)(TilingParams& tilingParams, PlatformInfo& platformInfo);
    HandlerPtr handlers[] = {
        AivMatmulB32Handler,
        SmallMatmulB32Handler,
        PaddingSingleCoreSplitkForSmallKB32Handler,
        PaddingMultiCoreSplitkMatmulB32Handler,
        PaddingStreamkMatmulB32Handler,
        PaddingSingleCoreSplitkMatmulB32Handler,
        PaddingCommonMatmulB32Handler,
        CommonMatmulB32Handler
    };

    for (auto handler : handlers) {
        if (handler(tilingParams, platformInfo)) {
            break;
        }
    }

    // adjust kernel when memSize is larger than limit
    static constexpr uint64_t MEM_LIMIT_SIZE = 30LL * 1024 * 1024 * 1024;
    uint64_t memSize =
        (((uint64_t)tilingParams.m + tilingParams.n) * tilingParams.k + (uint64_t)tilingParams.m * tilingParams.n) * 4 +
        getWorkspaceFuncMap[tilingParams.tilingKey.value](tilingParams);
    if (memSize >= MEM_LIMIT_SIZE) {
        ExMemLimitFallbackB32Handler(tilingParams, platformInfo);
    }

    // Restore to the original layout
    tilingParams.layoutTagA = layoutTagATmp;
    tilingParams.layoutTagB = layoutTagBTmp;

    uint32_t m = tilingParams.m;
    uint32_t n = tilingParams.n;

    uint32_t m1 = tilingParams.m1;
    uint32_t n1 = tilingParams.n1;
    uint32_t blocks = CeilDiv(m, m1) * CeilDiv(n, n1) * tilingParams.splitkFactor;
    tilingParams.blockDim = blocks > platformInfo.coreNum ? platformInfo.coreNum : blocks;
}

#endif // SELECT_KERNEL_FLOAT_H