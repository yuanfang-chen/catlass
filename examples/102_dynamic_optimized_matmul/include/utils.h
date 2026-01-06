/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UTILS_H
#define UTILS_H

#include <vector>
#include <algorithm>
#include "tiling_params.h"
#include "platform_info.h"
#include "catlass/catlass.hpp"

void BalanceWorkload(uint32_t m, uint32_t n, uint32_t& m1, uint32_t& n1, uint32_t threshold, PlatformInfo& platformInfo)
{
    uint32_t maxBlocks = RoundUp(CeilDiv(m, m1) * CeilDiv(n, n1), platformInfo.coreNum);
    while (m1 > threshold && (CeilDiv(m, m1 - 16) * CeilDiv(n, n1) <= maxBlocks)) {
        m1 -= 16;
    }
    if (m < m1) {
        m1 = RoundUp(m, 16);
    }
    if (n < n1) {
        n1 = RoundUp(n, 16);
    }
}

void SetTile(TilingParams &tilingParams, uint32_t m1, uint32_t n1, uint32_t k1)
{
    // To save space, tiling parameters (m1, n1, k1) are stored as uint16_t.
    tilingParams.m1 = static_cast<uint16_t>(m1);
    tilingParams.n1 = static_cast<uint16_t>(n1);
    tilingParams.k1 = static_cast<uint16_t>(k1);
}

void SetTile(TilingParams &tilingParams, uint32_t m1, uint32_t n1, uint32_t k1, uint32_t m0, uint32_t n0, uint32_t k0)
{
    tilingParams.m1 = static_cast<uint16_t>(m1);
    tilingParams.n1 = static_cast<uint16_t>(n1);
    tilingParams.k1 = static_cast<uint16_t>(k1);
    tilingParams.m0 = static_cast<uint16_t>(m0);
    tilingParams.n0 = static_cast<uint16_t>(n0);
    tilingParams.k0 = static_cast<uint16_t>(k0);
}

void SetSingleCoreSplitkParams(TilingParams &params, uint32_t swizzleOffset, uint32_t swizzleDirection,
    uint32_t m1Factor, uint32_t n1Factor, uint32_t splitkFactor = 1)
{
    params.swizzleOffset = static_cast<uint8_t>(swizzleOffset);
    params.swizzleDirection = static_cast<uint8_t>(swizzleDirection);
    params.m1Factor = static_cast<uint16_t>(m1Factor);
    params.n1Factor = static_cast<uint16_t>(n1Factor);
    params.splitkFactor = static_cast<uint16_t>(splitkFactor);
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

bool IsExStrideLimit(uint32_t rows, uint32_t cols, uint32_t layoutTag)
{
    if (static_cast<LayoutTag>(layoutTag) == LayoutTag::TagColumnMajor) {
        return rows >= 65536;
    } else {
        return cols >= 65536;
    }
}

template <class DType>
bool JudgeSpace(uint32_t m1, uint32_t n1, uint32_t k1, PlatformInfo& platformInfo)
{
    bool judgeL1 = (m1 * k1 * 2 * sizeof(DType) + k1 * n1 * 2 * sizeof(DType) <= platformInfo.l1Size);
    bool judgeL0C = (m1 * n1 * 4 <= platformInfo.l0CSize) ? true : false;
    return judgeL1 && judgeL0C;
}

template <class DType>
uint32_t GetMaxK1(uint32_t m1, uint32_t n1, PlatformInfo& platformInfo)
{
    std::vector<uint32_t> k1List = {1024, 512, 256, 128};
    uint32_t k1 = 512 / sizeof(DType);
    for (const auto &k1t : k1List) {
        if (JudgeSpace<DType>(m1, n1, k1t, platformInfo)) {
            k1 = k1t;
            break;
        }
    }
    return k1;
}

bool IsAStrideEqualShape(TilingParams &tilingParams) {
    if (static_cast<LayoutTag>(tilingParams.layoutTagA) == LayoutTag::TagColumnMajor) {
        return (tilingParams.m == tilingParams.strideA);
    } else {
        return (tilingParams.k == tilingParams.strideA);
    }
}

bool IsBStrideEqualShape(TilingParams &tilingParams) {
    if (static_cast<LayoutTag>(tilingParams.layoutTagB) == LayoutTag::TagColumnMajor) {
        return (tilingParams.k == tilingParams.strideB);
    } else {
        return (tilingParams.n == tilingParams.strideB);
    }
}

bool IsCStrideEqualShape(TilingParams &tilingParams) {
    if (static_cast<LayoutTag>(tilingParams.layoutTagC) == LayoutTag::TagColumnMajor) {
        return (tilingParams.m == tilingParams.strideC);
    } else {
        return (tilingParams.n == tilingParams.strideC);
    }
}


#endif  // UTILS_H