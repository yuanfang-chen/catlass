/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_MISPLACE_CORE_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_MISPLACE_CORE_HPP

#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

namespace Catlass::Gemm::Block {

/////////////////////////////////////////////////////////////////////////////////////////////////

struct BlockSchedulerMisplaceCore {
    /// Data members

    GemmCoord problemShape;
    MatrixCoord tileMN;
    MatrixCoord loopsMN;

    /// Methods

    CATLASS_DEVICE
    BlockSchedulerMisplaceCore() {}

    CATLASS_DEVICE
    BlockSchedulerMisplaceCore(GemmCoord const &problemShape_, MatrixCoord const &tileMN_)
        : problemShape(problemShape_), tileMN(tileMN_)
    {
        loopsMN = CeilDiv(MatrixCoord(problemShape.GetCoordMN()), tileMN);
    }

    CATLASS_DEVICE
    BlockSchedulerMisplaceCore(GemmCoord const &problemShape_, MatrixCoord const &tileMN_,
        MatrixCoord const &loopsMN_)
        : problemShape(problemShape_), tileMN(tileMN_), loopsMN(loopsMN_) {}

    CATLASS_DEVICE
    uint32_t GetCoreLoops()
    {
        return loopsMN.row() * loopsMN.column();
    }

    CATLASS_DEVICE
    GemmCoord GetActualBlockShape(GemmCoord blockCoord)
    {
        // calc tail l1block mnk
        uint32_t tailL1M = (problemShape.m() % tileMN.row() == 0) ? tileMN.row() : problemShape.m() % tileMN.row();
        uint32_t tailL1N = (problemShape.n() % tileMN.column() == 0) ? tileMN.column() : problemShape.n() % tileMN.column();
        uint32_t mTileIdx = blockCoord.m();
        uint32_t nTileIdx = blockCoord.n();

        uint32_t blockShapeM = IsMTail(mTileIdx, loopsMN.row()) ? tailL1M : tileMN.row();
        uint32_t blockShapeN = IsNTail(nTileIdx, loopsMN.column()) ? tailL1N : tileMN.column();
        return {blockShapeM, blockShapeN, problemShape.k()};
    }

    CATLASS_DEVICE
    GemmCoord GetBlockCoord(uint32_t tileIdx)
    {
        uint32_t mTileIdx = tileIdx % loopsMN.row();
        uint32_t batchTileIdx = tileIdx / (loopsMN.row() * loopsMN.column());
        mTileIdx = mTileIdx - batchTileIdx * loopsMN.row();
        uint32_t nTileIdx = 0;
        if (loopsMN.row() != 0 && loopsMN.column() != 0) {
            uint32_t tmp = tileIdx / MMLcm(loopsMN.row(), loopsMN.column());
            nTileIdx = (tileIdx + tmp) % loopsMN.column();
        }
        return {mTileIdx, nTileIdx, 0};
    }

    CATLASS_DEVICE
    uint32_t MMLcm(uint32_t m, uint32_t n)
    {
        if (m == 0 || n == 0) {
            return 0;
        }
        uint32_t total = m * n;
        uint32_t tmp = 0;
        // calc maximum common divisor m
        while (n != 0) {
            tmp = m % n;
            m = n;
            n = tmp;
        }
        return total / m;
    }

    CATLASS_DEVICE bool IsMTail(uint32_t mTileIdx, uint32_t mTileNum)
    {
        if ((mTileIdx - (mTileNum - 1)) % mTileNum == 0) {
            return true;
        }
        return false;
    }

    CATLASS_DEVICE bool IsNTail(uint32_t nTileIdx, uint32_t nTileNum)
    {    
        if (nTileIdx == (nTileNum - 1)) {
            return true;
        }
        return false;
    }
    
};

}  // namespace Catlass::Gemm::Block

#endif  // CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_MISPLACE_CORE_HPP