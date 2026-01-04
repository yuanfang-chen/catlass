/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

struct MlaPreprocessTilingData {
    // basic
    uint32_t b = 0;
    uint32_t s = 0;
    uint32_t bs = 0; // b * s
    uint32_t he = 0;
    uint32_t headNum = 0;
    uint32_t blockNum = 0;
    uint32_t blockSize = 0;
    uint8_t cacheMode = 0;
    uint8_t dataType = 0; // 0:float16 1:bfloat16
    uint8_t weightDkvKrDqFormat = 0; // 0:nd 1:nz
    uint8_t weightUqQrFormat = 0; // 0:nd 1:nz
    uint8_t weightUkFormat = 0; // 0:nd 1:nz
    float rmsnorm_epsilon_cq = 0.000001f;
    float rmsnorm_epsilon_ckv = 0.000001f;
    // split rmsnorm
    uint32_t rowWork = 0;
    uint32_t rmsNormCore = 0;
    // split ropeq
    uint32_t realCore = 0;
    uint32_t nlCoreRun = 0;
    uint32_t lCoreRun = 0;
    uint32_t maxNPerLoopForUb = 0;
    uint32_t preCoreLoopTime = 0;
    uint32_t preCoreLoopNLast = 0;
    uint32_t lastCoreLoopTime = 0;
    uint32_t lastCoreLoopNLast = 0;
};

namespace MlaPreprocessTiling {

static constexpr int32_t NUM2 = 2;
static constexpr uint32_t HEADDIM = 64;
static constexpr uint32_t UB_SIZE = 196352;
static constexpr uint32_t AXES_ALIGN_SIZE = 512;

struct MlaPreprocessInfo {
    // shape info
    uint32_t b = 0;
    uint32_t s = 0;
    uint32_t he = 0;
    uint32_t headNum = 0;
    uint32_t blockNum = 0;
    uint32_t blockSize = 0;
    // other
    uint8_t cacheMode = 0;
    uint8_t dataType = 0; // 0:float16 1:bfloat16
    uint8_t weightDkvKrDqFormat = 0; // 0:nd 1:nz
    uint8_t weightUqQrFormat = 0; // 0:nd 1:nz
    uint8_t weightUkFormat = 0; // 0:nd 1:nz
    float rmsnorm_epsilon_cq = 0.000001f;
    float rmsnorm_epsilon_ckv = 0.000001f;
};

void FillBasicTilingData(const MlaPreprocessInfo &mpInfo, MlaPreprocessTilingData &mpTilingData) {
    mpTilingData.b = mpInfo.b;
    mpTilingData.s = mpInfo.s;
    mpTilingData.bs = mpInfo.b * mpInfo.s;
    mpTilingData.he = mpInfo.he;
    mpTilingData.headNum = mpInfo.headNum;
    mpTilingData.blockNum = mpInfo.blockNum;
    mpTilingData.blockSize = mpInfo.blockSize;
    mpTilingData.cacheMode = mpInfo.cacheMode;
    mpTilingData.dataType = mpInfo.dataType;
    mpTilingData.weightDkvKrDqFormat = mpInfo.weightDkvKrDqFormat;
    mpTilingData.weightUqQrFormat = mpInfo.weightUqQrFormat;
    mpTilingData.weightUkFormat = mpInfo.weightUkFormat;
    mpTilingData.rmsnorm_epsilon_cq = mpInfo.rmsnorm_epsilon_cq;
    mpTilingData.rmsnorm_epsilon_ckv = mpInfo.rmsnorm_epsilon_ckv;
}

void RmsNormTiling(uint32_t bs, uint32_t aivNum, MlaPreprocessTilingData &mpTilingData) {
    uint32_t rowWork = (bs + aivNum - 1) / aivNum; // 每个核处理多少行
    uint32_t rmsNormCore = (bs + rowWork - 1) / rowWork; // 需要多少个核
    mpTilingData.rowWork = rowWork;
    mpTilingData.rmsNormCore = rmsNormCore;
}

void RopeQTiling(uint32_t bs, uint32_t headNum, uint32_t aivNum, MlaPreprocessTilingData &mpTilingData) {
    uint32_t allHeadNum = bs * headNum;
    uint32_t tempCore = (allHeadNum + aivNum - 1) / aivNum;
    uint32_t realCore = (allHeadNum + tempCore - 1) / tempCore;  // 实际运算核数
    uint32_t nlCoreRun = (allHeadNum + realCore - 1) / realCore; // 前核运算head数
    uint32_t lCoreRun = allHeadNum - (realCore - 1) * nlCoreRun; // 尾核运算head数
    // 计算一次能搬几行 q 4+2、reverseq 4、neg 4、sin 4+2、cos 4+2  + concat 2
    uint32_t dataTypeSize = 2;
    uint32_t allSize = HEADDIM * (3 * (4 + dataTypeSize) + 2 * 4) + AXES_ALIGN_SIZE * dataTypeSize; // rope内部升精度计算
    uint32_t maxNPerLoopForUb = UB_SIZE / allSize; // ub每次能载入最大行数（包括所有计算数据）
    uint32_t preCoreLoopTime = (nlCoreRun + maxNPerLoopForUb - 1) / maxNPerLoopForUb;  // 前核循环次数
    uint32_t preCoreLoopNLast = nlCoreRun - (preCoreLoopTime - 1) * maxNPerLoopForUb;  // 前核最后一批处理数据行数
    uint32_t lastCoreLoopTime = (lCoreRun + maxNPerLoopForUb - 1) / maxNPerLoopForUb;  // 尾核循环次数
    uint32_t lastCoreLoopNLast = lCoreRun - (lastCoreLoopTime - 1) * maxNPerLoopForUb; // 尾核最后一批处理数据行数
    mpTilingData.realCore = realCore;
    mpTilingData.nlCoreRun = nlCoreRun;
    mpTilingData.lCoreRun = lCoreRun;
    mpTilingData.maxNPerLoopForUb = maxNPerLoopForUb;
    mpTilingData.preCoreLoopTime = preCoreLoopTime;
    mpTilingData.preCoreLoopNLast = preCoreLoopNLast;
    mpTilingData.lastCoreLoopTime = lastCoreLoopTime;
    mpTilingData.lastCoreLoopNLast = lastCoreLoopNLast;
}

void FillSplitCoreTilingData(const MlaPreprocessInfo &mpInfo, uint32_t blockDim, MlaPreprocessTilingData &mpTilingData) {
    uint32_t bs = mpInfo.b * mpInfo.s;
    uint32_t headNum = mpInfo.headNum;
    uint32_t aivNum = blockDim * NUM2;
    RmsNormTiling(bs, aivNum, mpTilingData);
    RopeQTiling(bs, headNum, aivNum, mpTilingData);
}

int32_t GetMpTilingParam(const MlaPreprocessInfo &mpInfo, uint32_t blockDim, MlaPreprocessTilingData &mpTilingData) {
    FillBasicTilingData(mpInfo, mpTilingData);
    FillSplitCoreTilingData(mpInfo, blockDim, mpTilingData);
    return 0;
}
} // namespace MlaPreprocessTiling