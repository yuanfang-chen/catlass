/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
namespace SuccessiveMatmulTiling {

struct SuccessiveMatmulInfo {
    uint32_t m = 0;
    uint32_t n1 = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    bool isBc = 0;
    bool isPerChannel = 0;
};


uint32_t GetSuccessiveMatmulTilingParam(const SuccessiveMatmulInfo &succMatmulInfo, uint32_t blockDim, SuccessiveMatmulTilingData &succMatmulTilingData)
{
    if (succMatmulInfo.m > 128 || succMatmulInfo.n1 > 128 || succMatmulInfo.n > 128 || succMatmulInfo.k > 128) {
        cerr << "[ERROR] m or n1 or n or k error." << endl;
        return -1;
    }

    succMatmulTilingData.m = succMatmulInfo.m;
    succMatmulTilingData.n1 = succMatmulInfo.n1;
    succMatmulTilingData.n = succMatmulInfo.n;
    succMatmulTilingData.k = succMatmulInfo.k;
    succMatmulTilingData.isBc = succMatmulInfo.isBc;
    succMatmulTilingData.isPerChannel = succMatmulInfo.isPerChannel;

    return 0;
}
}  // namespace SuccessiveMatmulTiling