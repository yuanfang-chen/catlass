/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KERNEL_COMMON
#define KERNEL_COMMON


struct SuccessiveMatmulTilingData {
    uint32_t m = 0; // 小于128
    uint32_t n1 = 0; // 小于128
    uint32_t n = 0; // 小于128
    uint32_t k = 0; // 小于128
    bool isBc = 0;
    bool isPerChannel = 0;
};

struct SuccessiveMatmulKernelParams {
    GM_ADDR a;
    GM_ADDR b;
    GM_ADDR c;
    GM_ADDR o;
    GM_ADDR tiling;
    GM_ADDR workspace;

    // Methods
    CATLASS_DEVICE
    SuccessiveMatmulKernelParams()
    {}
    CATLASS_DEVICE
    SuccessiveMatmulKernelParams(GM_ADDR a_, GM_ADDR b_, GM_ADDR c_, GM_ADDR o_, GM_ADDR tiling_, GM_ADDR workspace_)
        : a(a_), b(b_), c(c_), o(o_), tiling(tiling_), workspace(workspace_)
    {
    }
};

#endif