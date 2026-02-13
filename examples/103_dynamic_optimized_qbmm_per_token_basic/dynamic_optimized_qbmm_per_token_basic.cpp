/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "golden.hpp"
#include "helper.hpp"
#include "catlass/layout/layout.hpp"
#include "dynamic_optimized_matmul.h"
#include <iostream>
#include <vector>
#include <iomanip>

void FillInt8OneData(std::vector<int8_t>& data)
{
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = 1;
    }
}

void FillFloatTwoData(std::vector<float>& data)
{
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = 2.0;
    }
}

void PrintInt8Vector(std::vector<int8_t>& vec) {
    std::cout << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        // 强制转换为int来避免字符输出
        std::cout << static_cast<int>(vec[i]);
        if (i < vec.size() - 1) {
            std::cout << ", ";
        }
    }
    std::cout << "]" << std::endl;
}

void PrintFp16Vector(std::vector<fp16_t>& vec) {
    std::cout << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        // 强制转换为float来避免字符输出
        std::cout << static_cast<float>(vec[i]);
        if (i < vec.size() - 1) {
            std::cout << ", ";
        }
    }
    std::cout << "]" << std::endl;
}

void PrintFloatVector(std::vector<float>& vec) {
    std::cout << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
        std::cout << vec[i];
        if (i < vec.size() - 1) {
            std::cout << ", ";
        }
    }
    std::cout << "]" << std::endl;
}

void Run(aclrtStream &stream, uint32_t m, uint32_t n, uint32_t k, LayoutTag layoutTagA, LayoutTag layoutTagB,
    PlatformInfo &platformInfo)
{
    uint32_t m_ori = m;
    uint32_t n_ori = n;
    uint32_t k_ori = k;
    
    // std::cout << "Enter Run: " << " m: " << m << " n: " << n << " k: " << k << std::endl;
    LayoutTag layoutTagC = LayoutTag::TagRowMajor;
    TilingParams tilingParams{m, n, k, layoutTagA, layoutTagB, layoutTagC};
    // std::cout << "Before DoTilingAndSelectKernel: " << " m: " << m << " n: " << n << " k: " << k << std::endl;
    DoTilingAndSelectKernel<fp16_t>(tilingParams, platformInfo);
    // std::cout << "After DoTilingAndSelectKernel: " << " m: " << m << " n: " << n << " k: " << k << std::endl;
    // std::cout << "After DoTilingAndSelectKernel: " << " m_ori: " << m_ori << " n_ori: " << n_ori << " k_ori: " << k_ori << std::endl;

    // PrintTilingParams<fp16_t>(tilingParams, platformInfo);
    // std::cout << std::dec << "After PrintTilingParams: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    size_t lenA = static_cast<size_t>(m) * k;
    size_t lenB = static_cast<size_t>(k) * n;
    size_t lenC = static_cast<size_t>(m) * n;
    size_t lenScale = static_cast<size_t>(n);
    size_t lenPerTokenScale = static_cast<size_t>(m);

    // std::cout << "after set len: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    size_t sizeA = lenA * sizeof(int8_t);
    size_t sizeB = lenB * sizeof(int8_t);
    size_t sizeC = lenC * sizeof(fp16_t);
    size_t sizeScale = lenScale * sizeof(float);
    size_t sizePerTokenScale = lenPerTokenScale * sizeof(float);

    // std::cout << "after set size: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    std::vector<int8_t> hostA(lenA);
    std::vector<int8_t> hostB(lenB);
    std::vector<fp16_t> hostC(lenC);
    std::vector<float> hostScale(lenScale);
    std::vector<float> hostPerTokenScale(lenPerTokenScale);

    // std::cout << "after set host: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    Catlass::golden::FillRandomData<int8_t>(hostA, -16, 16);
    Catlass::golden::FillRandomData<int8_t>(hostB, -16, 16);
    // FillInt8OneData(hostA);
    // FillInt8OneData(hostB);
    // PrintInt8Vector(hostA);
    // PrintInt8Vector(hostB);

    Catlass::golden::FillRandomData(hostScale, 0.0, 1.0);
    Catlass::golden::FillRandomData(hostPerTokenScale, 0.0, 1.0);
    // FillFloatTwoData(hostScale);
    // FillFloatTwoData(hostPerTokenScale);
    // PrintFloatVector(hostScale);
    // PrintFloatVector(hostPerTokenScale);

    uint8_t *dA, *dB, *dC, *dW, *dScale, *dPerTokenScale, *dTilingParams;

    // std::cout << "before malloc: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    ACL_CHECK(aclrtMalloc((void **)&dA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dScale, sizeScale, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dPerTokenScale, sizePerTokenScale, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dTilingParams, sizeof(TilingParams), ACL_MEM_MALLOC_HUGE_FIRST));

    // std::cout << "after malloc: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    ACL_CHECK(aclrtMemcpy(dA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dScale, sizeScale, hostScale.data(), sizeScale, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dPerTokenScale, sizePerTokenScale, hostPerTokenScale.data(),
        sizePerTokenScale, ACL_MEMCPY_HOST_TO_DEVICE));

    // std::cout << "before getworkspace: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    size_t workspaceSize = DynamicOptimizedMatmulGetWorkspace(tilingParams);
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc((void **)&dW, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // std::cout << "after workspace size: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    ACL_CHECK(aclrtMemcpy(
        dTilingParams, sizeof(TilingParams), &tilingParams, sizeof(TilingParams), ACL_MEMCPY_HOST_TO_DEVICE));

    ExecuteDynamicOptimizedMatmul(stream, fftsAddr, dA, dB, dC, dW, dScale, dPerTokenScale, dTilingParams, tilingParams);
    ACL_CHECK(aclrtSynchronizeStream(stream));

    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, dC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    // std::cout << "=== hostC ===" << std::endl;
    // PrintFp16Vector(hostC);
    // std::cout << "=== hostC ===" << std::endl;

    // std::cout << "before create hostGolden: " << " m: " << m << " n: " << n << " k: " << k << std::endl;
    // std::cout << "before create hostGolden: " << " tilingParams.m: " << tilingParams.m << " tilingParams.n: " << tilingParams.n << " tilingParams.k: " << tilingParams.k << std::endl;

    std::vector<float> hostGolden(lenC);
    Catlass::GemmCoord problemShape{m, n, k};
    Catlass::layout::VectorLayout layoutScale{n};
    Catlass::layout::VectorLayout layoutPerTokenScale{m};
    if (layoutTagA == LayoutTag::TagRowMajor && layoutTagB == LayoutTag::TagRowMajor) {
        Catlass::layout::RowMajor layoutA{m, k};
        Catlass::layout::RowMajor layoutB{k, n};
        Catlass::layout::RowMajor layoutC{m, n};
        // Catlass::golden::ComputeMatmul(problemShape, hostA, layoutA, hostB, layoutB, hostGolden, layoutC);
        Catlass::golden::QuantMatmul(
            problemShape, hostA, layoutA, hostB, layoutB, 
            hostScale, layoutScale, hostPerTokenScale, layoutPerTokenScale, hostGolden, layoutC
        );
    } else if (layoutTagA == LayoutTag::TagRowMajor && layoutTagB == LayoutTag::TagColumnMajor) {
        Catlass::layout::RowMajor layoutA{m, k};
        Catlass::layout::ColumnMajor layoutB{k, n};
        Catlass::layout::RowMajor layoutC{m, n};
        // Catlass::golden::ComputeMatmul(problemShape, hostA, layoutA, hostB, layoutB, hostGolden, layoutC);
        Catlass::golden::QuantMatmul(
            problemShape, hostA, layoutA, hostB, layoutB, 
            hostScale, layoutScale, hostPerTokenScale, layoutPerTokenScale, hostGolden, layoutC
        );
    } else if (layoutTagA == LayoutTag::TagColumnMajor && layoutTagB == LayoutTag::TagRowMajor) {
        Catlass::layout::ColumnMajor layoutA{m, k};
        Catlass::layout::RowMajor layoutB{k, n};
        Catlass::layout::RowMajor layoutC{m, n};
        // Catlass::golden::ComputeMatmul(problemShape, hostA, layoutA, hostB, layoutB, hostGolden, layoutC);
        Catlass::golden::QuantMatmul(
            problemShape, hostA, layoutA, hostB, layoutB, 
            hostScale, layoutScale, hostPerTokenScale, layoutPerTokenScale, hostGolden, layoutC
        );
    } else {
        Catlass::layout::ColumnMajor layoutA{m, k};
        Catlass::layout::ColumnMajor layoutB{k, n};
        Catlass::layout::RowMajor layoutC{m, n};
        // Catlass::golden::ComputeMatmul(problemShape, hostA, layoutA, hostB, layoutB, hostGolden, layoutC);
        Catlass::golden::QuantMatmul(
            problemShape, hostA, layoutA, hostB, layoutB, 
            hostScale, layoutScale, hostPerTokenScale, layoutPerTokenScale, hostGolden, layoutC
        );
    }
    // std::cout << "=== hostGolden ===" << std::endl;
    // PrintFloatVector(hostGolden);
    // std::cout << "=== hostGolden ===" << std::endl;
    std::vector<uint64_t> errorIndices = Catlass::golden::CompareData(hostC, hostGolden, k);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cout << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    ACL_CHECK(aclrtFree(dA));
    ACL_CHECK(aclrtFree(dB));
    ACL_CHECK(aclrtFree(dC));
    ACL_CHECK(aclrtFree(dScale));
    ACL_CHECK(aclrtFree(dPerTokenScale));
    ACL_CHECK(aclrtFree(dTilingParams));
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtFree(dW));
    }
}

int main(int argc, const char **argv)
{
    const uint32_t deviceId = std::atoi(argv[argc - 1]);
    ACL_CHECK(aclrtSetDevice(deviceId));
    ACL_CHECK(aclInit(nullptr));
    aclrtStream stream;
    ACL_CHECK(aclrtCreateStream(&stream));

    PlatformInfo platformInfo;

    uint32_t m = std::atoi(argv[1]);
    uint32_t n = std::atoi(argv[2]);
    uint32_t k = std::atoi(argv[3]);

    // std::cout << "After atoi: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    LayoutTag layoutTagA = static_cast<LayoutTag>(std::atoi(argv[4]));
    LayoutTag layoutTagB = static_cast<LayoutTag>(std::atoi(argv[5]));

    // std::cout << "Before Run: " << " m: " << m << " n: " << n << " k: " << k << std::endl;

    Run(stream, m, n, k, layoutTagA, layoutTagB, platformInfo);

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
}