/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Helper methods to check for errors
#include "successive_matmul_kernel.hpp"
#include "successive_matmul_tiling.cpp"
#include "golden.hpp"
#include "helper.hpp"

using namespace std;


template <typename Element>
struct HostType {
    using type = std::conditional_t<std::is_same_v<Element, half>, 
                    fp16_t, 
                    std::conditional_t<std::is_same_v<Element, bfloat16_t>, 
                        bfloat16, 
                        Element>>;
};

template <typename Element>
using HostType_t = typename HostType<Element>::type;

// This code section describes the parameters to execute the run function.
struct Options {
    const std::string HELPER = "50_successive_matmul m t n k [device_id]";
    uint32_t m{128};
    uint32_t n1{128};
    uint32_t n{128};
    uint32_t k{128};

    GemmCoord problemShape1{128, 128, 128};
    GemmCoord problemShape2{128, 128, 128};

    int32_t deviceId{0};

    Options() = default;

    int Parse(int argc, const char **argv)
    {
        enum ArgsIndex {
            M_INDEX = 1,
            N1_INDEX,
            N_INDEX,
            K_INDEX,
            DEVICE_ID_INDEX,
            ARGS_MAX
        };

        if (argc > ARGS_MAX || argc <= K_INDEX) {
            std::cerr << HELPER << std::endl;
            return -1;
        }

        m = std::atoi(argv[M_INDEX]);
        n1 = std::atoi(argv[N1_INDEX]);
        n = std::atoi(argv[N_INDEX]);
        k = std::atoi(argv[K_INDEX]);

        problemShape1.m() = m;
        problemShape1.n() = n;
        problemShape1.k() = k;

        problemShape2.m() = m;
        problemShape2.n() = n1;
        problemShape2.k() = n;

        if ((m > 128) || (n1 > 128) || (n > 128) || (k > 128)) {
            std::cerr << "M, N1, N, K must be less than or equal to 128" << std::endl;
            return -1;
        }

        if (argc == ARGS_MAX) {
            deviceId = std::atoi(argv[DEVICE_ID_INDEX]);
        }
        return 0;
    }
};

void AllocMem(uint8_t **host, uint8_t **device, size_t size)
{
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(host), size));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(device), size, ACL_MEM_MALLOC_HUGE_FIRST));
}

void FreeMem(uint8_t *host, uint8_t *device)
{
    ACL_CHECK(aclrtFreeHost(host));
    ACL_CHECK(aclrtFree(device));
}

void ScaleFromFloatToUint64(uint64_t *ptrUint64, float *ptrFloat, size_t len)
{
    std::vector<uint64_t> hostTmp(len);
    for (size_t i = 0; i < len; i++) {
        hostTmp[i] = *(reinterpret_cast<uint32_t *>(ptrFloat + i));
    }
    size_t size = len * sizeof(uint64_t);
    ACL_CHECK(aclrtMemcpy(ptrUint64, size, hostTmp.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
}


float scale = 1.0f;

template<class ElementA, class ElementB, class ElementC>
void StubInput(uint32_t m, uint32_t n1, uint32_t n, uint32_t k, 
                ElementA *hostA, ElementB *hostB, ElementC *hostC, 
                float *hostPerChannelScale0)
{
    for (uint32_t mIdx = 0; mIdx < m; mIdx++) {
        for (uint32_t kIdx = 0; kIdx < k; kIdx++) {
            uint32_t loc = mIdx * k + kIdx;
            fp16_t value = (float)(mIdx % 4 + 1) / scale;
            hostA[loc] = value;
        }
    }

    for (uint32_t mIdx = 0; mIdx < min(m, 10); mIdx++) {
        printf("A line[%d] ", mIdx);
        for (uint32_t kIdx = 0; kIdx < min(k, 10); kIdx++) {
            uint32_t loc = mIdx * k + kIdx;
            printf("%-6.2f, ", static_cast<float>(hostA[loc]));
        }
        printf("\n");
    }

    for (uint32_t kIdx = 0; kIdx < k; kIdx++) {
        for (uint32_t nIdx = 0; nIdx < n; nIdx++) {
            uint32_t loc = kIdx * n + nIdx;
            fp16_t value = (float)(kIdx % 4 + 1) / scale;
            hostB[loc] = value;
        }
    } 

    for (uint32_t kIdx = 0; kIdx < min(k, 10); kIdx++) {
        printf("B line[%d] ", kIdx);
        for (uint32_t nIdx = 0; nIdx < min(n, 10); nIdx++) {
            uint32_t loc = kIdx * n + nIdx;
            printf("%-6.2f, ", static_cast<float>(hostB[loc]));
        }
        printf("\n");
    } 

    for (uint32_t nIdx = 0; nIdx < n; nIdx++) {
        for (uint32_t n1Idx = 0; n1Idx < n1; n1Idx++) {
            uint32_t loc = n1Idx * n + nIdx;
            fp16_t value = (float)(nIdx % 4 + 1) / scale;
            hostC[loc] = value;
        }
    } 

    for (uint32_t nIdx = 0; nIdx < min(n, 10); nIdx++) {
        printf("C line[%d] ", nIdx);
        for (uint32_t n1Idx = 0; n1Idx < min(n1, 10); n1Idx++) {
            uint32_t loc = nIdx * n1 + n1Idx;
            printf("%-6.2f, ", static_cast<float>(hostC[loc]));
        }
        printf("\n");
    }

    for (uint32_t nIdx = 0; nIdx < n; nIdx++) {
        uint32_t loc = nIdx;
        fp16_t value = (float)(nIdx % 4 + 1) / scale;
        hostPerChannelScale0[loc] = 0.25f;
    }

    {
        printf("scale0 per channel \n");
         for (uint32_t nIdx = 0; nIdx < n; nIdx++) {
            uint32_t loc = nIdx;
            printf("%-6.2f, ", static_cast<float>(hostPerChannelScale0[loc]));
        }
        printf("\n");
    }
}


// Allocate several matrices in NPU device memory and call a
// CATLASSLASS MLA kernel.
void Run(const Options &options)
{
    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t blockDim = aicCoreNum;

    // Parameters initialization.
    uint32_t m = options.m;
    uint32_t n1 = options.n1;
    uint32_t n = options.n;
    uint32_t k = options.k;

    static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = false;
    float perTensorScale0 = 0.125f;
    float perTensorScale1 = 0.5f;
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementC = int8_t;
    using ElementO = int8_t;

    // static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = true;
    // float perTensorScale0 = 0.25f;
    // float perTensorScale1 = 0.5f;
    // using ElementA = int8_t;
    // using ElementB = int8_t;
    // using ElementC = int8_t;
    // using ElementO = int8_t;

    // static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = false;
    // float perTensorScale0 = 1.0f;
    // float perTensorScale1 = 1.0f;
    // using ElementA = half;
    // using ElementB = half;
    // using ElementC = half;
    // using ElementO = half;

    // static constexpr bool ENABLE_PER_CHANNEL_SCALE_ = false;
    // float perTensorScale0 = 1.0f;
    // float perTensorScale1 = 1.0f;
    // using ElementA = bfloat16_t;
    // using ElementB = bfloat16_t;
    // using ElementC = bfloat16_t;
    // using ElementO = bfloat16_t;

    using ElementAHost = HostType_t<ElementA>;
    using ElementBHost = HostType_t<ElementB>;
    using ElementCHost = HostType_t<ElementC>;
    using ElementOHost = HostType_t<ElementO>;

    using LayoutA = layout::RowMajor;
    using LayoutB = layout::RowMajor;
    using LayoutC = layout::RowMajor;
    using LayoutO = layout::RowMajor;

    LayoutA layoutA = LayoutA::MakeLayout<ElementA>(m, k);
    LayoutB layoutB = LayoutB::MakeLayout<ElementB>(k, n);
    LayoutC layoutC = LayoutC::MakeLayout<ElementC>(n, n1);

    size_t lenA = layoutA.Capacity();
    size_t lenB = layoutB.Capacity();
    size_t lenC = layoutC.Capacity();

    size_t sizeA = lenA * sizeof(ElementA);
    size_t sizeB = lenB * sizeof(ElementB);
    size_t sizeC = lenC * sizeof(ElementC);

    using ElementScale0PerChannel = uint64_t;
    using ElementScale0Host = float;
    using LayoutScale0PerChannel = layout::VectorLayout;
    LayoutScale0PerChannel layoutScale0PerChannel(n);
    size_t lenScale0PerChannel = n;
    size_t sizeScale0PerChannel = lenScale0PerChannel * sizeof(ElementScale0PerChannel);

    std::vector<ElementAHost> hostA(lenA);
    std::vector<ElementBHost> hostB(lenB);
    std::vector<ElementCHost> hostC(lenC);
    std::vector<ElementScale0Host> hostScale0PerChannel(lenScale0PerChannel);

    StubInput(m, n1, n, k, hostA.data(), hostB.data(), hostC.data(), hostScale0PerChannel.data());

    uint8_t *deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *deviceC{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceC), sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceC, sizeC, hostC.data(), sizeC, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *deviceScale0PerChannel{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceScale0PerChannel), sizeScale0PerChannel, ACL_MEM_MALLOC_HUGE_FIRST));
    ScaleFromFloatToUint64((uint64_t *)deviceScale0PerChannel, (float *)hostScale0PerChannel.data(), lenScale0PerChannel);

    size_t sizeWorkspace{1024 * 1024 * 4};
    uint8_t *deviceWorkspace{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceWorkspace), sizeWorkspace, ACL_MEM_MALLOC_HUGE_FIRST));

    SuccessiveMatmulTiling::SuccessiveMatmulInfo succMatmulInfo;
    succMatmulInfo.m = m;
    succMatmulInfo.n1 = n1;
    succMatmulInfo.n = n;
    succMatmulInfo.k = k;

    succMatmulInfo.isBc = false;

    uint32_t isPerChannel = false;
    if constexpr (std::is_same_v<ElementA, int8_t>) {
        isPerChannel = ENABLE_PER_CHANNEL_SCALE_;
    } else {
        isPerChannel = false;
    }
    succMatmulInfo.isPerChannel = isPerChannel;
    
    succMatmulInfo.isPerChannel = std::is_same_v<ElementScale0PerChannel, ElementScale0Host>;

    SuccessiveMatmulTilingData succMatmulTilingData;
    SuccessiveMatmulTiling::GetSuccessiveMatmulTilingParam(succMatmulInfo, blockDim, succMatmulTilingData);

    void *hostTiling = reinterpret_cast<void*>(&succMatmulTilingData);
    size_t tilingSize = sizeof(SuccessiveMatmulTilingData);
    uint8_t *deviceTiling;
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceTiling), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceTiling, tilingSize, hostTiling, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Prepare output buffer
    LayoutO layoutO = LayoutO::MakeLayout<ElementO>(m, n1);
    size_t lenO = layoutO.Capacity();
    size_t sizeO = lenO * sizeof(ElementO);

    uint8_t *deviceO{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceO), sizeO, ACL_MEM_MALLOC_HUGE_FIRST));

    // Prepare FFTS address
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

#if defined(ENABLE_ASCENDC_DUMP)
    uint8_t *deviceDump(nullptr);
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST));
#endif
    Gemm::Kernel::Custom::SuccessiveMatmul<ElementA, ElementB, ElementC, ElementO><<<blockDim, nullptr, stream>>>(fftsAddr,
        deviceA,
        deviceB,
        deviceC,
        perTensorScale0,
        perTensorScale1,
        deviceScale0PerChannel,
        deviceO,
        deviceTiling,
        deviceWorkspace
#if defined(ENABLE_ASCENDC_DUMP)
        , 
        deviceDump);
#else 
    );
#endif

    ACL_CHECK(aclrtSynchronizeStream(stream));

#if defined(ENABLE_ASCENDC_DUMP)
    Adx::AdumpPrintWorkSpace(deviceDump, ALL_DUMPSIZE, stream, "50_successive_matmul");
#endif
    std::vector<ElementOHost> hostO(lenO);
    printf("host0 len = %ld \n", lenO);
    ACL_CHECK(aclrtMemcpy(hostO.data(), sizeO, deviceO, sizeO, ACL_MEMCPY_DEVICE_TO_HOST));

    using LayoutTmp = layout::RowMajor;
    using ElementTmpHost = HostType_t<ElementO>;
    LayoutTmp layoutTmp = LayoutTmp::MakeLayout<ElementTmpHost>(m, k);
    printf("layoutTmp len = %ld \n", layoutTmp.Capacity());
    std::vector<ElementTmpHost> hostTmp(layoutTmp.Capacity());

    if (isPerChannel == true) {
        golden::ComputeMatmul(
            options.problemShape1,
            hostA, layoutA,
            hostB, layoutB,
            hostScale0PerChannel,
            hostTmp, layoutTmp);
    } else {
        golden::ComputeMatmul(
            options.problemShape1,
            hostA, layoutA,
            hostB, layoutB,
            perTensorScale0,
            hostTmp, layoutTmp);
    }

    using LayoutOGolden = layout::RowMajor;
    LayoutOGolden layoutO2 = LayoutOGolden::MakeLayout<int8_t>(m, n1);
    printf("layoutO2 len = %ld \n", layoutO2.Capacity());
    std::vector<ElementOHost> hostGolden(layoutO2.Capacity());
    golden::ComputeMatmul(
        options.problemShape2,
        hostTmp, layoutTmp,
        hostC, layoutC,
        perTensorScale1,
        hostGolden, layoutO2);

    std::vector<uint64_t> errorIndices = golden::CompareData(hostO, hostGolden, k);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    aclrtFree(deviceA);
    aclrtFree(deviceB);
    aclrtFree(deviceC);
    aclrtFree(deviceO);
    aclrtFree(deviceTiling);
    aclrtFree(deviceWorkspace);

#if defined(ENABLE_ASCENDC_DUMP)
    aclrtFree(deviceDump);
#endif

    // Destroy specified Stream and reset device.
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
}
/// Entry point to mla example.

int main(int argc, const char **argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    Run(options);
    return 0;
}