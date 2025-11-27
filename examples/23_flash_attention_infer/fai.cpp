/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

// Helper methods to check for errors
#include "fai_kernel.cpp"
#include "fai_tiling.cpp"
#include "golden.hpp"
#include "helper.hpp"

using namespace std;

// This code section describes the parameters to execute the run function.
struct Options {
    static constexpr auto HELPER =
        "Usage: fai batch qSeqlen kvSeqlen numHeads kvHeads embeddingSize isVariedLen maskType [--dtype DTYPE "
        "--datapath DATA_PATH --device DEVICE_ID]\n";
    static constexpr auto MIN_ARGS = 7;

    // Define default value.
    uint32_t batch{0};
    uint32_t qSeqlen{0};
    uint32_t kvSeqlen{0};
    uint32_t numHeads{0};
    uint32_t kvHeads{0};
    uint32_t embeddingSize{0};
    uint32_t isVariedLen{0};
    uint32_t maskType{0};
    uint32_t deviceId{0};
    uint32_t blockSize{128};
    string dataType = "half";
    string dataPath = "../../examples/23_flash_attention_infer/data";

    Options() = default;

    // Define function to parse the command-line arguments.
    int Parse(int argc, const char **argv) {
        // The number of arguments must >= 7.
        if (argc < MIN_ARGS) {
            printf(HELPER);
            return -1;
        }

        // Allocate arguments to parameters.
        uint32_t argIndex = 1;
        batch = atoi(argv[argIndex++]);
        qSeqlen = atoi(argv[argIndex++]);
        kvSeqlen = atoi(argv[argIndex++]);
        numHeads = atoi(argv[argIndex++]);
        kvHeads = atoi(argv[argIndex++]);
        embeddingSize = atoi(argv[argIndex++]);
        isVariedLen = atoi(argv[argIndex++]);
        maskType = atoi(argv[argIndex++]);
        while (argIndex < argc) {
            string flag = string(argv[argIndex++]);
            if (flag == "--datapath") {
                dataPath = string(argv[argIndex++]);
            } else if (flag == "--device") {
                deviceId = atoi(argv[argIndex++]);
            } else if (flag == "--dtype") {
                dataType = string(argv[argIndex++]);
            } else {
                printf(HELPER);
                return -1;
            }
        }
        return 0;
    }
};

static void AllocMem(uint8_t **host, uint8_t **device, size_t size) {
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(host), size));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(device), size, ACL_MEM_MALLOC_HUGE_FIRST));
}

static void FreeMem(uint8_t *host, uint8_t *device) {
    ACL_CHECK(aclrtFreeHost(host));
    ACL_CHECK(aclrtFree(device));
}

// Allocate several matrices in NPU device memory and call a
// CATLASS FAI kernel.
static void Run(const Options &options) {
    aclrtStream stream{nullptr};
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // Parameters initialization.
    int32_t batch = options.batch;
    int32_t qSeqlen = options.qSeqlen;
    int32_t kvSeqlen = options.kvSeqlen;
    int32_t numHeads = options.numHeads;
    int32_t kvHeads = options.kvHeads;
    int32_t embeddingSize = options.embeddingSize;
    int32_t blockSize = options.blockSize;
    int32_t maskType = options.maskType;
    string dataType = options.dataType;
    string dataPath = options.dataPath;
    int32_t maxKvSeqlen = kvSeqlen;
    int32_t numBlocks = batch * ((maxKvSeqlen + blockSize - 1) / blockSize);

    if ((dataType != "half") && (dataType != "bf16")) {
        cerr << "[ERROR] dtype must be 'half' or 'bf16'." << endl;
        return;
    }

    // read qNtokens num
    void *qNtokens = nullptr;
    ACL_CHECK(aclrtMallocHost(&qNtokens, 1 * sizeof(int32_t)));
    ReadFile(dataPath + "/q_ntokens.bin", qNtokens, 1 * sizeof(int32_t));
    int32_t numTokens = static_cast<int32_t *>(qNtokens)[0];

    uint64_t seqArraySize = batch * sizeof(int64_t);
    uint64_t qoSize = (uint64_t)numTokens * (uint64_t)numHeads * (uint64_t)embeddingSize * sizeof(fp16_t);
    uint64_t kvSize = (uint64_t)numBlocks * (uint64_t)blockSize * (uint64_t)kvHeads * (uint64_t)embeddingSize
                      * sizeof(fp16_t);
    uint64_t maskSize = 1024 * 1024 * sizeof(fp16_t);
    uint64_t blockTableSize = static_cast<uint64_t>(
        batch * ((maxKvSeqlen + blockSize - 1) / blockSize) * sizeof(int32_t)
    );
    // ?????
    uint32_t tilingSize = sizeof(FATilingData);

    // Allocate matrices in host and device memory.
    uint8_t *qSeqHost;
    uint8_t *qSeqDevice;
    AllocMem(&qSeqHost, &qSeqDevice, seqArraySize);
    ReadFile(dataPath + "/q_seqlen.bin", qSeqHost, seqArraySize);
    ACL_CHECK(aclrtMemcpy(qSeqDevice, seqArraySize, qSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory.
    uint8_t *kvSeqHost;
    uint8_t *kvSeqDevice;
    AllocMem(&kvSeqHost, &kvSeqDevice, seqArraySize);
    ReadFile(dataPath + "/kv_seqlen.bin", kvSeqHost, seqArraySize);
    ACL_CHECK(aclrtMemcpy(kvSeqDevice, seqArraySize, kvSeqHost, seqArraySize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix q.
    uint8_t *qHost;
    uint8_t *qDevice;
    AllocMem(&qHost, &qDevice, qoSize);
    ReadFile(dataPath + "/q.bin", qHost, qoSize);
    ACL_CHECK(aclrtMemcpy(qDevice, qoSize, qHost, qoSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix k.
    uint8_t *kHost;
    uint8_t *kDevice;
    AllocMem(&kHost, &kDevice, kvSize);
    ReadFile(dataPath + "/k.bin", kHost, kvSize);
    ACL_CHECK(aclrtMemcpy(kDevice, kvSize, kHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix v.
    uint8_t *vHost;
    uint8_t *vDevice;
    AllocMem(&vHost, &vDevice, kvSize);
    ReadFile(dataPath + "/v.bin", vHost, kvSize);
    ACL_CHECK(aclrtMemcpy(vDevice, kvSize, vHost, kvSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in host and device memory and load Matrix v.
    uint8_t *maskHost;
    uint8_t *maskDevice;
    if (maskType == 1) {
        AllocMem(&maskHost, &maskDevice, maskSize);
        ReadFile(dataPath + "/mask.bin", maskHost, maskSize);
        ACL_CHECK(aclrtMemcpy(maskDevice, maskSize, maskHost, maskSize, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Allocate matrices in host and device memory and load Matrix block_table.
    uint8_t *blockTableHost;
    uint8_t *blockTableDevice;
    AllocMem(&blockTableHost, &blockTableDevice, blockTableSize);
    ReadFile(dataPath + "/block_table.bin", blockTableHost, blockTableSize);
    ACL_CHECK(aclrtMemcpy(blockTableDevice, blockTableSize, blockTableHost, blockTableSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Allocate matrices in device memory for workspace.
    // One base workspace block contains 65536 elements.
    uint64_t mm1OutSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t smOnlineOutSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(fp16_t)
                               * FAInferTiling::NUM3;
    uint64_t mm2OutSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t UpdateSize = aicCoreNum * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
    uint64_t workSpaceSize = mm1OutSize + smOnlineOutSize + mm2OutSize + UpdateSize;

    uint8_t *sDevice;
    ACL_CHECK(aclrtMalloc((void **)(&sDevice), mm1OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *pDevice;
    ACL_CHECK(aclrtMalloc((void **)(&pDevice), smOnlineOutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *oTempDevice;
    ACL_CHECK(aclrtMalloc((void **)(&oTempDevice), mm2OutSize, ACL_MEM_MALLOC_HUGE_FIRST));
    uint8_t *oUpdateDevice;
    ACL_CHECK(aclrtMalloc((void **)(&oUpdateDevice), UpdateSize, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *oDevice{nullptr};
    ACL_CHECK(aclrtMalloc((void **)(&oDevice), qoSize * 2, ACL_MEM_MALLOC_HUGE_FIRST));

    uint8_t *tilingDevice;
    ACL_CHECK(aclrtMalloc((void **)(&tilingDevice), tilingSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    void *tilingHost = nullptr;
    ACL_CHECK(aclrtMallocHost(&tilingHost, tilingSize));
    uint32_t blockDim = aicCoreNum;

    FAInferTiling::FAInfo faInfo;
    faInfo.numTokens = numTokens;
    faInfo.numHeads = numHeads;
    faInfo.embeddingSize = embeddingSize;
    faInfo.numBlocks = numBlocks;
    faInfo.blockSize = blockSize;
    faInfo.kvHeads = kvHeads;
    faInfo.batch = batch;
    faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
    faInfo.qSeqlenList = reinterpret_cast<int64_t *>(qSeqHost);
    faInfo.kvSeqlenList = reinterpret_cast<int64_t *>(kvSeqHost);

    FATilingData faTilingData;

    FAInferTiling::GetFATilingParam(faInfo, blockDim, faTilingData);

    tilingHost = reinterpret_cast<void *>(&faTilingData);

    uint32_t tilingKey = 0;

    ACL_CHECK(aclrtMemcpy(tilingDevice, tilingSize, tilingHost, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // Prepare FFTS address
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    for (int i = 0; i < 1; i++) {
        volatile uint64_t dummy_zero = 0;
        int idx = blockDim % 100;

        if (false) {} else if (idx == 0) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (0 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (0 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 1) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (1 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (1 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 2) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (2 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (2 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 3) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (3 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (3 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 4) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (4 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (4 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 5) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (5 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (5 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 6) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (6 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (6 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 7) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (7 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (7 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 8) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (8 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (8 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 9) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (9 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (9 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 10) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (10 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (10 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 11) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (11 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (11 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 12) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (12 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (12 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 13) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (13 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (13 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 14) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (14 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (14 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 15) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (15 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (15 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 16) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (16 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (16 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 17) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (17 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (17 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 18) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (18 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (18 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 19) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (19 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (19 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 20) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (20 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (20 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 21) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (21 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (21 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 22) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (22 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (22 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 23) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (23 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (23 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 24) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (24 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (24 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 25) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (25 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (25 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 26) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (26 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (26 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 27) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (27 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (27 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 28) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (28 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (28 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 29) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (29 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (29 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 30) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (30 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (30 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 31) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (31 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (31 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 32) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (32 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (32 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 33) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (33 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (33 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 34) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (34 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (34 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 35) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (35 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (35 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 36) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (36 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (36 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 37) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (37 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (37 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 38) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (38 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (38 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 39) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (39 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (39 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 40) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (40 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (40 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 41) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (41 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (41 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 42) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (42 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (42 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 43) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (43 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (43 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 44) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (44 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (44 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 45) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (45 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (45 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 46) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (46 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (46 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 47) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (47 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (47 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 48) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (48 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (48 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 49) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (49 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (49 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 50) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (50 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (50 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 51) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (51 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (51 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 52) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (52 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (52 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 53) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (53 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (53 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 54) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (54 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (54 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 55) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (55 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (55 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 56) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (56 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (56 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 57) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (57 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (57 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 58) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (58 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (58 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 59) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (59 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (59 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 60) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (60 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (60 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 61) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (61 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (61 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 62) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (62 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (62 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 63) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (63 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (63 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 64) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (64 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (64 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 65) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (65 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (65 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 66) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (66 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (66 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 67) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (67 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (67 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 68) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (68 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (68 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 69) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (69 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (69 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 70) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (70 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (70 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 71) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (71 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (71 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 72) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (72 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (72 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 73) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (73 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (73 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 74) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (74 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (74 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 75) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (75 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (75 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 76) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (76 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (76 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 77) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (77 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (77 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 78) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (78 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (78 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 79) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (79 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (79 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 80) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (80 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (80 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 81) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (81 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (81 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 82) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (82 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (82 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 83) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (83 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (83 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 84) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (84 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (84 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 85) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (85 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (85 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 86) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (86 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (86 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 87) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (87 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (87 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 88) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (88 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (88 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 89) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (89 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (89 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 90) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (90 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (90 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 91) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (91 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (91 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 92) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (92 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (92 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 93) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (93 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (93 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 94) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (94 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (94 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 95) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (95 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (95 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 96) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (96 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (96 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 97) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (97 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (97 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 98) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (98 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (98 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        } else if (idx == 99) {
            if (dataType == "half") {
                FAInferFp16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (99 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            } else {
                FAInferBf16<<<blockDim, nullptr, stream>>>(
                    fftsAddr + (99 * dummy_zero), qDevice, kDevice, vDevice, maskDevice, blockTableDevice, oDevice, qSeqDevice, kvSeqDevice,
                    sDevice, pDevice, oTempDevice, oUpdateDevice, tilingDevice
                );
            }
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        // Copy the result from device to host
        vector<fp16_t> oHostHalf(qoSize / sizeof(fp16_t));
        vector<bfloat16> oHostBf16(qoSize / sizeof(bfloat16));
        if (dataType == "half") {
            ACL_CHECK(aclrtMemcpy(oHostHalf.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
        } else if (dataType == "bf16") {
            ACL_CHECK(aclrtMemcpy(oHostBf16.data(), qoSize, oDevice, qoSize, ACL_MEMCPY_DEVICE_TO_HOST));
        }

        // Compute the golden result
        vector<float> goldenHost(qoSize / sizeof(fp16_t));
        const size_t goldenSize = qoSize * 2;
        ReadFile(dataPath + "/golden.bin", goldenHost.data(), goldenSize);

        // Compare the result
        vector<uint64_t> errorIndices = (dataType == "half") ? golden::CompareData(oHostHalf, goldenHost, kvSeqlen)
                                                             : golden::CompareData(oHostBf16, goldenHost, kvSeqlen);
        if (errorIndices.empty()) {
            cout << "Compare success." << endl;
        } else {
            cerr << "Compare failed. Error count: " << errorIndices.size() << endl;
        }
    }

    // Free host memory allocations.
    FreeMem(qSeqHost, qSeqDevice);
    FreeMem(kvSeqHost, kvSeqDevice);
    FreeMem(qHost, qDevice);
    FreeMem(kHost, kDevice);
    FreeMem(vHost, vDevice);
    if (maskType == 1) {
        FreeMem(maskHost, maskDevice);
    }
    FreeMem(blockTableHost, blockTableDevice);
    aclrtFree(oDevice);
    aclrtFree(tilingDevice);
    aclrtFree(sDevice);
    aclrtFree(pDevice);
    aclrtFree(oTempDevice);
    aclrtFree(oUpdateDevice);
    aclrtFreeHost(tilingHost);
    aclrtFreeHost(qNtokens);

    // Destroy specified Stream and reset device.
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
}

/// Entry point to mla example.

int main(int argc, const char **argv) {
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    Run(options);
    return 0;
}