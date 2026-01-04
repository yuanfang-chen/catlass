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

#include <tiling/platform/platform_ascendc.h>
#include "mla_preprocess_kernel.cpp"
#include "golden.hpp"
#include "helper.hpp"

using namespace std;
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;

// This code section describes the parameters to execute the run function.
struct Options {
    static constexpr auto HELPER = "Usage: 39_mla_preprocess $b $s $he $headNum $blockNum $blockSize $cacheMode $dtype $weightDkvKrDqFormat $weightUqQrFormat $weightUkFormat "
                                   "[--epsilon_cq EPSILON_CQ --epsilon_ckv EPSILON_CKV --device deviceId]\n";
    static constexpr auto MIN_ARGS = 12;

    // Define default value.
    uint32_t b{0};
    uint32_t s{0};
    uint32_t he{0};
    uint32_t headNum{0};
    uint32_t blockNum{0};
    uint32_t blockSize{0};
    uint8_t cacheMode{0};
    uint8_t weightDkvKrDqFormat{0};
    uint8_t weightUqQrFormat{0};
    uint8_t weightUkFormat{0};
    double rmsnorm_epsilon_cq{0.000001};
    double rmsnorm_epsilon_ckv{0.000001};
    uint32_t deviceId{0};
    string dataType = "float16";
    string dataPath = "../../examples/500_mla_preprocess/data";

    Options() = default;

    // Define function to parse the command-line arguments.
    int Parse(int argc, const char **argv)
    {
        // The number of arguments must >= 11.
        if (argc < MIN_ARGS) {
            printf(HELPER);
            return -1;
        }

        // Allocate arguments to parameters.
        uint32_t argIndex = 1;
        b = atoi(argv[argIndex++]);
        s = atoi(argv[argIndex++]);
        he = atoi(argv[argIndex++]);
        headNum = atoi(argv[argIndex++]);
        blockNum = atoi(argv[argIndex++]);
        blockSize = atoi(argv[argIndex++]);
        cacheMode = atoi(argv[argIndex++]);
        dataType = string(argv[argIndex++]);
        weightDkvKrDqFormat = atoi(argv[argIndex++]);
        weightUqQrFormat = atoi(argv[argIndex++]);
        weightUkFormat = atoi(argv[argIndex++]);
        while (argIndex < argc) {
            string flag = string(argv[argIndex++]);
            if (flag == "--epsilon_cq") {
                rmsnorm_epsilon_cq = atof(argv[argIndex++]);
            } else if (flag == "--epsilon_ckv") {
                rmsnorm_epsilon_ckv = atof(argv[argIndex++]);
            } else if (flag == "--device") {
                deviceId = atoi(argv[argIndex++]);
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

void Run(const Options &options)
{
    aclrtStream stream{nullptr};

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    uint32_t aicoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    uint32_t b = options.b;
    uint32_t s = options.s;
    uint32_t bs = b * s;
    uint32_t he = options.he;
    uint32_t headNum = options.headNum;
    uint32_t blockNum = options.blockNum;
    uint32_t blockSize = options.blockSize;
    uint8_t cacheMode = options.cacheMode;
    uint8_t weightDkvKrDqFormat = options.weightDkvKrDqFormat;
    uint8_t weightUqQrFormat = options.weightUqQrFormat;
    uint8_t weightUkFormat = options.weightUkFormat;
    double rmsnorm_epsilon_cq = options.rmsnorm_epsilon_cq;
    double rmsnorm_epsilon_ckv = options.rmsnorm_epsilon_ckv;
    string dataType = options.dataType;
    string dataPath = options.dataPath;

    if (cacheMode != 0 && cacheMode != 1) {
        cerr << "[ERROR] cacheMode must be 0 or 1." << endl;
        return;
    }

    if (dataType != "float16" && dataType != "bfloat16") {
        cerr << "[ERROR] dtype must be 'float16' or 'bfloat16'." << endl;
        return;
    }

    // data size
    uint32_t token_x_size = bs * he * sizeof(half);
    uint32_t weight_dkv_kr_dq_size = he * 2112 * sizeof(int8_t);
    uint32_t weight_uq_qr_size = 1536 * headNum * 192 * sizeof(int8_t);
    uint32_t weight_uk_size = headNum * 128 * 512 * sizeof(half);
    uint32_t rmsNormGammaCq_size = 1536 * sizeof(half);
    uint32_t rmsNormGammaCkv_size = 512 * sizeof(half);
    uint32_t rope_sin_size = bs * 64 * sizeof(half);
    uint32_t cache_index_size = bs * sizeof(int64_t);
    uint32_t kv_cache_size = blockNum * 128 * 1 * 512 * sizeof(half);
    uint32_t kr_cache_size = blockNum * 128 * 1 * 64 * sizeof(half);
    uint32_t dequant_scale_x_size = bs * sizeof(float);
    uint32_t dequant_scale_w_dkv_kr_dq_size = 2112 * sizeof(float);
    uint32_t dequant_scale_w_uq_qr_size = headNum * 192 * sizeof(float);
    uint32_t quant_scale_ckr_size = 1 * 64 * sizeof(float);
    uint32_t quant_scale_ckv_size = 1 * 512 * sizeof(float);
    uint32_t s1Size = bs * he * sizeof(int8_t);
    uint32_t s2Size = bs * max(2112, headNum * 192) * sizeof(int32_t);
    uint32_t s3Size = bs * 2112 * sizeof(half);
    uint32_t s4Size = bs * headNum * 192 * sizeof(half);
    uint32_t s5Size = 2 * bs * sizeof(float);
    uint32_t workspaceSize = s1Size + s2Size + s3Size + s4Size + s5Size;
    uint32_t query_out_size = bs * headNum * 512 * sizeof(half);
    uint32_t query_rope_out_size = bs * headNum * 64 * sizeof(half);
    uint32_t dequant_scale_q_nope_size = bs * sizeof(float);

    uint8_t *token_x_host, *weight_dkv_kr_dq_host, *weight_uq_qr_host, *weight_uk_host;
    uint8_t *token_x_device, *weight_dkv_kr_dq_device, *weight_uq_qr_device, *weight_uk_device;
    uint8_t *rmsNormGammaCq_host, *rmsNormGammaCkv_host;
    uint8_t *rmsNormGammaCq_device, *rmsNormGammaCkv_device;
    uint8_t *rope_sin_host, *rope_cos_host, *cache_index_host, *kv_cache_host, *kr_cache_host;
    uint8_t *rope_sin_device, *rope_cos_device, *cache_index_device, *kv_cache_device, *kr_cache_device;
    uint8_t *dequant_scale_x_host, *dequant_scale_w_dkv_kr_dq_host, *dequant_scale_w_uq_qr_host;
    uint8_t *dequant_scale_x_device, *dequant_scale_w_dkv_kr_dq_device, *dequant_scale_w_uq_qr_device;
    uint8_t *quant_scale_ckv_host, *quant_scale_ckr_host;
    uint8_t *quant_scale_ckv_device, *quant_scale_ckr_device;
    uint8_t *query_out_device, *query_rope_out_device, *dequant_scale_q_nope_device; // 算子输出
    uint8_t *deviceWorkspace; // 中间计算结果

    AllocMem(&token_x_host, &token_x_device, token_x_size);
    ReadFile(dataPath + "/token_x.bin", token_x_host, token_x_size);
    ACL_CHECK(aclrtMemcpy(token_x_device, token_x_size, token_x_host, token_x_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&weight_dkv_kr_dq_host, &weight_dkv_kr_dq_device, weight_dkv_kr_dq_size);
    ReadFile(dataPath + "/weight_dkv_kr_dq.bin", weight_dkv_kr_dq_host, weight_dkv_kr_dq_size);
    ACL_CHECK(aclrtMemcpy(weight_dkv_kr_dq_device, weight_dkv_kr_dq_size, weight_dkv_kr_dq_host, weight_dkv_kr_dq_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&weight_uq_qr_host, &weight_uq_qr_device, weight_uq_qr_size);
    ReadFile(dataPath + "/weight_uq_qr.bin", weight_uq_qr_host, weight_uq_qr_size);
    ACL_CHECK(aclrtMemcpy(weight_uq_qr_device, weight_uq_qr_size, weight_uq_qr_host, weight_uq_qr_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&weight_uk_host, &weight_uk_device, weight_uk_size);
    ReadFile(dataPath + "/weight_uk.bin", weight_uk_host, weight_uk_size);
    ACL_CHECK(aclrtMemcpy(weight_uk_device, weight_uk_size, weight_uk_host, weight_uk_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&rmsNormGammaCq_host, &rmsNormGammaCq_device, rmsNormGammaCq_size);
    ReadFile(dataPath + "/rmsNormGammaCq.bin", rmsNormGammaCq_host, rmsNormGammaCq_size);
    ACL_CHECK(aclrtMemcpy(rmsNormGammaCq_device, rmsNormGammaCq_size, rmsNormGammaCq_host, rmsNormGammaCq_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&rmsNormGammaCkv_host, &rmsNormGammaCkv_device, rmsNormGammaCkv_size);
    ReadFile(dataPath + "/rmsNormGammaCkv.bin", rmsNormGammaCkv_host, rmsNormGammaCkv_size);
    ACL_CHECK(aclrtMemcpy(rmsNormGammaCkv_device, rmsNormGammaCkv_size, rmsNormGammaCkv_host, rmsNormGammaCkv_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&rope_sin_host, &rope_sin_device, rope_sin_size);
    ReadFile(dataPath + "/rope_sin.bin", rope_sin_host, rope_sin_size);
    ACL_CHECK(aclrtMemcpy(rope_sin_device, rope_sin_size, rope_sin_host, rope_sin_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&rope_cos_host, &rope_cos_device, rope_sin_size);
    ReadFile(dataPath + "/rope_cos.bin", rope_cos_host, rope_sin_size);
    ACL_CHECK(aclrtMemcpy(rope_cos_device, rope_sin_size, rope_cos_host, rope_sin_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&cache_index_host, &cache_index_device, cache_index_size);
    ReadFile(dataPath + "/cache_index.bin", cache_index_host, cache_index_size);
    ACL_CHECK(aclrtMemcpy(cache_index_device, cache_index_size, cache_index_host, cache_index_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&kv_cache_host, &kv_cache_device, kv_cache_size);
    ReadFile(dataPath + "/kv_cache.bin", kv_cache_host, kv_cache_size);
    ACL_CHECK(aclrtMemcpy(kv_cache_device, kv_cache_size, kv_cache_host, kv_cache_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&kr_cache_host, &kr_cache_device, kr_cache_size);
    ReadFile(dataPath + "/kr_cache.bin", kr_cache_host, kr_cache_size);
    ACL_CHECK(aclrtMemcpy(kr_cache_device, kr_cache_size, kr_cache_host, kr_cache_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&dequant_scale_x_host, &dequant_scale_x_device, dequant_scale_x_size);
    ReadFile(dataPath + "/dequant_scale_x.bin", dequant_scale_x_host, dequant_scale_x_size);
    ACL_CHECK(aclrtMemcpy(dequant_scale_x_device, dequant_scale_x_size, dequant_scale_x_host, dequant_scale_x_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&dequant_scale_w_dkv_kr_dq_host, &dequant_scale_w_dkv_kr_dq_device, dequant_scale_w_dkv_kr_dq_size);
    ReadFile(dataPath + "/dequant_scale_w_dkv_kr_dq.bin", dequant_scale_w_dkv_kr_dq_host, dequant_scale_w_dkv_kr_dq_size);
    ACL_CHECK(aclrtMemcpy(dequant_scale_w_dkv_kr_dq_device, dequant_scale_w_dkv_kr_dq_size, dequant_scale_w_dkv_kr_dq_host, dequant_scale_w_dkv_kr_dq_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&dequant_scale_w_uq_qr_host, &dequant_scale_w_uq_qr_device, dequant_scale_w_uq_qr_size);
    ReadFile(dataPath + "/dequant_scale_w_uq_qr.bin", dequant_scale_w_uq_qr_host, dequant_scale_w_uq_qr_size);
    ACL_CHECK(aclrtMemcpy(dequant_scale_w_uq_qr_device, dequant_scale_w_uq_qr_size, dequant_scale_w_uq_qr_host, dequant_scale_w_uq_qr_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&quant_scale_ckr_host, &quant_scale_ckr_device, quant_scale_ckr_size);
    ReadFile(dataPath + "/quant_scale_ckr.bin", quant_scale_ckr_host, quant_scale_ckr_size);
    ACL_CHECK(aclrtMemcpy(quant_scale_ckr_device, quant_scale_ckr_size, quant_scale_ckr_host, quant_scale_ckr_size, ACL_MEMCPY_HOST_TO_DEVICE));

    AllocMem(&quant_scale_ckv_host, &quant_scale_ckv_device, quant_scale_ckv_size);
    ReadFile(dataPath + "/quant_scale_ckv.bin", quant_scale_ckv_host, quant_scale_ckv_size);
    ACL_CHECK(aclrtMemcpy(quant_scale_ckv_device, quant_scale_ckv_size, quant_scale_ckv_host, quant_scale_ckv_size, ACL_MEMCPY_HOST_TO_DEVICE));

    ACL_CHECK(aclrtMalloc((void **)&deviceWorkspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&query_out_device, query_out_size, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&query_rope_out_device, query_rope_out_size, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc((void **)&dequant_scale_q_nope_device, dequant_scale_q_nope_size, ACL_MEM_MALLOC_HUGE_FIRST));

    // get tiling
    MlaPreprocessTiling::MlaPreprocessInfo mpInfo;
    mpInfo.b = b;
    mpInfo.s = s;
    mpInfo.he = he;
    mpInfo.headNum = headNum;
    mpInfo.cacheMode = cacheMode;
    mpInfo.dataType = dataType == "float16" ? 0 : 1;
    mpInfo.blockNum = blockNum;
    mpInfo.blockSize = blockSize;
    mpInfo.weightDkvKrDqFormat = weightDkvKrDqFormat;
    mpInfo.weightUqQrFormat = weightUqQrFormat;
    mpInfo.weightUkFormat = weightUkFormat;
    mpInfo.rmsnorm_epsilon_cq = (float)rmsnorm_epsilon_cq;
    mpInfo.rmsnorm_epsilon_ckv = (float)rmsnorm_epsilon_ckv;
    MlaPreprocessTilingData mpTilingData;
    MlaPreprocessTiling::GetMpTilingParam(mpInfo, aicoreNum, mpTilingData);

    // Prepare FFTS address
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    int32_t tilingKey = (mpInfo.dataType << 2) + cacheMode;
    tilingKey = (tilingKey << 1) + weightDkvKrDqFormat;
    tilingKey = (tilingKey << 1) + weightUqQrFormat;
    tilingKey = (tilingKey << 1) + weightUkFormat;
    tilingKey = (tilingKey << 2);

    #define GENERATE_MLA_PREPROCESS_CASE(v1, v2, v3, v4, v5) \
        MlaPreprocess<v1, v2, v3, v4, v5><<<aicoreNum, nullptr, stream>>>(fftsAddr, \
            token_x_device, weight_dkv_kr_dq_device, weight_uq_qr_device,  weight_uk_device, \
            rmsNormGammaCq_device, rmsNormGammaCkv_device, rope_sin_device, rope_cos_device, \
            cache_index_device, kv_cache_device, kr_cache_device, \
            dequant_scale_x_device, dequant_scale_w_dkv_kr_dq_device, dequant_scale_w_uq_qr_device, \
            quant_scale_ckv_device, quant_scale_ckr_device, \
            query_out_device, query_rope_out_device, dequant_scale_q_nope_device, \
            deviceWorkspace, mpTilingData)

    #define MLA_PREPROCESS_CASE(key, v1, v2) \
        if (key == 0) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 0, 0, 0); \
        } else if (key == 4) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 0, 0, 1); \
        } else if (key == 8) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 0, 1, 0); \
        } else if (key == 12) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 0, 1, 1); \
        } else if (key == 16) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 1, 0, 0); \
        } else if (key == 20) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 1, 0, 1); \
        } else if (key == 24) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 1, 1, 0); \
        } else if (key == 28) { \
            GENERATE_MLA_PREPROCESS_CASE(v1, v2, 1, 1, 1); \
        } 

    if (tilingKey < 128) {
        if (tilingKey / 32 == 0) {
            MLA_PREPROCESS_CASE(tilingKey % 32, 0, 0)
        } else if (tilingKey / 32 == 1) {
            MLA_PREPROCESS_CASE(tilingKey % 32, 0, 1)
        }
    } else {
        tilingKey -= 128;
        if (tilingKey / 32 == 0) {
            MLA_PREPROCESS_CASE(tilingKey % 32, 1, 0)
        } else if (tilingKey / 32 == 1) {
            MLA_PREPROCESS_CASE(tilingKey % 32, 1, 1)
        }
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    if (dataType == "float16") {
        std::vector<float> expectedQueryRopeOut(bs * headNum * 64);
        ReadFile(dataPath + "/query_rope_out.bin", expectedQueryRopeOut.data(), bs * headNum * 64 * sizeof(float));
        std::vector<float> expectedKrCache(blockNum * 128 * 1 * 64);
        ReadFile(dataPath + "/kr_cache_out.bin", expectedKrCache.data(), blockNum * 128 * 1 * 64 * sizeof(float));
        std::vector<fp16_t> queryRopeOut(bs * headNum * 64);
        ACL_CHECK(aclrtMemcpy(queryRopeOut.data(), query_rope_out_size, query_rope_out_device, query_rope_out_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<fp16_t> krCache(blockNum * 128 * 1 * 64);
        ACL_CHECK(aclrtMemcpy(krCache.data(), kr_cache_size, kr_cache_device, kr_cache_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<uint64_t> queryRopeOutErrorIndices = golden::CompareData(queryRopeOut, expectedQueryRopeOut, bs * headNum * 64);
        if (queryRopeOutErrorIndices.empty()) {
            std::cout << "Compare queryRopeOut success." << std::endl;
        } else {
            std::cerr << "Compare queryRopeOut failed. Error count: " << queryRopeOutErrorIndices.size() << std::endl;
        }
        std::vector<uint64_t> krCacheErrorIndices = golden::CompareData(krCache, expectedKrCache, blockNum * 128 * 1 * 64);
        if (krCacheErrorIndices.empty()) {
            std::cout << "Compare krCache success." << std::endl;
        } else {
            std::cerr << "Compare krCache failed. Error count: " << krCacheErrorIndices.size() << std::endl;
        }
    } else {
        std::vector<float> expectedQueryRopeOut(bs * headNum * 64);
        ReadFile(dataPath + "/query_rope_out.bin", expectedQueryRopeOut.data(), bs * headNum * 64 * sizeof(float));
        std::vector<float> expectedKrCache(blockNum * 128 * 1 * 64);
        ReadFile(dataPath + "/kr_cache_out.bin", expectedKrCache.data(), blockNum * 128 * 1 * 64 * sizeof(float));
        std::vector<bfloat16> queryRopeOut(bs * headNum * 64);
        ACL_CHECK(aclrtMemcpy(queryRopeOut.data(), query_rope_out_size, query_rope_out_device, query_rope_out_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<bfloat16> krCache(blockNum * 128 * 1 * 64);
        ACL_CHECK(aclrtMemcpy(krCache.data(), kr_cache_size, kr_cache_device, kr_cache_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<uint64_t> queryRopeOutErrorIndices = golden::CompareData(queryRopeOut, expectedQueryRopeOut, bs * headNum * 64);
        if (queryRopeOutErrorIndices.empty()) {
            std::cout << "Compare queryRopeOut success." << std::endl;
        } else {
            std::cerr << "Compare queryRopeOut failed. Error count: " << queryRopeOutErrorIndices.size() << std::endl;
        }
        std::vector<uint64_t> krCacheErrorIndices = golden::CompareData(krCache, expectedKrCache, blockNum * 128 * 1 * 64);
        if (krCacheErrorIndices.empty()) {
            std::cout << "Compare krCache success." << std::endl;
        } else {
            std::cerr << "Compare krCache failed. Error count: " << krCacheErrorIndices.size() << std::endl;
        }
    }

    std::vector<float> expectedQueryOut(bs * headNum * 512);
    ReadFile(dataPath + "/query_out.bin", expectedQueryOut.data(), bs * headNum * 512 * sizeof(float));
    std::vector<float> expectedKvCache(blockNum * 128 * 1 * 512);
    ReadFile(dataPath + "/kv_cache_out.bin", expectedKvCache.data(), blockNum * 128 * 1 * 512 * sizeof(float));

    if (dataType == "float16") {
        std::vector<fp16_t> queryOut(bs * headNum * 512);
        ACL_CHECK(aclrtMemcpy(queryOut.data(), query_out_size, query_out_device, query_out_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<fp16_t> kvCache(blockNum * 128 * 1 * 512);
        ACL_CHECK(aclrtMemcpy(kvCache.data(), kv_cache_size, kv_cache_device, kv_cache_size, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<uint64_t> queryOutErrorIndices = golden::CompareData(queryOut, expectedQueryOut, bs * headNum * 512);
        if (queryOutErrorIndices.empty()) {
            std::cout << "Compare queryOut success." << std::endl;
        } else {
            std::cerr << "Compare queryOut failed. Error count: " << queryOutErrorIndices.size() << std::endl;
        }
        std::vector<uint64_t> kvCacheErrorIndices = golden::CompareData(kvCache, expectedKvCache, blockNum * 128 * 1 * 512);
        if (kvCacheErrorIndices.empty()) {
            std::cout << "Compare kvCache success." << std::endl;
        } else {
            std::cerr << "Compare kvCache failed. Error count: " << kvCacheErrorIndices.size() << std::endl;
        }
    } else {
        std::vector<bfloat16> queryOut(bs * headNum * 512);
        ACL_CHECK(aclrtMemcpy(queryOut.data(), query_out_size, query_out_device, query_out_size, ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<bfloat16> kvCache(blockNum * 128 * 1 * 512);
        ACL_CHECK(aclrtMemcpy(kvCache.data(), kv_cache_size, kv_cache_device, kv_cache_size, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<uint64_t> queryOutErrorIndices = golden::CompareData(queryOut, expectedQueryOut, bs * headNum * 512);
        if (queryOutErrorIndices.empty()) {
            std::cout << "Compare queryOut success." << std::endl;
        } else {
            std::cerr << "Compare queryOut failed. Error count: " << queryOutErrorIndices.size() << std::endl;
        }
        std::vector<uint64_t> kvCacheErrorIndices = golden::CompareData(kvCache, expectedKvCache, blockNum * 128 * 1 * 512);
        if (kvCacheErrorIndices.empty()) {
            std::cout << "Compare kvCache success." << std::endl;
        } else {
            std::cerr << "Compare kvCache failed. Error count: " << kvCacheErrorIndices.size() << std::endl;
        }
    }

    FreeMem(token_x_host, token_x_device);
    FreeMem(weight_dkv_kr_dq_host, weight_dkv_kr_dq_device);
    FreeMem(weight_uq_qr_host, weight_uq_qr_device);
    FreeMem(weight_uk_host, weight_uk_device);
    FreeMem(rmsNormGammaCq_host, rmsNormGammaCq_device);
    FreeMem(rmsNormGammaCkv_host, rmsNormGammaCkv_device);
    FreeMem(rope_sin_host, rope_sin_device);
    FreeMem(rope_cos_host, rope_cos_device);
    FreeMem(cache_index_host, cache_index_device);
    FreeMem(kv_cache_host, kv_cache_device);
    FreeMem(kr_cache_host, kr_cache_device);
    FreeMem(dequant_scale_x_host, dequant_scale_x_device);
    FreeMem(dequant_scale_w_dkv_kr_dq_host, dequant_scale_w_dkv_kr_dq_device);
    FreeMem(dequant_scale_w_uq_qr_host, dequant_scale_w_uq_qr_device);
    FreeMem(quant_scale_ckv_host, quant_scale_ckv_device);
    FreeMem(quant_scale_ckr_host, quant_scale_ckr_device);
    aclrtFree(deviceWorkspace);
    aclrtFree(query_out_device);
    aclrtFree(query_rope_out_device);
    aclrtFree(dequant_scale_q_nope_device);

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
}

int main(int argc, const char **argv)
{
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    Run(options);
    return 0;
}