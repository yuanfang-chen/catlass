/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#ifndef FLASH_ATTENTION_TILING_DATA_DEF_H
#define FLASH_ATTENTION_TILING_DATA_DEF_H

class InputParamsRegbase {
public:
    int64_t bSize;
    int64_t n1Size;
    int64_t n2Size;
    int64_t gSize;
    int64_t s1Size;
    int64_t s2Size;
    int64_t dSize;
    float scaleValue;
    uint8_t layoutType;  // 1: BSH/BSND, 2: SBH, 3: BNSD
    uint8_t attenMaskCompressMode;  // ALL: 0, NONE: 1, ANY: 2, CAUSAL: 3, BAND: 4

    // PFA
    uint8_t isActualSeqLengthsNull;
    uint8_t isActualSeqLengthsKVNull;
    uint32_t actualSeqLengthsSize;
    uint32_t actualSeqLengthsKVSize;

    uint32_t headNumRatio;
    uint32_t blockSize;
    uint32_t blockTableDim2;
    uint32_t paBlockNumSum;
    uint32_t attenMaskS1Size;
    uint32_t attenMaskS2Size;

    uint8_t paLayoutType;

    int64_t get_bSize() const
    {
        return bSize;
    }

    void set_bSize(int64_t bSizeParam)
    {
        this->bSize = bSizeParam;
    }

    int64_t get_n1Size() const
    {
        return n1Size;
    }

    void set_n1Size(int64_t n1SizeParam)
    {
        this->n1Size = n1SizeParam;
    }

    int64_t get_n2Size() const
    {
        return n2Size;
    }

    void set_n2Size(int64_t n2SizeParam)
    {
        this->n2Size = n2SizeParam;
    }

    int64_t get_gSize() const
    {
        return gSize;
    }

    void set_gSize(int64_t gSizeParam)
    {
        this->gSize = gSizeParam;
    }

    int64_t get_s1Size() const
    {
        return s1Size;
    }

    void set_s1Size(int64_t s1SizeParam)
    {
        this->s1Size = s1SizeParam;
    }

    int64_t get_s2Size() const
    {
        return s2Size;
    }

    void set_s2Size(int64_t s2SizeParam)
    {
        this->s2Size = s2SizeParam;
    }

    int64_t get_dSize() const
    {
        return dSize;
    }

    void set_dSize(int64_t dSizeParam)
    {
        this->dSize = dSizeParam;
    }

    float get_scaleValue() const
    {
        return scaleValue;
    }

    void set_scaleValue(float scaleValueParam)
    {
        this->scaleValue = scaleValueParam;
    }

    uint8_t get_layoutType() const
    {
        return layoutType;
    }

    void set_layoutType(uint8_t layoutTypeParam)
    {
        this->layoutType = layoutTypeParam;
    }

    uint8_t get_attenMaskCompressMode() const
    {
        return attenMaskCompressMode;
    }

    void set_attenMaskCompressMode(uint8_t attenMaskCompressModeParam)
    {
        this->attenMaskCompressMode = attenMaskCompressModeParam;
    }

    uint8_t get_isActualSeqLengthsNull() const
    {
        return isActualSeqLengthsNull;
    }

    void set_isActualSeqLengthsNull(uint8_t isActualSeqLengthsNullParam)
    {
        this->isActualSeqLengthsNull = isActualSeqLengthsNullParam;
    }

    uint8_t get_isActualSeqLengthsKVNull() const
    {
        return isActualSeqLengthsKVNull;
    }

    void set_isActualSeqLengthsKVNull(uint8_t isActualSeqLengthsKVNullParam)
    {
        this->isActualSeqLengthsKVNull = isActualSeqLengthsKVNullParam;
    }

    uint32_t get_actualSeqLengthsSize() const
    {
        return actualSeqLengthsSize;
    }

    void set_actualSeqLengthsSize(uint32_t actualSeqLengthsSizeParam)
    {
        this->actualSeqLengthsSize = actualSeqLengthsSizeParam;
    }

    uint32_t get_actualSeqLengthsKVSize() const
    {
        return actualSeqLengthsKVSize;
    }

    void set_actualSeqLengthsKVSize(uint32_t actualSeqLengthsKVSizeParam)
    {
        this->actualSeqLengthsKVSize = actualSeqLengthsKVSizeParam;
    }

    uint32_t get_headNumRatio() const
    {
        return headNumRatio;
    }

    void set_headNumRatio(uint32_t headNumRatioParam)
    {
        this->headNumRatio = headNumRatioParam;
    }

    uint32_t get_blockSize() const
    {
        return blockSize;
    }

    void set_blockSize(uint32_t blockSizeParam)
    {
        this->blockSize = blockSizeParam;
    }

    uint32_t get_blockTableDim2() const
    {
        return blockTableDim2;
    }

    void set_blockTableDim2(uint32_t blockTableDim2Param)
    {
        this->blockTableDim2 = blockTableDim2Param;
    }

    uint32_t get_paBlockNumSum() const
    {
        return paBlockNumSum;
    }

    void set_paBlockNumSum(uint32_t paBlockNumSumParam)
    {
        this->paBlockNumSum = paBlockNumSumParam;
    }

    uint8_t get_paLayoutType() const
    {
        return paLayoutType;
    }

    void set_paLayoutType(uint8_t paLayoutTypeParam)
    {
        this->paLayoutType = paLayoutTypeParam;
    }

    uint32_t get_attenMaskS1Size() const
    {
        return attenMaskS1Size;
    }

    void set_attenMaskS1Size(uint32_t attenMaskS1SizeParam)
    {
        this->attenMaskS1Size = attenMaskS1SizeParam;
    }

    uint32_t get_attenMaskS2Size() const
    {
        return attenMaskS2Size;
    }

    void set_attenMaskS2Size(uint32_t attenMaskS2SizeParam)
    {
        this->attenMaskS2Size = attenMaskS2SizeParam;
    }
};

class MultiCoreParamsRegbase {
public:
    int32_t coreNum;
    int64_t totalSize;
    int64_t s1OuterSize;
    int64_t splitFactorSize;
    int64_t splitFactorTailSize;
    uint32_t bnStartIdx[48];
    int64_t sparseStartIdx[48];

    int32_t get_coreNum() const
    {
        return coreNum;
    }

    void set_coreNum(int32_t coreNumParam)
    {
        this->coreNum = coreNumParam;
    }

    int64_t get_totalSize() const
    {
        return totalSize;
    }

    void set_totalSize(int64_t totalSizeParam)
    {
        this->totalSize = totalSizeParam;
    }

    int64_t get_s1OuterSize() const
    {
        return s1OuterSize;
    }

    void set_s1OuterSize(int64_t s1OuterSizeParam)
    {
        this->s1OuterSize = s1OuterSizeParam;
    }

    int64_t get_splitFactorSize() const
    {
        return splitFactorSize;
    }

    void set_splitFactorSize(int64_t splitFactorSizeParam)
    {
        this->splitFactorSize = splitFactorSizeParam;
    }

    int64_t get_splitFactorTailSize() const
    {
        return splitFactorTailSize;
    }

    void set_splitFactorTailSize(int64_t splitFactorTailSizeParam)
    {
        this->splitFactorTailSize = splitFactorTailSizeParam;
    }

    uint32_t *get_bnStartIdxPtr()
    {
        return bnStartIdx;
    }

    int64_t *get_sparseStartIdxPtr()
    {
        return sparseStartIdx;
    }
};

class FATilingData {
public:
    InputParamsRegbase inputParamsRegbase;
    MultiCoreParamsRegbase multiCoreParamsRegbase;
};
#endif
