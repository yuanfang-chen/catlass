/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

template <
    class L1TileShape_,
    class ElementP_,
    class ElementS_,
    class ElementMask_,
    class TileCopy_,
    bool ATTENTION_MASK_FLAG_
>
class BlockEpilogue <
    EpilogueAtlasA5FASoftmax<ATTENTION_MASK_FLAG_>,
    L1TileShape_,
    ElementP_,
    ElementS_,
    ElementMask_,
    TileCopy_
> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA5FASoftmax<ATTENTION_MASK_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using ElementP = ElementP_;
    using ElementS = ElementS_;
    using ElementMask = ElementMask_;
    using TileCopy = TileCopy_;
    using LayoutTagMask = typename TileCopy::LayoutTagMask;
    using LayoutTagP = typename TileCopy::LayoutTagP;
    using LayoutTagL1P = typename TileCopy::LayoutTagL1P;
    using CopyGmToUbMask = typename TileCopy::CopyGmToUbMask;
    using CopyUbToL1P = typename TileCopy::CopyUbToL1P;

    static constexpr uint32_t S1_BASE_SIZE = tla::get<0>(L1TileShape{});
    static constexpr uint32_t S2_BASE_SIZE = tla::get<1>(L1TileShape{});
    static constexpr bool ATTENTION_MASK_FLAG = ATTENTION_MASK_FLAG_;
    static constexpr int32_t HALF_S1_BASE_SIZE = S1_BASE_SIZE >> 1;
    static constexpr int32_t HALF_VEC_SIZE = HALF_S1_BASE_SIZE * sizeof(ElementS);
    static constexpr int32_t HALF_MASK_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementMask);
    static constexpr int32_t HALF_SCM_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementP);

    CATLASS_DEVICE
    void Init(Arch::Resource<ArchTag>& resource, ElementS scaleValue_, uint32_t& ubBufAddrStart)
    {
        scaleValue = scaleValue_;
        expSumUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        nowMaxUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        for(uint32_t i = 0; i < TASK_NUM2; i++){
            vf1OutUbList[i] = resource.ubBuf.template GetBufferByByte<ElementP>(ubBufAddrStart);
            ubBufAddrStart += HALF_SCM_BLOCK_SIZE;
            if constexpr (ATTENTION_MASK_FLAG){
                attenMaskUbList[i] = resource.ubBuf.template GetBufferByByte<ElementMask>(ubBufAddrStart);
                ubBufAddrStart += HALF_MASK_BLOCK_SIZE;
            }
        }
    }

    template<class TensorDst, class TensorSrc, class TensorMask>
    CATLASS_DEVICE void operator()(
        TensorDst &vf1OutL1,
        AscendC::LocalTensor<ElementS>&sumUb,
        AscendC::LocalTensor<ElementS>&lastMaxUb,
        AscendC::LocalTensor<ElementS>&expMaxUb,
        TensorSrc &bmm1Res, 
        TensorMask attenMaskGm,
        bool isUpdate,
        int8_t taskIdMod2,
        uint64_t qkReady,
        uint64_t pReady
    )
    {     
        uint32_t m = tla::get<0>(bmm1Res.shape());
        uint32_t n = tla::get<1>(bmm1Res.shape());
        auto vf1UbLayout = tla::MakeLayout<ElementP, LayoutTagP>(m, S2_BASE_SIZE);
        auto vf1OutUb = tla::MakeTensor(
            vf1OutUbList[taskIdMod2],
            vf1UbLayout,
            Arch::PositionUB{}
        );

        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementS));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;
        uint32_t nPadding = (tailN + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;

        __ubuf__ ElementP * outputAddr = (__ubuf__ ElementP*)vf1OutUb.data().GetPhyAddr(); 
        __ubuf__ ElementS * inputAddr = (__ubuf__ ElementS*)bmm1Res.data().GetPhyAddr();      
        __ubuf__ ElementMask* maskUbAddr;
        __ubuf__ ElementS * lastMaxUbAddr;
        __ubuf__ ElementS * nowMaxUbAddr;
        __ubuf__ ElementS * expSumUbAddr; 
        if constexpr (ATTENTION_MASK_FLAG){
            auto layoutUb = tla::MakeLayout(
                tla::MakeShape(m, n),
                tla::MakeStride(n, tla::Int<1>{})
            );
            auto attenMaskUb = tla::MakeTensor(
                attenMaskUbList[taskIdMod2],
                layoutUb, 
                Arch::PositionUB{}
            );
            copyGm2UbMask(attenMaskUb, attenMaskGm);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            maskUbAddr = (__ubuf__ ElementMask*)attenMaskUb.data().GetPhyAddr();
        }

        if(isUpdate){
            lastMaxUbAddr = (__ubuf__ ElementS*)lastMaxUb.GetPhyAddr();
            nowMaxUbAddr = (__ubuf__ ElementS*)nowMaxUb.GetPhyAddr();
            expSumUbAddr = (__ubuf__ ElementS*)expSumUb.GetPhyAddr();
        }else {
            nowMaxUbAddr = (__ubuf__ ElementS*)lastMaxUb.GetPhyAddr();
            expSumUbAddr = (__ubuf__ ElementS*)sumUb.GetPhyAddr();
        }
        
        ComputeMaskandScale<ElementS, S2_BASE_SIZE, ATTENTION_MASK_FLAG>(
            inputAddr, maskUbAddr, nowMaxUbAddr, m, nLoops, tailN, nPadding, scaleValue);

        if (isUpdate){
            UpdateMax<ElementS>(nowMaxUbAddr, lastMaxUbAddr, mLoops, tailM);  
        }

        if constexpr (AscendC::IsSameType<ElementP, float>::value){
            ComputeExpSubSum32<ElementP, ElementS, S2_BASE_SIZE>(outputAddr, inputAddr, nowMaxUbAddr, expSumUbAddr, m, nLoops + 1);
        }else {
            constexpr int16_t unrollVlSize = vlSize << 1;
            nLoops = AscendC::CeilDivision(n, unrollVlSize);
            tailN = n % unrollVlSize; 
            int16_t nTailLoop = nLoops;
            if(tailN <= vlSize && tailN > 0){
                nLoops = nLoops - 1;
            }
            ComputeExpSubSum16<ElementP, ElementS, S2_BASE_SIZE>(outputAddr, inputAddr, nowMaxUbAddr, expSumUbAddr, m, nLoops, nTailLoop);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(qkReady);

        if (likely(m!=0)){
            CopyUb2L1P(vf1OutL1, vf1OutUb);
        }
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(pReady); 

        if (isUpdate){
            __ubuf__ ElementS * sumUbAddr = (__ubuf__ ElementS*)sumUb.GetPhyAddr();
            __ubuf__ ElementS * expMaxUbAddr = (__ubuf__ ElementS*)expMaxUb.GetPhyAddr();
            UpdateExpSumAndExpMax<ElementS>(sumUbAddr, expMaxUbAddr, lastMaxUbAddr, expSumUbAddr, nowMaxUbAddr, mLoops, tailM);
        }
    }

private:
    static constexpr uint32_t TASK_NUM2 = 2;
    static constexpr int32_t SYNC_MODE = 4; 
    static constexpr int64_t BLOCK_BYTES = 32; 
    static constexpr uint32_t REPEAT_STRIDE = 1;
    static constexpr float MIN_VALUE = -1000000;
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    static constexpr uint32_t DOUBLE_FLOAT_REP_SIZE = 128;

    ElementS scaleValue;
    AscendC::LocalTensor<uint8_t> attenMaskUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementP> vf1OutUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementS> expSumUb;
    AscendC::LocalTensor<ElementS> nowMaxUb;
    CopyUbToL1P copyUb2L1P;
    CopyGmToUbMask copyGm2UbMask;
    
    template <typename ElementS, uint16_t S2BaseSize, bool HasAtten = false>
    __simd_vf__ inline void ComputeMaskandScale(__ubuf__ ElementS* srcUb, __ubuf__ uint8_t* maskUb, __ubuf__ ElementS* newMaxUb, 
        uint16_t m, uint16_t nLoops, uint32_t tailN, uint32_t nPadding, ElementS dScale)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_min;
        RegTensor<float> vreg_input_x;
        RegTensor<float> vreg_input_max;
        RegTensor<float> vreg_in_max;
        RegTensor<float> vreg_output_max;
        UnalignReg ureg_max;
        MaskReg preg_compare;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_n = UpdateMask<uint32_t>(tailN);

        Duplicate(vreg_min, MIN_VALUE); 
        for (uint16_t i = 0; i < m; ++i) {
            Duplicate(vreg_input_max, MIN_VALUE);
            for(uint16_t j = 0; j < nLoops; ++j){
                DataCopy(vreg_input_x, srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                Muls(vreg_input_x, vreg_input_x, dScale, preg_all);
                if constexpr (HasAtten) {
                    DataCopy<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(
                        preg_compare, (__ubuf__ uint32_t *&)maskUb, FLOAT_REP_SIZE);
                    Select(vreg_input_x, vreg_min, vreg_input_x, preg_compare);
                }
                DataCopy<ElementS, StoreDist::DIST_NORM_B32>(
                    srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE, vreg_input_x, preg_all);
                Max(vreg_input_max, vreg_input_max, vreg_input_x, preg_all);
            }    
            DataCopy(vreg_input_x, srcUb + i * S2BaseSize + nLoops * FLOAT_REP_SIZE);
            Muls(vreg_input_x, vreg_input_x, dScale, preg_all);
            if constexpr (HasAtten) {
                DataCopy<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(
                    preg_compare, (__ubuf__ uint32_t *&)maskUb, nPadding);
                Select(vreg_input_x, vreg_min, vreg_input_x, preg_compare);
            }
            Select(vreg_input_x, vreg_input_x, vreg_min, preg_tail_n);
            DataCopy<ElementS, StoreDist::DIST_NORM_B32>(
                srcUb + i * S2BaseSize + nLoops * FLOAT_REP_SIZE, vreg_input_x, preg_all);
            Max(vreg_input_max, vreg_input_max, vreg_input_x, preg_all);
            
            ReduceMax(vreg_in_max, vreg_input_max, preg_all);
            DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, vreg_in_max, ureg_max, 1);
        }
        vstas(ureg_max, newMaxUb, 0, POST_UPDATE);
    }

    template <typename ElementS>
    __simd_vf__ inline void UpdateMax(__ubuf__ ElementS* nowMaxUb, __ubuf__ ElementS* lastMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_now_max;
        RegTensor<float> vreg_last_max;
        RegTensor<float> vreg_output_max;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_m = UpdateMask<float>(tailM);
        for(uint16_t i = 0; i < mLoops; ++i){
            DataCopy(vreg_last_max, lastMaxUb + i * FLOAT_REP_SIZE);
            DataCopy(vreg_now_max, nowMaxUb  + i * FLOAT_REP_SIZE);
            Max(vreg_output_max, vreg_now_max, vreg_last_max, preg_all);
            DataCopy<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb + i * FLOAT_REP_SIZE, vreg_output_max, preg_all);
        }
        DataCopy(vreg_last_max, lastMaxUb + mLoops * FLOAT_REP_SIZE);
        DataCopy(vreg_now_max, nowMaxUb  + mLoops * FLOAT_REP_SIZE);
        Max(vreg_output_max, vreg_now_max, vreg_last_max, preg_tail_m);
        DataCopy<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb + mLoops * FLOAT_REP_SIZE, vreg_output_max, preg_tail_m);
    }

    template <typename ElementP, typename ElementS, uint16_t S2BaseSize>
    __simd_vf__ inline void ComputeExpSubSum32(__ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* expSumUb, uint16_t m, uint16_t nLoops)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_input_x;
        RegTensor<float> vreg_input_x_unroll;
        RegTensor<float> vreg_exp;
        RegTensor<float> vreg_exp_sum;
        RegTensor<float> vreg_max;
        UnalignReg ureg_exp_sum;
        uint32_t blockStride = m;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<ElementS, LoadDist::DIST_BRC_B32>(vreg_max, nowMaxUb + i);
            Duplicate(vreg_exp_sum, 0);
            for (uint16_t j = 0; j < nLoops; ++j){
                DataCopy(vreg_input_x, srcUb + srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                FusedExpSub(vreg_exp, vreg_input_x, vreg_max, preg_all);
                Add(vreg_exp_sum, vreg_exp_sum, vreg_exp, preg_all);
                DataCopy<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                        expUb, vreg_exp, blockStride, REPEAT_STRIDE, preg_all); 
            }
            ReduceSum(vreg_exp_sum, vreg_exp_sum, preg_all);
            DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, vreg_exp_sum, ureg_exp_sum, 1);
        }
        vstas(ureg_exp_sum, expSumUb, 0, POST_UPDATE);
    }


    template <typename ElementP, typename ElementS, uint16_t S2BaseSize>
    __simd_vf__ inline void ComputeExpSubSum16(__ubuf__ ElementP* expUb, __ubuf__ ElementS* srcUb, __ubuf__ ElementS* nowMaxUb,
        __ubuf__ ElementS* expSumUb, uint16_t m, uint16_t nLoops, uint16_t nTailLoop)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<float> vreg_input_x;
        RegTensor<float> vreg_input_x_unroll;
        RegTensor<float> vreg_exp;
        RegTensor<float> vreg_exp_even;
        RegTensor<float> vreg_exp_odd;
        RegTensor<float> vreg_exp_sum;
        RegTensor<float> vreg_exp_tmp_sum;
        RegTensor<float> vreg_max;

        RegTensor<ElementP> vreg_exp_even_16;
        RegTensor<ElementP> vreg_exp_odd_16;
        RegTensor<ElementP> vreg_exp_16;

        UnalignReg ureg_exp_sum;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_all_16 = CreateMask<uint16_t, MaskPattern::ALL>();
        uint32_t blockStride = m;
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<ElementS, LoadDist::DIST_BRC_B32>(vreg_max, nowMaxUb + i);
            Duplicate(vreg_exp_sum, 0);
            for (uint16_t j = 0; j < nLoops; ++j){
                DataCopy<ElementS, LoadDist::DIST_DINTLV_B32>(vreg_input_x, vreg_input_x_unroll, srcUb + i * S2BaseSize + j * DOUBLE_FLOAT_REP_SIZE);
                FusedExpSub(vreg_exp_even, vreg_input_x, vreg_max, preg_all);
                FusedExpSub(vreg_exp_odd, vreg_input_x_unroll, vreg_max, preg_all);
                Add(vreg_exp, vreg_exp_even, vreg_exp_odd, preg_all);
                Add(vreg_exp_sum, vreg_exp_sum, vreg_exp, preg_all);
                Cast<ElementP, ElementS, castTraitZero>(vreg_exp_even_16, vreg_exp_even, preg_all);
                Cast<ElementP, ElementS, castTraitOne>(vreg_exp_odd_16, vreg_exp_odd, preg_all);
                Or((RegTensor<uint16_t>&)vreg_exp_16, (RegTensor<uint16_t>&)vreg_exp_even_16, 
                    (RegTensor<uint16_t>&)vreg_exp_odd_16, preg_all_16);
                DataCopy<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                        expUb, vreg_exp_16, blockStride, REPEAT_STRIDE, preg_all_16); 
            }
            for (uint16_t j = nLoops; j < nTailLoop; ++j){
                DataCopy(vreg_input_x, srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                FusedExpSub(vreg_exp, vreg_input_x, vreg_max, preg_all);
                Add(vreg_exp_sum, vreg_exp_sum, vreg_exp, preg_all);
                Cast<ElementP, ElementS, castTraitZero>(vreg_exp_16, vreg_exp, preg_all);
                DeInterleave(vreg_exp_even_16, vreg_exp_odd_16, vreg_exp_16, vreg_exp_16);
                DataCopy<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    expUb, vreg_exp_even_16, blockStride, REPEAT_STRIDE, preg_all_16);
            }
            ReduceSum(vreg_exp_sum, vreg_exp_sum, preg_all);
            DataCopyUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, vreg_exp_sum, ureg_exp_sum, 1);
        }
        vstas(ureg_exp_sum, expSumUb, 0, POST_UPDATE);
    }

    template <typename ElementS>
    __simd_vf__ inline void UpdateExpSumAndExpMax(__ubuf__ ElementS* sumUb, __ubuf__ ElementS* expMaxUb, __ubuf__ ElementS* maxUb, 
        __ubuf__ ElementS* expSumUb, __ubuf__ ElementS* nowMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_now_max;
        RegTensor<float> vreg_last_max;
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_last_exp_sum;
        RegTensor<float> vreg_exp_sum_brc;
        RegTensor<float> vreg_exp_sum_update;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_m = UpdateMask<float>(tailM);
        for(int16_t i = 0; i < mLoops; ++i){
            DataCopy(vreg_last_max, maxUb + i * FLOAT_REP_SIZE);
            DataCopy(vreg_now_max, nowMaxUb + i * FLOAT_REP_SIZE);
            FusedExpSub(vreg_exp_max, vreg_last_max, vreg_now_max, preg_all);
            DataCopy<ElementS, StoreDist::DIST_NORM_B32>(expMaxUb + i * FLOAT_REP_SIZE, vreg_exp_max, preg_all);
            DataCopy<ElementS, StoreDist::DIST_NORM_B32>(maxUb + i * FLOAT_REP_SIZE, vreg_now_max, preg_all);
        
            DataCopy(vreg_last_exp_sum, sumUb + i * FLOAT_REP_SIZE);
            DataCopy(vreg_exp_sum_brc, expSumUb + i * FLOAT_REP_SIZE);
            Mul(vreg_exp_sum_update, vreg_exp_max, vreg_last_exp_sum, preg_all);
            Add(vreg_exp_sum_update, vreg_exp_sum_update, vreg_exp_sum_brc, preg_all);
            DataCopy<ElementS, StoreDist::DIST_NORM_B32>(sumUb + i * FLOAT_REP_SIZE, vreg_exp_sum_update, preg_all);
        }
        DataCopy(vreg_last_max, maxUb + mLoops * FLOAT_REP_SIZE);
        DataCopy(vreg_now_max, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        FusedExpSub(vreg_exp_max, vreg_last_max, vreg_now_max, preg_tail_m);
        DataCopy<ElementS, StoreDist::DIST_NORM_B32>(expMaxUb + mLoops * FLOAT_REP_SIZE, vreg_exp_max, preg_tail_m);
        DataCopy<ElementS, StoreDist::DIST_NORM_B32>(maxUb + mLoops * FLOAT_REP_SIZE, vreg_now_max, preg_tail_m);

        DataCopy(vreg_last_exp_sum, sumUb + mLoops * FLOAT_REP_SIZE);
        DataCopy(vreg_exp_sum_brc, expSumUb + mLoops * FLOAT_REP_SIZE);
        Mul(vreg_exp_sum_update, vreg_exp_max, vreg_last_exp_sum, preg_tail_m);
        Add(vreg_exp_sum_update, vreg_exp_sum_update, vreg_exp_sum_brc, preg_tail_m);
        DataCopy<ElementS, StoreDist::DIST_NORM_B32>(sumUb + mLoops * FLOAT_REP_SIZE, vreg_exp_sum_update, preg_tail_m);
    }
};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5