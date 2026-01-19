/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_TILE_COPY_L0C_TO_L1_HPP
#define CATLASS_GEMM_TILE_COPY_L0C_TO_L1_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "tla/tensor.hpp"
#include "copy_l0c_to_gm.hpp"

namespace Catlass::Gemm::Tile {

template <
    class ArchTag,
    class ElementSrc,
    class ElementDst,
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT
>
struct CopyL0CToL1QuantMode {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to l1 scale granularity, can not find the specialization.");
};

// CopyL0CToL1 cast fp32 to fp16
template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, half,
    ScaleGranularity::NO_QUANT
> {
    static constexpr auto VALUE = QuantMode_t::F322F16;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, half,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::F322F16;
};

// CopyL0CToL1 cast fp32 to bf16
template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, bfloat16_t,
    ScaleGranularity::NO_QUANT
> {
    static constexpr auto VALUE = QuantMode_t::F322BF16;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, bfloat16_t,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::F322BF16;
};

// CopyL0CToL1 cast float to uint8/int8
template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, uint8_t,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::QF322B8_PRE;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, uint8_t,
    ScaleGranularity::PER_CHANNEL
> {
    static constexpr auto VALUE = QuantMode_t::VQF322B8_PRE;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, int8_t,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::QF322B8_PRE;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    float, int8_t,
    ScaleGranularity::PER_CHANNEL
> {
    static constexpr auto VALUE = QuantMode_t::VQF322B8_PRE;
};

// CopyL0CToL1 cast int32_t to fp16
template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, half,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::DEQF16;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, half,
    ScaleGranularity::PER_CHANNEL
> {
    static constexpr auto VALUE = QuantMode_t::VDEQF16;
};

// CopyL0CToL1 cast int32 to uint8/int8
template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, uint8_t,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::REQ8;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, uint8_t,
    ScaleGranularity::PER_CHANNEL
> {
    static constexpr auto VALUE = QuantMode_t::VREQ8;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, int8_t,
    ScaleGranularity::PER_TENSOR
> {
    static constexpr auto VALUE = QuantMode_t::REQ8;
};

template <>
struct CopyL0CToL1QuantMode<
    Catlass::Arch::AtlasA2,
    int32_t, int8_t,
    ScaleGranularity::PER_CHANNEL
> {
    static constexpr auto VALUE = QuantMode_t::VREQ8;
};

template <
    class ArchTag,
    class SrcType,
    class DstType,
    ScaleGranularity ScaleGranu = ScaleGranularity::NO_QUANT,
    bool ReluEnable = false,
    class TemplateEnable = void
>
struct CopyL0CToL1 {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to l1, can not find the specialization.");
};

template <
    class ElementSrc_,
    class LayoutSrc_,
    AscendC::TPosition PositionSrc_,
    class ElementDst_,
    AscendC::TPosition PositionDst_,
    bool ReluEnable_
>
struct CopyL0CToL1<Catlass::Arch::AtlasA2,
                   Gemm::GemmType<ElementSrc_, LayoutSrc_, PositionSrc_>,
                   Gemm::GemmType<ElementDst_, layout::zN, PositionDst_>,
                   ScaleGranularity::NO_QUANT,
                   ReluEnable_>
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementDst = ElementDst_;
    using ElementSrc = ElementSrc_;
    using LayoutSrc = LayoutSrc_;
    using LayoutDst = layout::zN;
    static constexpr auto scaleGranu = ScaleGranularity::NO_QUANT;
    static constexpr auto quantPre = CopyL0CToL1QuantMode<ArchTag, ElementSrc, ElementDst, scaleGranu>::VALUE;
    static constexpr auto reluEn = ReluEnable_;

    static_assert(PositionSrc_ == AscendC::TPosition::CO1 &&
                  (PositionDst_ == AscendC::TPosition::A1 || PositionDst_ == AscendC::TPosition::B1),
        "The input parameters do not match. PositionSrc must be CO1, while PositionDst must be A1 or B1");

    static_assert(std::is_same_v<LayoutSrc, layout::zN>,
        "The input parameters do not match. LayoutSrc must be zN");

    struct Params {};
    Params params;

    CATLASS_DEVICE
    CopyL0CToL1() = default;

    CATLASS_DEVICE
    CopyL0CToL1(Params const &params_) : params(params_) {};

    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<ElementDst> const &dst, AscendC::LocalTensor<ElementSrc> const &src,
        LayoutDst const &dstLayout, LayoutSrc const &srcLayout, uint8_t unitFlag = 0)
    {
        AscendC::FixpipeParamsV220 intriParams;

        // Fixpipe layout information
        intriParams.nSize = dstLayout.shape(2) * dstLayout.shape(3);
        intriParams.mSize = dstLayout.shape(0) * dstLayout.shape(1);
        intriParams.srcStride = srcLayout.stride(3) / srcLayout.shape(2);
        intriParams.dstStride = dstLayout.stride(3) / (BYTE_PER_C0 / sizeof(ElementDst));

        // Fixpipe auxiliary arguments
        intriParams.quantPre = quantPre;
        intriParams.reluEn = reluEn;
        intriParams.unitFlag = unitFlag;

        // Call AscendC Fixpipe
        AscendC::Fixpipe<ElementDst, ElementSrc, AscendC::CFG_NZ>(dst, src, intriParams);
    }
};


template <
    class ElementSrc_,
    class LayoutSrc_,
    AscendC::TPosition PositionSrc_,
    class ElementDst_,
    AscendC::TPosition PositionDst_,
    bool ReluEnable_
>
struct CopyL0CToL1<Catlass::Arch::AtlasA2,
                   Gemm::GemmType<ElementSrc_, LayoutSrc_, PositionSrc_>,
                   Gemm::GemmType<ElementDst_, layout::zN, PositionDst_>,
                   ScaleGranularity::PER_TENSOR,
                   ReluEnable_>
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementDst = ElementDst_;
    using ElementSrc = ElementSrc_;
    using LayoutSrc = LayoutSrc_;
    using LayoutDst = layout::zN;
    static constexpr auto scaleGranu = ScaleGranularity::PER_TENSOR;
    static constexpr auto quantPre = CopyL0CToL1QuantMode<ArchTag, ElementSrc, ElementDst, scaleGranu>::VALUE;
    static constexpr auto reluEn = ReluEnable_;

    static_assert(PositionSrc_ == AscendC::TPosition::CO1 &&
                  (PositionDst_ == AscendC::TPosition::A1 || PositionDst_ == AscendC::TPosition::B1),
        "The input parameters do not match. PositionSrc must be CO1, while PositionDst must be A1 or B1");

    static_assert(std::is_same_v<LayoutSrc, layout::zN>,
        "The input parameters do not match. LayoutSrc must be zN");

    struct Params {
        float scale = 1.0f;

        CATLASS_HOST_DEVICE
        Params() = default;

        CATLASS_HOST_DEVICE
        Params(float scalar)
        {
            scale = scalar;
        }
    };
    Params params;

    CATLASS_DEVICE
    CopyL0CToL1() = default;

    CATLASS_DEVICE
    CopyL0CToL1(Params const &params_) : params(params_) {};

    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<ElementDst> const &dst, AscendC::LocalTensor<ElementSrc> const &src,
        LayoutDst const &dstLayout, LayoutSrc const &srcLayout, uint8_t unitFlag = 0)
    {
        AscendC::FixpipeParamsV220 intriParams;

        // Fixpipe layout information
        intriParams.nSize = dstLayout.shape(2) * dstLayout.shape(3);
        intriParams.mSize = dstLayout.shape(0) * dstLayout.shape(1);
        intriParams.srcStride = srcLayout.stride(3) / srcLayout.shape(2);
        intriParams.dstStride = dstLayout.stride(3) / (BYTE_PER_C0 / sizeof(ElementDst));

        // Fixpipe auxiliary arguments
        intriParams.quantPre = quantPre;
        intriParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&params.scale));
        intriParams.reluEn = reluEn;
        intriParams.unitFlag = unitFlag;

        // Call AscendC Fixpipe
        AscendC::Fixpipe<ElementDst, ElementSrc, AscendC::CFG_NZ>(dst, src, intriParams);
    }
    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<ElementDst> const &dst, AscendC::LocalTensor<ElementSrc> const &src, float scale,
        LayoutDst const &dstLayout, LayoutSrc const &srcLayout, uint8_t unitFlag = 0)
    {
        params.scale = scale;
        operator()(dst, src, dstLayout, srcLayout, unitFlag);
    }
};

template <
    class ElementSrc_,
    class LayoutSrc_,
    AscendC::TPosition PositionSrc_,
    class ElementDst_,
    AscendC::TPosition PositionDst_,
    bool ReluEnable_
>
struct CopyL0CToL1<Catlass::Arch::AtlasA2,
                   Gemm::GemmType<ElementSrc_, LayoutSrc_, PositionSrc_>,
                   Gemm::GemmType<ElementDst_, layout::zN, PositionDst_>,
                   ScaleGranularity::PER_CHANNEL,
                   ReluEnable_>
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementDst = ElementDst_;
    using ElementSrc = ElementSrc_;
    using LayoutSrc = LayoutSrc_;
    using LayoutDst = layout::zN;
    static constexpr auto scaleGranu = ScaleGranularity::PER_CHANNEL;
    static constexpr auto quantPre = CopyL0CToL1QuantMode<ArchTag, ElementSrc, ElementDst, scaleGranu>::VALUE;
    static constexpr auto reluEn = ReluEnable_;

    static_assert(PositionSrc_ == AscendC::TPosition::CO1 &&
                  (PositionDst_ == AscendC::TPosition::A1 || PositionDst_ == AscendC::TPosition::B1),
        "The input parameters do not match. PositionSrc must be CO1, while PositionDst must be A1 or B1");

    static_assert(std::is_same_v<LayoutSrc, layout::zN>,
        "The input parameters do not match. LayoutSrc must be zN");

    struct Params {};
    Params params;

    CATLASS_DEVICE
    CopyL0CToL1() = default;

    CATLASS_DEVICE
    CopyL0CToL1(Params const &params_) : params(params_) {};
	
    CATLASS_DEVICE
    void operator()(AscendC::LocalTensor<ElementDst> const &dst, AscendC::LocalTensor<ElementSrc> const &src, AscendC::LocalTensor<uint64_t> const &scale,
        LayoutDst const &dstLayout, LayoutSrc const &srcLayout, uint8_t unitFlag = 0)
    {
        AscendC::FixpipeParamsV220 intriParams;

        // Fixpipe layout information
        intriParams.nSize = dstLayout.shape(2) * dstLayout.shape(3);
        intriParams.mSize = dstLayout.shape(0) * dstLayout.shape(1);
        intriParams.srcStride = srcLayout.stride(3) / srcLayout.shape(2);
        intriParams.dstStride = dstLayout.stride(3) / (BYTE_PER_C0 / sizeof(ElementDst));

        // Fixpipe auxiliary arguments
        intriParams.quantPre = quantPre;
        intriParams.reluEn = reluEn;
        intriParams.unitFlag = unitFlag;

        // Call AscendC Fixpipe
        AscendC::SetFixPipeConfig<uint64_t, false>(scale, false);
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::Fixpipe<ElementDst, ElementSrc, AscendC::CFG_NZ>(dst, src, intriParams);
    }    
};

///////////////////////////////////////////CopyL0CToL1Tla/////////////////////////////////////////////////
template <
    class ArchTag,
    class TensorSrc,
    class TensorDst,
    ScaleGranularity DEQUANT_GRANULARITY = ScaleGranularity::NO_QUANT,
    bool ReluEnable = false,
    class TemplateEnable = void
>
struct CopyL0CToL1Tla {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported copy l0c to l1, can not find the specialization.");
};


template <
    class ElementSrc_,
    class LayoutSrc_,
    AscendC::TPosition PositionSrc_,
    class CoordSrc_,
    class ElementDst_,
    // class LayoutDst_,
    AscendC::TPosition PositionDst_,
    class CoordDst_,
    bool ReluEnable_
>
struct CopyL0CToL1Tla<Catlass::Arch::AtlasA2,
                   tla::Tensor<AscendC::GlobalTensor<ElementSrc_>, LayoutSrc_, CoordSrc_, PositionSrc_>,
                   tla::Tensor<AscendC::GlobalTensor<ElementDst_>, layout::zN, CoordDst_, PositionDst_>,
                   ScaleGranularity::NO_QUANT,
                   ReluEnable_>
{
    using ArchTag = Catlass::Arch::AtlasA2;
    using ElementDst = ElementDst_;
    using ElementSrc = ElementSrc_;
    static constexpr auto quantPre = CopyL0CToL1QuantMode<ArchTag, ElementSrc_, ElementDst_,
        ScaleGranularity::NO_QUANT>::VALUE;
    static constexpr auto reluEn = ReluEnable_;

    static_assert(PositionSrc_ == AscendC::TPosition::CO1 &&
                  (PositionDst_ == AscendC::TPosition::A1 || PositionDst_ == AscendC::TPosition::B1),
        "The input parameters do not match. PositionSrc must be CO1, while PositionDst must be A1 or B1");

    static_assert(std::is_same_v<LayoutSrc_, layout::zN>,
        "The input parameters do not match. LayoutSrc must be zN");

    struct Params {};

    template <class TensorDst, class TensorSrc>
    CATLASS_DEVICE
    void operator()(TensorDst const &dstTensor, TensorSrc const &srcTensor, uint8_t unitFlag = 0)
    {
        AscendC::FixpipeParamsV220 intriParams;

        // Fixpipe layout information
        intriParams.nSize = tla::get<1, 0>(dstTensor.shape()) * tla::get<1, 1>(dstTensor.shape());
        intriParams.mSize = tla::get<0, 0>(dstTensor.shape()) * tla::get<0, 1>(dstTensor.shape());
        intriParams.srcStride = tla::get<1, 1>(srcTensor.stride()) / tla::get<1, 0>(srcTensor.shape());
        intriParams.dstStride = tla::get<1, 1>(dstTensor.stride()) / (BYTE_PER_C0 / sizeof(ElementDst));

        // Fixpipe auxiliary arguments
        intriParams.quantPre = quantPre;
        intriParams.reluEn = reluEn;
        intriParams.unitFlag = unitFlag;

        if constexpr (std::is_same_v<ElementSrc, float> && std::is_same_v<ElementDst, float>) {
            intriParams.isChannelSplit = true;
        }

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());

        // Call AscendC Fixpipe
        AscendC::Fixpipe<ElementDst, ElementSrc, AscendC::CFG_NZ>(
            dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], intriParams);
    }
};


}  // namespace Catlass::Gemm::Tile

#endif // CATLASS_GEMM_TILE_COPY_L0C_TO_L1_HPP