/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_SUCCBLOCK_COMMON_HPP
#define CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_SUCCBLOCK_COMMON_HPP

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "catlass/gemm/tile/copy_l0c_to_l1.hpp"

using namespace Catlass;

namespace Catlass::Gemm {
// Block Mmad Policies
template <bool ENABLE_UNIT_FLAG_ = false, bool ENABLE_SHUFFLE_K_ = false, bool IsBc = false, bool ENABLE_PER_CHANNEL_SCALE_ = false>
struct MmadAtlasA2SuccMatmul : public MmadAtlasA2 {
    static constexpr uint32_t STAGES = 2;
    static constexpr bool ENABLE_UNIT_FLAG = ENABLE_UNIT_FLAG_;
    static constexpr bool ENABLE_SHUFFLE_K = ENABLE_SHUFFLE_K_;
    static constexpr bool IsBc_ = IsBc;
};
}  // namespace Catlass::Gemm



namespace Catlass::Gemm::Block {

template <
    class DispatchPolicy,
    class AType,
    class BType,
    class CType,
    class BiasType,
    class OType
>
struct BlockSuccMmad {
    static_assert(DEPENDENT_FALSE<DispatchPolicy>, "BlockSuccMmad is not implemented for this DispatchPolicy");
};

}

namespace Catlass::Gemm::Block {

template<class ElementMm0OutInL0C, class ElementC>
struct Mm0OutElementDeduction {
    static_assert(DEPENDENT_FALSE<ElementMm0OutInL0C>, "Unsupported mm0 out element deduction, can not find the specialization.");
};

template<>
struct Mm0OutElementDeduction<int32_t, int8_t> {
    using ElementMm0Out = int8_t;
};

template<>
struct Mm0OutElementDeduction<float, half> {
    using ElementMm0Out = half;
};

template<>
struct Mm0OutElementDeduction<float, bfloat16_t> {
    using ElementMm0Out = bfloat16_t;
};

}

#endif  // CATLASS_GEMM_BLOCK_MMAD_SUCCESSIVE_MATMUL_SUCCBLOCK_COMMON_HPP
