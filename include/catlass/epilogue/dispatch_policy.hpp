/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_DISPATCH_POLICY_HPP
#define CATLASS_EPILOGUE_DISPATCH_POLICY_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"

namespace Catlass::Epilogue {

// For 910B, an element wise epilogue of the form D = C + X, where X is an additional source
struct Epilogue910BElemWiseOneSource {
    using ArchTag = Arch::Ascend910B;
    // Number of operands. Including C, X, and D 3 operands
    static constexpr uint32_t OPERANDS_NUM = 3;
};

struct Epilogue910BElemWiseNoSource {
    using ArchTag = Arch::Ascend910B;
    // Number of operands. Including C, D 2 operands
    static constexpr uint32_t OPERANDS_NUM = 2;
};

// For 910B, FA Softmax
struct Epilogue910BFASoftmax {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, FA RescaleO
struct Epilogue910BFARescaleO {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, MLA Softmax
struct Epilogue910BMLASoftmax {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, FA Infer online Softmax no mask
struct Epilogue910BOnlineSoftmax {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, FA Infer RescaleO no split row
struct Epilogue910BRescaleO {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, MLA RescaleO
struct Epilogue910BMLARescaleO {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, MLA FD RescaleO
template <uint32_t COMPUTE_ELE_NUM_>
struct Epilogue910BMLAFDRescaleO {
    using ArchTag = Arch::Ascend910B;
    static constexpr uint32_t KV_SPLIT_MAX = 64;
    static constexpr uint32_t HEADS_PROCESS_MAX = 16;
    static constexpr uint32_t COMPUTE_ELE_NUM = COMPUTE_ELE_NUM_;
};

// For 910B, MLA TP1 Softmax
struct Epilogue910BMLATP1Softmax {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, MLA TP1 RescaleO
struct Epilogue910BMLATP1RescaleO {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, per token dequant
template <uint32_t UB_STAGES_>
struct Epilogue910BPerTokenDequant {
    using ArchTag = Arch::Ascend910B;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};

// For AtlasA2, per token dequant tla version
template <uint32_t UB_STAGES_>
struct EpilogueAtlasA2PerTokenDequantTla {
    using ArchTag = Arch::AtlasA2;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
};


// For 910B, W4A4 epilogue process
struct Epilogue910BW4A4PerTokenPerChannelDequant {
    using ArchTag = Arch::Ascend910B;
};
////////////////////////////
/// new add
// For 910B, GEMM
struct Epilogue910BGemm {
    using ArchTag = Arch::Ascend910B;
};

// For 910B, GEMV
struct Epilogue910BGemv {
    using ArchTag = Arch::Ascend910B;
};
///////////////////////////
}  // namespace Catlass::Epilogue

#endif  // CATLASS_EPILOGUE_DISPATCH_POLICY_HPP
