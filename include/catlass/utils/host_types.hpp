/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CATLASS_UTILS_HOST_TYPES_HPP
#define CATLASS_UTILS_HOST_TYPES_HPP

#include <type_traits>

#include "catlass/utils/bfloat16_t.hpp"
#include "catlass/utils/half.hpp"

template <typename T>
struct host_type {
    using type = T;
};

#if defined(__CCE__)
template <>
struct host_type<Catlass::utils::half> {
    using type = Catlass::utils::half;
};
template <>
struct host_type<Catlass::utils::bfloat16_t> {
    using type = Catlass::utils::bfloat16_t;
};
#endif
#endif // CATLASS_UTILS_HOST_TYPES_HPP
