/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TLA_LAYOUT_TRANSFORM_HPP
#define TLA_LAYOUT_TRANSFORM_HPP

#include <type_traits>
#include <utility>

#include "tla/layout.hpp"
#include "tla/numeric/integer_sequence.hpp"
#include "tla/type_traits.hpp"

namespace tla {

namespace detail {

// Prepend one leading dimension to a layout type
// This is the general form of "make batched layout":
// - Given a base layout type of rank R, create a new layout of rank R+1 by
//   prefixing (batchShape, batchStride, batchOrigin) to the existing shape/stride/origin_shape.
//   intentionally preserve the *types* of each stride element from the original layout
template <class Layout, class NewShapeT = uint32_t, class NewStrideT = int64_t, class NewOriginT = uint32_t,
          class Seq = tla::make_seq<Layout::rank>>
struct PrependDimLayout;

template <class Layout, class NewShapeT, class NewStrideT, class NewOriginT, int... Is>
struct PrependDimLayout<Layout, NewShapeT, NewStrideT, NewOriginT, tla::seq<Is...>> {
    using ShapeOld  = tla::remove_cvref_t<decltype(std::declval<Layout const&>().shape())>;
    using StrideOld = tla::remove_cvref_t<decltype(std::declval<Layout const&>().stride())>;
    using OriginOld = tla::remove_cvref_t<decltype(std::declval<Layout const&>().origin_shape())>;

    using ShapeNew  = tla::Shape<NewShapeT, tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<ShapeOld>()))>...>;
    using StrideNew = tla::Stride<NewStrideT, tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<StrideOld>()))>...>;
    using OriginNew = tla::Shape<NewOriginT, tla::remove_cvref_t<decltype(tla::get<Is>(std::declval<OriginOld>()))>...>;

    using type = tla::Layout<ShapeNew, StrideNew, OriginNew>;
};

} // namespace detail

template <class Layout, class NewShapeT = uint32_t, class NewStrideT = int64_t, class NewOriginT = uint32_t>
using PrependDimLayout_t = typename detail::PrependDimLayout<Layout, NewShapeT, NewStrideT, NewOriginT>::type;

template <class Layout>
using MakeBatchedLayout_t = PrependDimLayout_t<Layout>;

} // end namespace tla

#endif // TLA_LAYOUT_TRANSFORM_HPP
