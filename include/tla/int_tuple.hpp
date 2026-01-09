/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TLA_INT_TUPLE_HPP
#define TLA_INT_TUPLE_HPP

#include "tla/type_traits.hpp"
#include "tla/tuple.hpp"
#include "tla/numeric/integral_constant.hpp"
#include "tla/numeric/integer_sequence.hpp"

namespace tla {
//
// Apply (Unpack)
// (t, f) => f(t_0,t_1,...,t_n)
//

namespace detail {

template <class T, class F, int... I>
CATLASS_HOST_DEVICE constexpr
auto apply(T&& t, F&& f, seq<I...>)
{
    auto invoke_f = [&f](auto&&... elems) CATLASS_HOST_DEVICE constexpr {
        return static_cast<F&&>(f)(static_cast<decltype(elems)>(elems)...);
    };
    return invoke_f(get<I>(static_cast<T&&>(t))...);
}

template <class T, class F, class G, int... I>
CATLASS_HOST_DEVICE constexpr
auto tapply(T&& t, F&& f, G&& g, seq<I...>)
{
    auto invoke_f = [&f](auto&& elem) CATLASS_HOST_DEVICE constexpr {
        return static_cast<F&&>(f)(static_cast<decltype(elem)>(elem));
    };
    return g(invoke_f(get<I>(static_cast<T&&>(t)))...);
}

template <class T0, class T1, class F, class G, int... I>
CATLASS_HOST_DEVICE constexpr
auto tapply(T0&& t0, T1&& t1, F&& f, G&& g, seq<I...>)
{
    auto invoke_f = [&f](auto&& lhs, auto&& rhs) CATLASS_HOST_DEVICE constexpr {
        return static_cast<F&&>(f)(static_cast<decltype(lhs)>(lhs),
                                   static_cast<decltype(rhs)>(rhs));
    };
    return g(invoke_f(get<I>(static_cast<T0&&>(t0)),
                      get<I>(static_cast<T1&&>(t1)))...);
}

} // end namespace detail

template <class T, class F>
CATLASS_HOST_DEVICE constexpr
auto apply(T&& t, F&& f)
{
    using indices = tuple_seq<T>;
    auto forward_apply = [](auto&& obj, auto&& fn, indices) CATLASS_HOST_DEVICE constexpr {
        return detail::apply(static_cast<decltype(obj)>(obj),
                             static_cast<decltype(fn)>(fn),
                             indices{});
    };
    return forward_apply(static_cast<T&&>(t), static_cast<F&&>(f), indices{});
}

template <class T, class F, class G>
CATLASS_HOST_DEVICE constexpr
auto transform_apply(T&& t, F&& f, G&& g)
{
    using tuple_indices = tuple_seq<T>;
    constexpr bool is_tuple_type = is_tuple<remove_cvref_t<T>>::value;
    auto&& forwarded = static_cast<T&&>(t);
    if constexpr (is_tuple_type) {
        return detail::tapply(forwarded, f, g, tuple_indices{});
    }
    return g(f(forwarded));
}

template <class T0, class T1, class F>
CATLASS_HOST_DEVICE constexpr
auto transform(T0 const& t0, T1 const& t1, F&& f)
{
    if constexpr (is_tuple<T0>::value) {
        using indices = tuple_seq<T0>;
        static_assert(tuple_size<T0>::value == tuple_size<T1>::value, "Mismatched tuple_size");
        auto pack_tuple = [](auto const&... a) CATLASS_HOST_DEVICE constexpr {
            return tla::MakeTuple(a...);
        };
        return detail::tapply(t0, t1, f, pack_tuple, indices{});
    }
    return f(t0, t1);
}

template <size_t I, class T,
          class = std::enable_if_t<tla::is_integral<tla::remove_cvref_t<T>>::value>>
CATLASS_HOST_DEVICE constexpr
decltype(auto) get(T&& t) noexcept
{
    static_assert(I == 0, "Invalid integral index");
    return static_cast<T&&>(t);
}

template <size_t I0, size_t I1, size_t... Is, class T>
CATLASS_HOST_DEVICE constexpr
decltype(auto) get(T&& t) noexcept
{
    auto&& head = get<I0>(static_cast<T&&>(t));
    return get<I1, Is...>(static_cast<decltype(head)>(head));
}

// max
template <class T0, class... Ts>
CATLASS_HOST_DEVICE constexpr
auto max(T0 const& t0, Ts const&... ts);

struct UnpackedMax {
    template <class... T>
    CATLASS_HOST_DEVICE constexpr
    auto operator()(T const&... v) const {
        return tla::max(v...);
    }
};

template <class T>
CATLASS_HOST_DEVICE constexpr
auto normalize_max(T const& x)
{
    if constexpr (is_tuple<T>::value) {
        return tla::apply(x, UnpackedMax{});
    } else {
        return x;
    }
}

template <class T0, class... Ts>
CATLASS_HOST_DEVICE constexpr
auto max(T0 const& t0, Ts const&... ts)
{
    auto r = normalize_max(t0);
    ((r = tla::max(r, normalize_max(ts))), ...);
    return r;
}

// rank
template <int... Is, class Tuple>
CATLASS_HOST_DEVICE constexpr
auto rank(Tuple const& t)
{
    if constexpr (sizeof...(Is) != 0) {
        auto descend = [](auto const& sub) CATLASS_HOST_DEVICE constexpr {
            return rank(sub);
        };
        return descend(get<Is...>(t));
    } else if constexpr (is_tuple<Tuple>::value) {
        return Int<tuple_size<Tuple>::value>{};
    } else {
        return Int<1>{};
    }
}

template <class Tuple>
using rank_t = decltype(rank(std::declval<Tuple>()));

template <class Tuple>
constexpr auto rank_v = rank_t<Tuple>::value;

// depth
template <class Tuple>
CATLASS_HOST_DEVICE constexpr
auto normalize_depth(Tuple const& t)
{
    if constexpr (is_tuple<Tuple>::value) {
        auto combine = [](auto const&... v) CATLASS_HOST_DEVICE constexpr {
            return tla::max(normalize_depth(v)...);
        };
        return Int<1>{} + tla::apply(t, combine);
    } else {
        return Int<0>{};
    }
}

template <int... Is, class Tuple>
CATLASS_HOST_DEVICE constexpr
auto depth(Tuple const& t)
{
    if constexpr (sizeof...(Is) == 0) {
        return normalize_depth(t);
    } else {
        return depth(get<Is...>(t));
    }
}

template <class Tuple>
using depth_t = decltype(depth(std::declval<Tuple>()));

template <class Tuple>
constexpr auto depth_v = depth_t<Tuple>::value;

template <class T>
CATLASS_HOST_DEVICE constexpr
auto normalize_product(T const& x)
{
    if constexpr (is_tuple<T>::value) {
        if constexpr (tuple_size<T>::value == 0) {
            return Int<1>{};
        } else {
            auto multiply_fold = [](auto const&... v) CATLASS_HOST_DEVICE constexpr {
                return (... * normalize_product(v));
            };
            return tla::apply(x, multiply_fold);
        }
    } else if constexpr (tla::is_integral<T>::value) {
        return x;
    }
}

// Implementation of product as a function object
struct Product {
    template <class IntTuple>
    CATLASS_HOST_DEVICE constexpr
    auto operator()(IntTuple const& a) const
    {
        return normalize_product(a);
    }
};

namespace detail {

template <size_t N, typename Sequence>
struct MakeZeroTupleImpl;

template <size_t N, size_t... Is>
struct MakeZeroTupleImpl<N, tla::index_sequence<Is...>> {
    using type = tla::tuple<tla::Int<Is*0>...>;
};

template <size_t N>
using MakeZeroTuple = typename MakeZeroTupleImpl<N, tla::make_index_sequence<N>>::type;

} // end namespace detail

// Add
template <class IntTupleA, class IntTupleB>
CATLASS_HOST_DEVICE constexpr
auto Add(IntTupleA const& a, IntTupleB const& b);

struct UnpackedAdd {
    template <class IntTupleA, class IntTupleB>
    CATLASS_HOST_DEVICE constexpr
    auto operator()(IntTupleA const& x, IntTupleB const& y) const {
        return Add(x, y);
    }
};

template <class IntTupleA, class IntTupleB>
CATLASS_HOST_DEVICE constexpr
auto Add(IntTupleA const& a, IntTupleB const& b)
{
    if constexpr (is_tuple<IntTupleA>::value && is_tuple<IntTupleB>::value) {
        static_assert(tuple_size<IntTupleA>::value == tuple_size<IntTupleB>::value, "Mismatched ranks");
        return transform(a, b, UnpackedAdd{});
    } else {
        return tla::add(a, b);
    }
}

} // end namespace tla

#endif // TLA_INT_TUPLE_HPP