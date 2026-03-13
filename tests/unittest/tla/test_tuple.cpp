/**
 * TLA tuple 单元测试
 * 测试 MakeTuple、get、is_tuple、tuple_size；含空元组、单元素与多元素
 */
#include <gtest/gtest.h>

#include "tla/tuple.hpp"
#include "tla/type_traits.hpp"

using namespace tla;

// -----------------------------------------------------------------------------
// MakeTuple() / get<I>：空元组、单元素、多元素；用变量承接避免宏与模板展开
// -----------------------------------------------------------------------------
TEST(tla_tuple, MakeTuple_and_get)
{
    auto t0 = MakeTuple();
    EXPECT_EQ(tuple_size<decltype(t0)>::value, 0u);

    auto t1 = MakeTuple(42);
    EXPECT_EQ(get<0>(t1), 42);

    auto t2 = MakeTuple(1, 2.5, 'a');
    EXPECT_EQ(get<0>(t2), 1);
    EXPECT_EQ(get<1>(t2), 2.5);
    EXPECT_EQ(get<2>(t2), 'a');
}

// -----------------------------------------------------------------------------
// is_tuple：仅对 tla::tuple 为 true；tuple_size 与元素个数一致
// -----------------------------------------------------------------------------
TEST(tla_tuple, tuple_size_and_is_tuple)
{
    auto t = MakeTuple(1, 2);
    using T = decltype(t);
    static_assert(is_tuple<T>::value, "tla::tuple must be recognized as tuple");
    static_assert(!is_tuple<int>::value, "int is not a tuple");
    EXPECT_EQ(tuple_size<T>::value, 2u);
}

// -----------------------------------------------------------------------------
// get 可写性：通过 get<I>(t) 修改元素
// -----------------------------------------------------------------------------
TEST(tla_tuple, get_mutable)
{
    auto t = MakeTuple(10, 20);
    get<0>(t) = 100;
    get<1>(t) = 200;
    EXPECT_EQ(get<0>(t), 100);
    EXPECT_EQ(get<1>(t), 200);
}

// -----------------------------------------------------------------------------
// const tuple：tuple_size 对 const 类型同样有效
// -----------------------------------------------------------------------------
TEST(tla_tuple, const_tuple_size)
{
    const auto t = MakeTuple(1, 2, 3);
    EXPECT_EQ(tuple_size<decltype(t)>::value, 3u);
}
